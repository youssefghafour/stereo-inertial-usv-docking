#!/usr/bin/env python3
"""Recorded F2M correspondence diagnostic, not an online estimator.

Frozen map landmarks and inlier identities are held equal between fits. No
truth enters either fit. Ground truth is read only to score the finished poses.
This cannot establish full F2M feedback/map-update or tracking-loss behaviour.
"""
import argparse
import csv
import json
from pathlib import Path
import time

import cv2
import numpy as np
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation as R

from evaluate_vessel_imu import read, stamp
from evaluate_vessel_vo_geometry import sample, stats


def depth_weights(z, reference=8., minimum=.05):
    """Smooth disparity-confidence proxy; no point is removed or moved."""
    z = np.asarray(z, float)
    if not np.isfinite(z).all() or np.any(z <= 0):
        raise ValueError('Expected finite positive optical depth')
    return np.clip((reference / z)**2, minimum, 1.)


def refine(points, pixels, k, initial, weights):
    scale = np.sqrt(weights).repeat(2)

    def residual(x):
        uv, _ = cv2.projectPoints(points, x[:3], x[3:], k, None)
        return (uv.reshape(-1, 2) - pixels).ravel() * scale

    def jacobian(x):
        _, jac = cv2.projectPoints(points, x[:3], x[3:], k, None)
        return jac[:, :6] * scale[:, None]

    start = time.monotonic()
    result = least_squares(residual, initial, jac=jacobian, method='lm', max_nfev=20)
    uv, _ = cv2.projectPoints(points, result.x[:3], result.x[3:], k, None)
    error = np.linalg.norm(uv.reshape(-1, 2)-pixels, axis=1)
    return result.x, error, time.monotonic()-start, result.success


def transform(x):
    m = np.eye(4)
    m[:3, :3] = R.from_rotvec(x[:3]).as_matrix()
    m[:3, 3] = x[3:]
    return m


def run(args):
    args.output.mkdir(parents=True, exist_ok=False)
    data = np.load(args.run/'evaluation_cache.npz')
    vo = data['vo']
    truth = []
    mount = None
    k = None
    for topic, msg, _ in read(args.source/'bag', ['/sensors/odometry', '/tf_static', '/vessel/slam/stereo/left/camera_info']):
        if topic == '/sensors/odometry':
            p, q = msg.pose.pose.position, msg.pose.pose.orientation
            truth.append([stamp(msg.header.stamp), p.x, p.y, p.z, q.x, q.y, q.z, q.w])
        elif topic == '/tf_static':
            for tf in msg.transforms:
                if tf.child_frame_id == 'vessel/StereoLeft':
                    p, q = tf.transform.translation, tf.transform.rotation
                    mount = np.eye(4)
                    mount[:3, :3] = R.from_quat([q.x, q.y, q.z, q.w]).as_matrix()
                    mount[:3, 3] = [p.x, p.y, p.z]
        else:
            k = np.array(msg.k).reshape(3, 3)
    if mount is None or k is None:
        raise RuntimeError('Missing saved camera calibration')
    truth = np.asarray(truth)
    start = max(vo[0, 0], truth[0, 0])
    p0, q0 = sample(vo, np.array([start]))
    g0, r0 = sample(truth, np.array([start]))
    alignment = r0[0]*R.from_euler('x', np.pi)*q0[0].inv()
    rows, previous = [], None
    for _, msg, _ in read(args.run/'bag', ['/vessel/slam/odom_info']):
        t = stamp(msg.header.stamp)
        if not start <= t <= min(vo[-1, 0], truth[-1, 0]):
            continue
        if msg.lost:
            rows.append(dict(stamp=t, elapsed_s=t-start, lost=True, inliers=int(msg.inliers)))
            continue
        p, q = sample(vo, np.array([t]))
        g, r = sample(truth, np.array([t]))
        pose = np.eye(4); pose[:3, :3] = q[0].as_matrix(); pose[:3, 3] = p[0]
        optical_from_map = np.linalg.inv(pose @ mount)
        points = {int(i): [v.x, v.y, v.z] for i, v in zip(msg.local_map_keys, msg.local_map_values)}
        pixels = {int(i): [v.pt.x, v.pt.y] for i, v in zip(msg.words_keys, msg.words_values)}
        ids = sorted(set(msg.word_inliers) & points.keys() & pixels.keys())
        if len(ids) < 15:
            continue
        points = np.array([points[i] for i in ids], float)
        pixels = np.array([pixels[i] for i in ids], float)
        optical = points @ optical_from_map[:3, :3].T + optical_from_map[:3, 3]
        z = optical[:, 2]
        if np.any(z <= 0):
            raise RuntimeError('Nonpositive depth in recorded accepted inliers')
        initial = np.r_[R.from_matrix(optical_from_map[:3, :3]).as_rotvec(), optical_from_map[:3, 3]]
        row = dict(stamp=t, elapsed_s=t-start, lost=False, inliers=int(msg.inliers),
                   matches=int(msg.matches), points_used=len(ids), far_fraction=float(np.mean(z > 15)),
                   near_fraction=float(np.mean(z < 5)), optical_z_median=float(np.median(z)),
                   optical_z_p95=float(np.percentile(z, 95)), vo_processing_s=float(msg.time_estimation),
                   roll_deg=float(r[0].as_euler('xyz', degrees=True)[0]),
                   pitch_deg=float(r[0].as_euler('xyz', degrees=True)[1]),
                   distance_to_reference_m=float(np.linalg.norm(g[0, :2]-[7.75, 2.5])))
        error = alignment.apply(p[0]-p0[0])+g0[0]-g[0]
        row['original_planar_error_m'] = float(np.linalg.norm(error[:2]))
        if previous is not None:
            row.update(frame_gap_s=t-previous['t'],
                       interframe_translation_m=float(np.linalg.norm(g[0]-previous['g'])),
                       interframe_rotation_deg=float((previous['r'].inv()*r[0]).magnitude()*180/np.pi),
                       error_increment_m=float(np.linalg.norm((error-previous['error'])[:2])))
        previous = dict(t=t, g=g[0], r=r[0], error=error)
        for mode, weights in [('unweighted', np.ones(len(z))), ('weighted', depth_weights(z))]:
            fitted, residual, elapsed, converged = refine(points, pixels, k, initial, weights)
            fit_pose = np.linalg.inv(transform(fitted)) @ np.linalg.inv(mount)
            position = alignment.apply(fit_pose[:3, 3]-p0[0])+g0[0]
            attitude = alignment * R.from_matrix(fit_pose[:3, :3])
            expected = r[0]*R.from_euler('x', np.pi)
            row.update({mode+'_planar_error_m': float(np.linalg.norm((position-g[0])[:2])),
                        mode+'_rotation_error_deg': float((expected.inv()*attitude).magnitude()*180/np.pi),
                        mode+'_pixel_inliers_4px': int(np.sum(residual <= 4.)),
                        mode+'_p95_residual_px': float(np.percentile(residual, 95)),
                        mode+'_fit_s': elapsed, mode+'_converged': bool(converged)})
        rows.append(row)
    (args.output/'frames.json').write_text(json.dumps(rows, indent=2))
    with (args.output/'frames.csv').open('w') as f:
        writer = csv.DictWriter(f, fieldnames=sorted(set().union(*(row.keys() for row in rows))))
        writer.writeheader(); writer.writerows(rows)
    fitted = [r for r in rows if 'weighted_planar_error_m' in r]
    summary = dict(weighting='w=clip((8m/optical_Z)^2, 0.05, 1); frozen F2M inlier correspondences, no deletion',
                   baseline_unchanged=True, loops_feedback_tested=False,
                   limitation='Offline frozen-correspondence PnP refinement; not full F2M/map-feedback or real tracking-loss validation.',
                   existing_lost_updates=sum(r['lost'] for r in rows), windows={})
    for lo, hi in [(0, 10), (10, 15), (15, 30), (0, 30)]:
        selected = [r for r in fitted if lo <= r['elapsed_s'] < hi]
        summary['windows'][f'{lo}-{hi}'] = {
            key: stats([r[key] for r in selected if key in r]) for key in
            ['original_planar_error_m', 'unweighted_planar_error_m', 'weighted_planar_error_m',
             'far_fraction', 'inliers', 'frame_gap_s', 'interframe_rotation_deg',
             'interframe_translation_m', 'error_increment_m', 'unweighted_fit_s', 'weighted_fit_s']}
    summary['frames_losing_4px_inliers_with_weighting'] = sum(r['weighted_pixel_inliers_4px'] < r['unweighted_pixel_inliers_4px'] for r in fitted)
    summary['weighted_frames_below_15_inliers'] = sum(r['weighted_pixel_inliers_4px'] < 15 for r in fitted)
    summary['largest_drift_increments'] = sorted([r for r in fitted if 'error_increment_m' in r], key=lambda r:r['error_increment_m'], reverse=True)[:8]
    (args.output/'summary.json').write_text(json.dumps(summary, indent=2))
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(4, 1, figsize=(11, 10), sharex=True, constrained_layout=True)
    t = [r['elapsed_s'] for r in fitted]
    for mode in ('original', 'unweighted', 'weighted'):
        axes[0].plot(t, [r[mode+'_planar_error_m'] for r in fitted], label=mode)
    axes[1].plot(t, [r['far_fraction'] for r in fitted], label='Inliers >15 m')
    for key in ('roll_deg', 'pitch_deg', 'interframe_rotation_deg'):
        axes[2].plot(t, [r.get(key, np.nan) for r in fitted], label=key)
    axes[3].plot(t, [r.get('frame_gap_s', np.nan) for r in fitted], label='Processed-frame gap')
    for ax in axes:
        ax.axvspan(10, 15, alpha=.1, color='red'); ax.legend(); ax.grid()
    for ax, label in zip(axes, ['Planar error (m)', 'Fraction', 'Degrees', 'Seconds']): ax.set_ylabel(label)
    axes[-1].set_xlabel('Elapsed source time (s)')
    fig.savefig(args.output/'onset_and_weighting.png', dpi=150); plt.close(fig)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    for name in ('source', 'run', 'output'): p.add_argument('--'+name, type=Path, required=True)
    run(p.parse_args())
