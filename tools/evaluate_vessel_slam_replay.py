#!/usr/bin/env python3
"""Offline-only, timestamp-matched evaluation; never publishes truth or TF."""

import argparse
from collections import defaultdict
import csv
import json
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation, Slerp

from evaluate_vessel_slam import aligned_errors, pose, stamp

LABEL = ('Stereo-inertial SLAM localisation and incremental mapping for Selene, '
         'evaluated against Stonefish ground truth.')
# Evaluation only. Existing documented mainpier_gap_05 entrance in ENU.
# This file is never imported by an estimator or navigation node.
REFERENCE_ENU = np.array([2.5, 7.75])


def envelope(d, policy='twenty_percent'):
    d = np.asarray(d, dtype=float)
    if policy == 'twenty_percent':
        return np.where(d <= 1, 0.10, .20 * d)
    return np.where(d <= 1, 0.10, np.where(d < 10, 0.10 + (d - 1) * 2.90 / 9, .30 * d))


def stats(values):
    x = np.asarray(values, dtype=float)
    if not x.size:
        return {'count': 0, 'mean': None, 'rmse': None, 'median': None,
                'p95': None, 'maximum': None}
    return dict(count=int(x.size), mean=float(x.mean()),
                rmse=float(np.sqrt(np.mean(x*x))), median=float(np.median(x)),
                p95=float(np.percentile(x, 95)), maximum=float(x.max()))


def sample_estimate(estimate, times, max_gap=1.0):
    """Interpolate an estimate onto requested stamps, never across a lost interval."""
    estimate = estimate[np.argsort(estimate[:, 0])]
    _, unique = np.unique(estimate[:, 0], return_index=True)
    estimate = estimate[unique]
    index = np.searchsorted(estimate[:, 0], times, side='right')
    lo = np.maximum(0, index - 1)
    hi = np.minimum(len(estimate) - 1, index)
    valid = ((times >= estimate[0, 0]) & (times <= estimate[-1, 0]) &
             ((estimate[hi, 0] - estimate[lo, 0]) <= max_gap))
    chosen = times[valid]
    xyz = np.column_stack([np.interp(chosen, estimate[:, 0], estimate[:, j]) for j in range(1, 4)])
    q = Slerp(estimate[:, 0] - estimate[0, 0], Rotation.from_quat(estimate[:, 4:]))(
        chosen - estimate[0, 0]).as_quat()
    return valid, np.column_stack((chosen, xyz, q))


def read_bag(path, source=False, estimate_topic='/selene/slam/odom'):
    import rosbag2_py
    from rclpy.serialization import deserialize_message
    from rosidl_runtime_py.utilities import get_message

    r = rosbag2_py.SequentialReader()
    r.open(rosbag2_py.StorageOptions(uri=str(path), storage_id='mcap'),
           rosbag2_py.ConverterOptions('', ''))
    types = {t.name: get_message(t.type) for t in r.get_all_topics_and_types()}
    rows, truth, invalid, info = [], [], [], []
    clocks, calibrations, frames, tf, imu, encodings = defaultdict(list), {}, {}, {}, {}, {}
    while r.has_next():
        topic, data, ns = r.read_next()
        if topic.endswith(('odom_local_map', '/cloud_map')):
            continue
        msg = deserialize_message(data, types[topic])
        t = stamp(msg.header.stamp) if hasattr(msg, 'header') else ns*1e-9
        if topic == '/clock':
            t = stamp(msg.clock)
        clocks[topic].append(t)
        if hasattr(msg, 'header'):
            frames.setdefault(topic, set()).add(msg.header.frame_id)
        if topic == estimate_topic:
            row = pose(msg)
            if np.linalg.norm(row[4:]) < .5 or max(msg.pose.covariance) >= 9999 or not np.isfinite(row).all():
                invalid.append(t)
            else:
                rows.append(row)
        elif topic == '/sensors/odometry':
            truth.append(pose(msg))
        elif topic == '/selene/slam/odom_info':
            info.append({'stamp': t, 'lost': bool(msg.lost), 'features': int(msg.features),
                         'inliers': int(msg.inliers), 'time_estimation_s': float(msg.time_estimation)})
        elif topic.endswith('/camera_info'):
            calibrations[topic] = {'width': int(msg.width), 'height': int(msg.height),
                                  'k': list(msg.k), 'p': list(msg.p), 'r': list(msg.r), 'd': list(msg.d)}
        elif topic.endswith('/image_rect'):
            encodings[topic] = msg.encoding
        elif topic in ('/tf_static', '/tf'):
            for x in msg.transforms:
                p, q = x.transform.translation, x.transform.rotation
                tf[x.child_frame_id] = {'parent': x.header.frame_id,
                                       'xyz': [p.x,p.y,p.z], 'xyzw':[q.x,q.y,q.z,q.w]}
        elif topic.endswith('/imu') and topic not in imu:
            imu[topic] = {'frame': msg.header.frame_id,
                          'orientation': [getattr(msg.orientation,k) for k in 'xyzw'],
                          'gyro': [getattr(msg.angular_velocity,k) for k in 'xyz'],
                          'acceleration': [getattr(msg.linear_acceleration,k) for k in 'xyz'],
                          'orientation_covariance': list(msg.orientation_covariance),
                          'angular_velocity_covariance': list(msg.angular_velocity_covariance),
                          'linear_acceleration_covariance': list(msg.linear_acceleration_covariance)}
    rates = {}
    for topic, times in clocks.items():
        a = np.asarray(times)
        rates[topic] = {'count': len(a), 'source_hz': float((len(a)-1)/np.ptp(a)) if np.ptp(a)>0 else None,
                        'backwards': int(np.sum(np.diff(a)<0)),
                        'max_gap_s': float(np.diff(a).max()) if len(a)>1 else None}
    left = clocks['/selene/slam/stereo/left/image_rect']
    right = clocks['/selene/slam/stereo/right/image_rect']
    audit = {'rates': rates, 'calibration': calibrations, 'imu_first_sample': imu,
             'tf': tf, 'encodings': encodings,
             'frames': {k: sorted(v) for k,v in frames.items()},
             'equal_stereo_stamp_count': len(set(left)&set(right)),
             'camera_info_equal_image_stamps': {s: len(set(clocks[f'/selene/slam/stereo/{s}/image_rect']) &
                set(clocks[f'/selene/slam/stereo/{s}/camera_info'])) for s in ('left','right')}}
    return np.asarray(rows), np.asarray(truth), invalid, info, audit


def metrics(estimate, truth, invalid):
    estimate = estimate[(estimate[:, 0] >= truth[0, 0]) & (estimate[:, 0] <= truth[-1, 0])]
    times, aligned, actual, te, orientation = aligned_errors(estimate, truth)
    # Existing evaluator aligns into NED; planar distance is unchanged by the
    # NED->ENU axis swap. Only evaluation plots use ENU global coordinates.
    enu, gt_enu = aligned[:,[1,0]], actual[:,[1,0]]
    error = np.linalg.norm(enu-gt_enu, axis=1)
    d = np.linalg.norm(gt_enu-REFERENCE_ENU, axis=1)
    er = Rotation.from_quat(estimate[:,4:])
    tr = Slerp(truth[:,0]-truth[0,0],Rotation.from_quat(truth[:,4:]))(times-truth[0,0])
    tr_flu = tr * Rotation.from_euler('x',np.pi)
    alignment = tr_flu[0] * er[0].inv()
    yaw_gt = tr_flu.as_euler('xyz')[:,2]
    yaw_est = (alignment*er).as_euler('xyz')[:,2]
    heading = np.rad2deg(np.abs(np.arctan2(np.sin(yaw_est-yaw_gt),np.cos(yaw_est-yaw_gt))))
    bins = []
    losses = np.array(sorted(set(invalid)), dtype=float)
    for lo, hi in ((0,1),(1,3),(3,5),(5,10),(10,20),(20,float('inf'))):
        mask = (d>=lo if lo==0 else d>lo) & (d<=hi)
        loss_d = np.interp(losses,times,d)
        in_time = (losses>=times[0]) & (losses<=times[-1])
        lm = (loss_d>=lo if lo==0 else loss_d>lo) & (loss_d<=hi) & in_time
        bins.append({'distance_lower_m':lo, 'distance_upper_m':hi if np.isfinite(hi) else None,
                     'position_m':stats(error[mask]), 'heading_deg':stats(heading[mask]),
                     'error_over_allowed':stats(error[mask]/envelope(d[mask])),
                     'minimum_allowed_error_m':float(envelope(d[mask]).min()) if mask.any() else None,
                     'invalid_output_count':int(lm.sum()),
                     'p95_within_strict_bin_envelope': bool(np.percentile(error[mask],95)<=envelope(d[mask]).min()) if mask.any() else None})
    near = d<=1
    closest = int(d.argmin())
    result = {'position_planar_m':stats(error), 'translation_3d_m':stats(te),
              'heading_deg':stats(heading), 'orientation_3d_deg':stats(orientation),
              'distance_bins':bins, 'closest_distance_m':float(d[closest]),
              'closest_approach_error_m':float(error[closest]),
              'near_zone_samples':int(near.sum()),
              'near_zone_accepted':bool(near.any() and np.percentile(error[near],95)<=.10
                                       and error[closest]<=.10 and bins[0]['invalid_output_count']==0
                                       and not np.any((np.diff(times)>1) & (near[1:]|near[:-1]))),
              'invalid_output_stamps':invalid, 'max_valid_output_gap_s':float(np.diff(times).max()),
              'alignment':'offline only: one first-common-pose rigid SE(3); no fitted scale or whole-trajectory fit'}
    data = np.column_stack((times,d,error,envelope(d),heading,enu,gt_enu))
    return result, data


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--source', type=Path, required=True)
    p.add_argument('--baseline', type=Path, required=True)
    p.add_argument('--candidate', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--candidate-topic', default='/selene/slam/odom')
    p.add_argument('--interpolate-candidate', action='store_true')
    p.add_argument('--full-slam', action='store_true')
    args = p.parse_args()
    original, truth, original_losses, original_info, source_audit = read_bag(args.source,True)
    a, _, a_loss, a_info, a_audit = read_bag(args.baseline)
    b, _, b_loss, b_info, b_audit = read_bag(args.candidate, estimate_topic=args.candidate_topic)
    if args.interpolate_candidate:
        valid, b = sample_estimate(b, a[:, 0])
        a = a[valid]
        common = a[:, 0]
    else:
        common, ai, bi = np.intersect1d(a[:,0],b[:,0],return_indices=True)
        a,b=a[ai],b[bi]
    if len(common)<2:
        raise ValueError('No common valid replay trajectory')
    output=args.output
    output.mkdir(parents=True,exist_ok=True)
    reports, arrays = {}, {}
    for name, rows, losses in [('recorded',original,original_losses),('baseline',a,a_loss),('candidate',b,b_loss)]:
        reports[name], arrays[name] = metrics(rows,truth,losses)
        np.savetxt(output/f'{name}_errors.csv',arrays[name],delimiter=',',comments='',
                   header='stamp,distance_m,planar_error_m,allowed_error_m,heading_error_deg,est_e,est_n,truth_e,truth_n')
    reports['label']=LABEL
    reports['reference']={'id':'mainpier_gap_05', 'ENU':REFERENCE_ENU.tolist(),
                          'usage':'offline evaluator only; no map or pose data sent to estimator'}
    reports['common_replay_timestamps']=len(common)
    reports['full_slam_replayed']=args.full_slam
    reports['candidate_topic']=args.candidate_topic
    reports['comparison_sampling']=('baseline stamps with bounded candidate interpolation'
                                    if args.interpolate_candidate else 'exact shared stamps')
    reports['allowed_error']='0.10 m for d <= 1 m; 0.20*d otherwise'
    reports['processing']={name:{'features':stats([x['features'] for x in inf]),
                                'inliers':stats([x['inliers'] for x in inf]),
                                'estimation_s':stats([x['time_estimation_s'] for x in inf])}
                           for name,inf in [('recorded',original_info),('baseline',a_info),('candidate',b_info)]}
    for name,audit in [('source',source_audit),('baseline',a_audit),('candidate',b_audit)]:
        (output/f'{name}_audit.json').write_text(json.dumps(audit,indent=2))
    (output/'comparison.json').write_text(json.dumps(reports,indent=2))
    with (output/'distance_bins.csv').open('w') as f:
        w=csv.writer(f); w.writerow(['variant','lower_m','upper_m','samples','mean_m','rmse_m','median_m','p95_m','max_m','heading_rmse_deg','heading_p95_deg','invalid_outputs','strict_bin_pass'])
        for name in ('recorded','baseline','candidate'):
            for row in reports[name]['distance_bins']:
                s=row['position_m'];h=row['heading_deg']
                w.writerow([name,row['distance_lower_m'],row['distance_upper_m'],s['count'],s['mean'],s['rmse'],s['median'],s['p95'],s['maximum'],h['rmse'],h['p95'],row['invalid_output_count'],row['p95_within_strict_bin_envelope']])
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig,ax=plt.subplots(1,2,figsize=(12,5))
    for name,color in [('baseline','tab:orange'),('candidate','tab:blue')]:
        v=arrays[name];ax[0].scatter(v[:,1],v[:,2],s=4,label=name,color=color)
        ax[1].plot(v[:,5],v[:,6],label=f'{name}: evaluator-aligned VO',color=color)
    dmax=max(arrays['baseline'][:,1].max(),10)
    ds=np.linspace(0,dmax,300);ax[0].plot(ds,envelope(ds),'k--',label='allowed envelope')
    ax[0].set(xlabel='Truth distance to evaluation reference (m)',ylabel='Planar error (m)')
    v=arrays['baseline'];ax[1].plot(v[:,7],v[:,8],'g-',label='Truth: evaluator only')
    ax[1].scatter(*REFERENCE_ENU,marker='x',c='red',label='Evaluation-only entrance')
    ax[1].set(xlabel='East (m)',ylabel='North (m)',aspect='equal')
    for a in ax:a.legend(fontsize=8);a.grid(True)
    fig.suptitle('Recorded sensor replay; odometry comparison, not full SLAM qualification')
    fig.tight_layout();fig.savefig(output/'errors_and_trajectory.png',dpi=160);plt.close(fig)
    fig,ax=plt.subplots(figsize=(10,3))
    for i,(name,losses) in enumerate([('recorded',original_losses),('baseline',a_loss),('candidate',b_loss)]):
        ax.scatter(np.array(losses)-truth[0,0],[i]*len(losses),marker='x',label=name)
    ax.set(xlabel='Recorded simulation time since bag start (s)',yticks=[0,1,2],yticklabels=['recorded','baseline','candidate'],title='Invalid-pose timeline (includes startup)')
    fig.tight_layout();fig.savefig(output/'tracking_loss_timeline.png',dpi=150);plt.close(fig)
    print(json.dumps({k:reports[k]['position_planar_m'] for k in ('recorded','baseline','candidate')},indent=2))


if __name__=='__main__':
    main()
