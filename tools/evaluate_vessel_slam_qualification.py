#!/usr/bin/env python3
"""Offline qualification and map evidence; never publishes data into navigation."""

import argparse
import json
from pathlib import Path
import sqlite3

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap
import numpy as np
from scipy.spatial.transform import Rotation, Slerp

from evaluate_vessel_slam_replay import LABEL, envelope, metrics, read_bag


def near_maximum_check(data, losses, limit):
    """Maximum, not P95; require a measured interval, not one aligned sample."""
    near = data[:, 1] <= 1
    duration = float(np.sum(np.diff(data[:, 0]) * (near[1:] & near[:-1])))
    stamps = np.asarray(losses, dtype=float)
    in_time = (stamps >= data[0, 0]) & (stamps <= data[-1, 0])
    lost = int(np.sum(in_time & (np.interp(stamps, data[:, 0], data[:, 1]) <= 1)))
    maximum = float(data[near, 2].max()) if near.any() else None
    gaps = bool(np.any((np.diff(data[:, 0]) > 1) & (near[1:] | near[:-1])))
    return dict(limit_m=limit, maximum_m=maximum, samples=int(near.sum()),
                duration_s=duration, tracking_lost_outputs=lost,
                passed=bool(maximum is not None and maximum <= limit and duration >= 5
                            and lost == 0 and not gaps),
                criterion='maximum error; at least 5 s; no near-zone tracking loss or >1 s output gap')


def save_map_progression(directory):
    files = sorted(directory.glob('map_*.npz'))
    if not files:
        return
    selected = [files[i] for i in np.unique(np.linspace(0, len(files)-1, min(6,len(files))).astype(int))]
    with np.load(directory/'final.npz') as final:
        x, y = final['origin']; r = float(final['resolution']); h, w = final['occupancy'].shape
        bounds = (x, x+w*r, y, y+h*r)
    first_stamp = float(np.load(files[0])['source_stamp'])
    fig, axes = plt.subplots(2, 3, figsize=(15, 9), squeeze=False)
    for ax, file in zip(axes.ravel(), selected):
        with np.load(file) as d:
            raw=d['occupancy']; x,y=d['origin']; r=float(d['resolution'])
            colors=np.where(raw<0,0,np.where(raw==0,1,2))
            ax.imshow(colors, origin='lower', vmin=0, vmax=2,
                      cmap=ListedColormap(['#999999','white','black']), interpolation='nearest',
                      extent=[x,x+raw.shape[1]*r,y,y+raw.shape[0]*r])
            trajectory=d['slam_trajectory']
            if len(trajectory): ax.plot(trajectory[:,1],trajectory[:,2],'b-',linewidth=1)
            ax.set(xlim=bounds[:2], ylim=bounds[2:], aspect='equal',
                   title=f"{file.stem} | +{float(d['source_stamp'])-first_stamp:.1f} s",
                   xlabel='SLAM map x (m)',ylabel='SLAM map y (m)')
            ax.set_facecolor('#999999')
    for ax in axes.ravel()[len(selected):]: ax.axis('off')
    fig.suptitle('Map growth from stereo/IMU SLAM — unknown grey, free white, occupied black; trajectory blue')
    fig.tight_layout();fig.savefig(directory/'progression.png',dpi=150);plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('run', type=Path)
    parser.add_argument('--near-max-error', type=float, default=None,
                        help='Optional new maximum-error criterion; historical 10 cm P95 policy stays the default')
    parser.add_argument('--map-period', type=float, default=10.0)
    args = parser.parse_args()
    if not np.isfinite(args.map_period) or args.map_period <= 0:
        parser.error('--map-period must be positive and finite')
    if args.near_max_error is not None and (not np.isfinite(args.near_max_error) or args.near_max_error <= 0):
        parser.error('--near-max-error must be positive and finite')
    p = args.run
    nav, truth, invalid, info, audit = read_bag(p/'bag', True,
                                              estimate_topic='/localization/odometry')
    losses = sorted(set(invalid + [x['stamp'] for x in info if x['lost']]))
    m, data = metrics(nav, truth, losses)
    if args.near_max_error is not None:
        m['historical_10cm_near_zone_accepted'] = m['near_zone_accepted']
        m['near_maximum_check'] = near_maximum_check(data, losses, args.near_max_error)
        m['near_zone_accepted'] = m['near_maximum_check']['passed']
        data[data[:,1] <= 1,3] = args.near_max_error
        b = m['distance_bins'][0]
        from evaluate_vessel_slam_replay import stats
        b['error_over_allowed'] = stats(data[data[:,1] <= 1,2]/args.near_max_error)
        b['minimum_allowed_error_m'] = args.near_max_error if b['position_m']['count'] else None
        b['p95_within_strict_bin_envelope'] = (b['position_m']['p95'] <= args.near_max_error
                                             if b['position_m']['count'] else None)
    m['label'] = LABEL
    m['truth_path_m'] = float(np.linalg.norm(np.diff(truth[:, 1:3], axis=0), axis=1).sum())
    m['near_zone_duration_s'] = float(np.sum(np.diff(data[:, 0]) *
                                           ((data[1:, 1] <= 1) & (data[:-1, 1] <= 1))))
    m['far_envelope_pass'] = all(x['error_over_allowed']['p95'] <= 1 for x in
                                  m['distance_bins'][1:] if x['error_over_allowed']['count'])
    m['overall_pass'] = m['near_zone_accepted'] and m['far_envelope_pass']
    m['tracking_lost_info_count'] = sum(x['lost'] for x in info)
    m['ground_truth_usage'] = 'offline evaluator only; first-pose rigid alignment, no scale fitting'
    m['navigation_source'] = 'RTAB-Map correction composed with Stereo/IMU EKF odometry'
    m['camera_rates'] = {s: audit['rates'][f'/selene/slam/stereo/{s}/image_rect']
                         for s in ('left', 'right')}
    m['stereo_rate_19_to_22_hz'] = all(19 <= x['source_hz'] <= 22 for x in m['camera_rates'].values())
    (p/'metrics.json').write_text(json.dumps(m, indent=2))
    (p/'sensor_audit.json').write_text(json.dumps(audit, indent=2))
    np.savez_compressed(p/'trajectories.npz', navigation=nav, truth_evaluator_only=truth)
    np.savetxt(p/'errors.csv', data, delimiter=',', comments='',
               header='stamp,distance_m,error_m,allowed_m,heading_error_deg,est_e,est_n,truth_e,truth_n')
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    axes[0].scatter(data[:, 1], data[:, 2], s=3, label='SLAM error')
    d = np.linspace(0, max(2.5, data[:, 1].max()), 400)
    allowed = envelope(d)
    if args.near_max_error is not None: allowed[d <= 1] = args.near_max_error
    axes[0].plot(d, allowed, 'r--', label='Required limit')
    axes[0].set(xlabel='Distance to evaluation reference (m)', ylabel='Position error (m)')
    axes[1].plot(data[:, 5], data[:, 6], label='SLAM, evaluation aligned')
    axes[1].plot(data[:, 7], data[:, 8], label='Ground truth: evaluator only')
    axes[1].set(xlabel='East (m)', ylabel='North (m)', aspect='equal')
    for ax in axes:
        ax.grid(True); ax.legend(fontsize=8)
    fig.tight_layout(); fig.savefig(p/'accuracy.png', dpi=160); plt.close(fig)

    # Occupancy remains entirely in the estimator map frame. Only the optional
    # truth overlay is transformed for evaluation, never the grid itself.
    first = nav[(nav[:, 0] >= truth[0, 0]) & (nav[:, 0] <= truth[-1, 0])][0]
    gt_q = Slerp(truth[:, 0]-truth[0, 0], Rotation.from_quat(truth[:, 4:]))(
        [first[0]-truth[0, 0]])[0] * Rotation.from_euler('x', np.pi)
    rotation = Rotation.from_quat(first[4:]) * gt_q.inv()
    origin = np.array([np.interp(first[0], truth[:, 0], truth[:, j]) for j in range(1, 4)])
    truth_overlay = rotation.apply(truth[:, 1:4]-origin)+first[1:4]
    import rosbag2_py
    from rclpy.serialization import deserialize_message
    from nav_msgs.msg import OccupancyGrid
    reader = rosbag2_py.SequentialReader()
    reader.open(rosbag2_py.StorageOptions(uri=str(p/'bag'), storage_id='mcap'),
                rosbag2_py.ConverterOptions('', ''))
    reader.set_filter(rosbag2_py.StorageFilter(topics=['/map']))
    maps = p/'maps'; maps.mkdir(exist_ok=True)
    last_saved = -np.inf; generation = 0; last = None
    connection = sqlite3.connect(f'file:{p}/rtabmap.db?mode=ro', uri=True)
    observation_stamps = connection.execute('select id,stamp from Node order by stamp').fetchall()
    connection.close()

    def save(message, name):
        t = message.header.stamp.sec + message.header.stamp.nanosec*1e-9
        raw = np.array(message.data, dtype=np.int16).reshape(message.info.height, message.info.width)
        occupancy = np.where(raw < 0, -1, np.where(raw >= 50, 100, 0)).astype(np.int8)
        x, y = message.info.origin.position.x, message.info.origin.position.y
        resolution = message.info.resolution
        current = nav[nav[:, 0] <= t]
        overlay = truth_overlay[truth[:, 0] <= t]
        np.savez_compressed(maps/f'{name}.npz', occupancy=occupancy, raw_occupancy=raw,
                            resolution=resolution, origin=[x, y], source_stamp=t,
                            slam_trajectory=current, evaluator_only_truth_overlay=overlay)
        metadata = {'frame': message.header.frame_id, 'registration': 'SLAM only; no truth correction',
                    'source_stamp': t, 'generation': generation, 'width': int(message.info.width),
                    'height': int(message.info.height), 'resolution': resolution, 'origin': [x, y],
                    'source_node_timestamps': [v for v in observation_stamps if v[1] <= t],
                    'per_cell_source_timestamps': 'not supplied by RTAB-Map; not fabricated',
                    'cells': {str(k): int(np.sum(occupancy == k)) for k in (-1, 0, 100)}}
        (maps/f'{name}.json').write_text(json.dumps(metadata, indent=2))
        colours = np.where(occupancy < 0, 0, np.where(occupancy == 0, 1, 2))
        fig, ax = plt.subplots(figsize=(7, 6))
        ax.imshow(colours, origin='lower', vmin=0, vmax=2,
                  cmap=ListedColormap(['#999999', 'white', 'black']),
                  extent=[x, x+raw.shape[1]*resolution, y, y+raw.shape[0]*resolution], interpolation='nearest')
        if len(current): ax.plot(current[:, 1], current[:, 2], 'b-', label='Stereo/IMU SLAM')
        if len(overlay): ax.plot(overlay[:, 0], overlay[:, 1], color='orange', label='Truth: evaluator only')
        ax.set(xlabel='SLAM map x (m)', ylabel='SLAM map y (m)', aspect='equal',
               title='SLAM-derived occupancy: unknown grey / free white / occupied black')
        ax.legend(fontsize=8); fig.tight_layout(); fig.savefig(maps/f'{name}.png', dpi=150); plt.close(fig)

    while reader.has_next():
        _, blob, _ = reader.read_next(); message = deserialize_message(blob, OccupancyGrid)
        generation += 1; last = message
        t = message.header.stamp.sec + message.header.stamp.nanosec*1e-9
        if t-last_saved >= args.map_period:
            save(message, f'map_{generation:04d}'); last_saved = t
    if last is not None: save(last, 'final')
    save_map_progression(maps)
    print(json.dumps({k: m[k] for k in ('overall_pass', 'near_zone_samples', 'near_zone_duration_s',
                                       'closest_distance_m', 'closest_approach_error_m', 'far_envelope_pass',
                                       'stereo_rate_19_to_22_hz', 'camera_rates')}, indent=2))


if __name__ == '__main__':
    main()
