#!/usr/bin/env python3
"""
Evaluate one recorded run using timestamp interpolation and first-pose SE(3) alignment.

Ground truth is read only here, offline. No fitted scale or trajectory-wide
alignment is used. Failed odometry (large covariance/zero quaternion) is excluded
from pose metrics and counted, so missing tracking cannot look like zero drift.
"""

import argparse
from collections import defaultdict
import csv
import json
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation, Slerp


def stamp(msg):
    return msg.sec + msg.nanosec * 1e-9


def pose(msg):
    p, q = msg.pose.pose.position, msg.pose.pose.orientation
    return [stamp(msg.header.stamp), p.x, p.y, p.z, q.x, q.y, q.z, q.w]


def aligned_errors(estimate, truth):
    """Native truth is NED/FRD; estimated child is FLU at the same origin."""
    estimate, truth = np.asarray(estimate), np.asarray(truth)
    mask = (estimate[:, 0] >= truth[0, 0]) & (estimate[:, 0] <= truth[-1, 0])
    estimate = estimate[mask]
    if len(estimate) < 2:
        raise ValueError('Insufficient overlapping valid estimated poses')
    times = estimate[:, 0]
    position = np.column_stack([np.interp(times, truth[:, 0], truth[:, i]) for i in range(1, 4)])
    origin = truth[0, 0]
    rotations = Slerp(truth[:, 0] - origin, Rotation.from_quat(truth[:, 4:]))(times - origin)
    truth_rotations = rotations * Rotation.from_euler('x', np.pi)
    est_rotations = Rotation.from_quat(estimate[:, 4:])
    alignment = truth_rotations[0] * est_rotations[0].inv()
    aligned = alignment.apply(estimate[:, 1:4] - estimate[0, 1:4]) + position[0]
    translation = np.linalg.norm(aligned - position, axis=1)
    orientation = np.rad2deg((truth_rotations.inv() * alignment * est_rotations).magnitude())
    return times, aligned, position, translation, orientation


def main():
    import rosbag2_py
    from rclpy.serialization import deserialize_message
    from rosidl_runtime_py.utilities import get_message

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('bag', type=Path)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    reader = rosbag2_py.SequentialReader()
    reader.open(
        rosbag2_py.StorageOptions(uri=str(args.bag), storage_id='mcap'),
        rosbag2_py.ConverterOptions('', ''),
    )
    types = {t.name: get_message(t.type) for t in reader.get_all_topics_and_types()}
    samples, frames = defaultdict(list), defaultdict(set)
    odom, truth, losses, phases, loops, proximity, nodes = [], [], [], [], [], [], set()
    calibration, tf, encodings = {}, {}, {}
    failed = False
    lost_events = 0
    post_init_loss_events = 0
    startup_invalid_poses = 0
    while reader.has_next():
        topic, data, record_ns = reader.read_next()
        msg = deserialize_message(data, types[topic])
        t = stamp(msg.header.stamp) if hasattr(msg, 'header') else record_ns * 1e-9
        if topic == '/clock':
            t = stamp(msg.clock)
        samples[topic].append(t)
        if hasattr(msg, 'header'):
            frames[topic].add(msg.header.frame_id)
        if topic.endswith('/image_rect'):
            encodings[topic] = [msg.encoding, msg.width, msg.height]
        if topic.endswith('/camera_info'):
            calibration[topic] = {
                'width': msg.width,
                'height': msg.height,
                'k': list(msg.k),
                'p': list(msg.p),
                'd': list(msg.d),
            }
        if topic == '/sensors/odometry':
            truth.append(pose(msg))
        elif topic == '/selene/slam/odom':
            row = pose(msg)
            invalid = (
                np.linalg.norm(row[4:]) < 0.5
                or max(msg.pose.covariance) >= 9999
                or not np.isfinite(row).all()
            )
            if not invalid:
                odom.append(row)
            else:
                losses.append(t)
                startup_invalid_poses += int(not odom)
            lost_events += int(invalid and not failed)
            post_init_loss_events += int(invalid and not failed and bool(odom))
            failed = invalid
        elif topic == '/selene/slam/odom_info':
            if msg.lost:
                losses.append(t)
        elif topic == '/selene/slam/test_phase':
            if not phases or phases[-1][1] != msg.data:
                phases.append([t, msg.data])
        elif topic == '/selene/slam/info':
            if msg.loop_closure_id > 0:
                loops.append([t, msg.loop_closure_id])
            if msg.proximity_detection_id > 0:
                proximity.append([t, msg.proximity_detection_id])
        elif topic == '/selene/slam/mapGraph':
            nodes.update(msg.poses_id)
        elif topic in ('/tf', '/tf_static'):
            for tr in msg.transforms:
                p, q = tr.transform.translation, tr.transform.rotation
                tf[tr.child_frame_id] = {
                    'parent': tr.header.frame_id,
                    'xyz': [p.x, p.y, p.z],
                    'xyzw': [q.x, q.y, q.z, q.w],
                }
    rates = {}
    for topic, values in samples.items():
        a = np.asarray(values)
        delta = np.diff(a)
        rates[topic] = {
            'count': len(a),
            'sim_hz': float((len(a) - 1) / (a[-1] - a[0])) if a[-1] > a[0] else None,
            'max_gap_s': float(delta.max()) if len(delta) else None,
            'backwards_stamps': int(np.sum(delta < 0)),
        }
    losses = sorted(set(losses))
    stereo_stamps = [
        samples[f'/selene/slam/stereo/{side}/image_rect'] for side in ('left', 'right')
    ]
    report = {
        'method': ('first-pose rigid SE(3), no scale fit; truth interpolated at estimate '
                   'timestamps; truth FRD child converted to FLU'),
        'rates': rates,
        'frames': {k: sorted(v) for k, v in frames.items()},
        'calibration': calibration,
        'encodings': encodings,
        'tf': tf,
        'phases': phases,
        'valid_odom_count': len(odom),
        'tracking_lost_stamps': len(losses),
        'tracking_loss_events_from_odom': lost_events,
        'tracking_loss_events_after_initialization': post_init_loss_events,
        'startup_invalid_poses': startup_invalid_poses,
        'loop_closures': loops,
        'proximity_detections': proximity,
        'map_nodes': len(nodes),
    }
    report['stereo_equal_stamp_pairs'] = len(set(stereo_stamps[0]) & set(stereo_stamps[1]))
    if len(odom) > 1 and len(truth) > 1:
        times, aligned, actual, te, re = aligned_errors(odom, truth)
        # Missing outputs matter even if RTAB-Map never publishes a lost flag.
        report['tracking_coverage'] = {
            'max_valid_odom_gap_s': float(np.diff(times).max()),
            'gaps_over_1s': int(np.sum(np.diff(times) > 1)),
            'last_valid_to_last_image_s': float(
                max(stereo_stamps[0], default=times[-1]) - times[-1]
            ),
            'valid_outputs_per_stereo_pair': len(odom) / max(1, len(stereo_stamps[0])),
        }
        report['trajectory'] = {
            'duration_s': float(times[-1] - times[0]),
            'truth_path_m': float(np.linalg.norm(np.diff(actual, axis=0), axis=1).sum()),
            'translation_rmse_m': float(np.sqrt(np.mean(te**2))),
            'translation_max_m': float(te.max()),
            'translation_end_m': float(te[-1]),
            'orientation_rmse_deg': float(np.sqrt(np.mean(re**2))),
            'orientation_max_deg': float(re.max()),
            'orientation_end_deg': float(re[-1]),
        }
        report['phase_metrics'] = {}
        for i, (start, name) in enumerate(phases):
            end = phases[i + 1][0] if i + 1 < len(phases) else np.inf
            m = (times >= start) & (times < end)
            if m.sum() < 2:
                report['phase_metrics'][name] = {'valid_poses': int(m.sum())}
                continue
            report['phase_metrics'][name] = {
                'valid_poses': int(m.sum()),
                'duration_s': float(np.ptp(times[m])),
                'estimated_displacement_m': float(np.linalg.norm(aligned[m][-1] - aligned[m][0])),
                'truth_displacement_m': float(np.linalg.norm(actual[m][-1] - actual[m][0])),
                'max_excursion_from_phase_start_m': float(
                    np.linalg.norm(aligned[m] - aligned[m][0], axis=1).max()
                ),
                'translation_rmse_m': float(np.sqrt(np.mean(te[m] ** 2))),
                'translation_max_m': float(te[m].max()),
                'translation_end_m': float(te[m][-1]),
                'orientation_end_deg': float(re[m][-1]),
            }
        with (args.output / 'trajectory.csv').open('w') as f:
            writer = csv.writer(f)
            writer.writerow(
                [
                    'stamp',
                    'est_x',
                    'est_y',
                    'est_z',
                    'gt_x',
                    'gt_y',
                    'gt_z',
                    'translation_error_m',
                    'orientation_error_deg',
                ]
            )
            writer.writerows(np.column_stack((times, aligned, actual, te, re)))
    else:
        report['trajectory'] = None
    (args.output / 'metrics.json').write_text(json.dumps(report, indent=2))
    print(
        json.dumps(
            {
                k: v
                for k, v in report.items()
                if k
                in (
                    'trajectory',
                    'phase_metrics',
                    'valid_odom_count',
                    'tracking_lost_stamps',
                    'tracking_loss_events_from_odom',
                    'map_nodes',
                    'loop_closures',
                    'proximity_detections',
                )
            },
            indent=2,
        )
    )


if __name__ == '__main__':
    main()
