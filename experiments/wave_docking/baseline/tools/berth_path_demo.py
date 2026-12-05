#!/usr/bin/env python3
"""Exactly two read-only RGB -> stereo -> local car-like planning snapshots.

Reuses the existing paused Selene capture/respawn host, not its dataset collector.
No actuator publishers, GPS, truth or localization subscriptions. Capture pose
metadata is saved only as a setup label and never passed into the planner.
"""
import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import random
import signal
import subprocess
import time

import cv2
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.collections import PatchCollection
from matplotlib.patches import Circle
import numpy as np
from scipy.spatial import cKDTree
import yaml

from vessel_dataset import stereo_depth

ROOT = Path(__file__).resolve().parents[1]


def save_json(path, value):
    path.write_text(json.dumps(value, indent=2, allow_nan=False)+'\n')


def select_detection(detections, tolerance, seed):
    if not detections:
        return None, []
    maximum = max(d['confidence'] for d in detections)
    tied = [i for i, d in enumerate(detections) if maximum-d['confidence'] <= tolerance]
    return (random.Random(seed).choice(tied) if len(tied) > 1 else tied[0]), tied


def filtered_points(depth, disparity, intrinsic, camera, cfg, point_height=None):
    """Same height, disparity consistency and 5x5 support gates as StereoScan."""
    fy, fx, cx, cy = intrinsic[1, 1], intrinsic[0, 0], intrinsic[0, 2], intrinsic[1, 2]
    v, u = np.indices(depth.shape)
    lateral = -(u-cx)*depth/fx
    height = camera[2]-(v-cy)*depth/fy if point_height is None else point_height
    good = (np.isfinite(depth) & (depth >= cfg['minimum_depth_m']) &
            (np.hypot(depth, lateral) <= cfg['maximum_depth_m']) &
            (height >= cfg['minimum_height_m']) & (height <= cfg['maximum_height_m']))
    good &= np.abs(disparity-cv2.medianBlur(disparity, 5)) <= 0.25
    good &= cv2.boxFilter(good.astype(np.float32), -1, (5, 5), normalize=False) >= 12
    points = np.column_stack((camera[0]+depth[good], camera[1]+lateral[good]))
    if len(points):
        _, indices = np.unique(np.floor(points/cfg['obstacle_voxel_m']), axis=0, return_index=True)
        points = points[indices]
    return good, points


def estimate_target(detection, depth, good, intrinsic, camera, cfg):
    x1, y1, x2, y2 = detection['xyxy']
    height, width = depth.shape
    centre_u, centre_v = (x1+x2)/2, (y1+y2)/2
    bearing = math.atan2(-(centre_u-intrinsic[0, 2]), intrinsic[0, 0])
    band = max(3, min(20, round((x2-x1)*cfg['boundary_band_fraction'])))
    masks, stats, medians = [], [], []
    for side, edge in (('left', x1), ('right', x2)):
        mask = np.zeros(depth.shape, bool)
        mask[max(0, int(y1)):min(height, math.ceil(y2)),
             max(0, int(edge)-band):min(width, int(edge)+band+1)] = True
        values = depth[mask & good]
        if len(values):
            median = float(np.median(values))
            mad = float(np.median(np.abs(values-median)))
            values = values[np.abs(values-median) <= max(0.15, 3*1.4826*mad)]
        count = int(mask.sum())
        stats.append({'side': side, 'band_pixels': count, 'used_pixels': len(values),
                      'valid_percentage': 100*len(values)/max(1, count)})
        medians.append(float(np.median(values)) if len(values) else None)
        masks.append(mask)
    percentage = 100*sum(s['used_pixels'] for s in stats)/max(1, sum(s['band_pixels'] for s in stats))
    result = dict(bearing_rad=bearing, bearing_deg=math.degrees(bearing),
                  centre_pixel=[centre_u, centre_v], valid_depth_percentage=percentage,
                  boundary_statistics=stats, boundary_axial_medians_m=medians,
                  range_m=None, target_local_m=None, goal_local_m=None,
                  status='target depth unavailable')
    if (any(s['used_pixels'] < cfg['minimum_boundary_pixels'] for s in stats) or
            percentage < cfg['minimum_valid_depth_percentage']):
        result['reason'] = 'Insufficient supported, non-water stereo depth on both boundary bands'
        return result, masks
    if abs(medians[0]-medians[1]) > max(1.0, 0.25*sum(medians)/2):
        result['reason'] = 'Left/right boundary ranges disagree; no reliable entrance depth'
        return result, masks
    axial = sum(medians)/2
    distance = axial/math.cos(bearing)
    target = np.array([camera[0]+axial, camera[1]+distance*math.sin(bearing)])
    goal = target-cfg['stand_off_m']*target/np.linalg.norm(target)
    result.update(status='estimated', range_m=distance, axial_depth_m=axial,
                  target_local_m=target.tolist(), goal_local_m=goal.tolist(),
                  method='Median/MAD on each boundary; equal-weight axial medians, centre ray')
    return result, masks


def candidate_paths(goal, cfg):
    """Small straight-then-arc family; goal position free of final-yaw constraint.

    Each exact arc begins tangent to +X and ends at the goal. Arc length is
    positive, heading is continuous, and curvature is constant or zero. This
    finite family is deliberately not a complete Dubins/Hybrid-A* search.
    """
    gx, gy = goal
    for prefix in cfg['straight_prefixes_m']:
        dx = gx-prefix
        if dx <= 0.05:
            continue
        angle = 2*math.atan2(gy, dx)
        curvature = 2*gy/(dx*dx+gy*gy)
        if abs(curvature) > 1/cfg['minimum_turning_radius_m']:
            continue
        length = angle/curvature if abs(curvature) > 1e-9 else dx
        straight = np.linspace(0, prefix, max(1, math.ceil(prefix/cfg['path_step_m']))+1)
        arc = np.linspace(0, length, math.ceil(length/cfg['path_step_m'])+1)
        theta = curvature*arc
        ax = np.sin(theta)/curvature if abs(curvature) > 1e-9 else arc
        ay = (1-np.cos(theta))/curvature if abs(curvature) > 1e-9 else np.zeros_like(arc)
        path = np.vstack((np.column_stack((straight, straight*0, straight*0)),
                          np.column_stack((prefix+ax, ay, theta))[1:]))
        yield dict(straight_prefix_m=prefix, length_m=prefix+length,
                   max_curvature_per_m=abs(curvature)), path


def plan_path(goal, obstacles, cfg):
    summary, valid = [], []
    radius = cfg['hull_half_width_m']+cfg['safety_margin_m']
    tree = cKDTree(obstacles) if len(obstacles) else None
    for detail, path in candidate_paths(goal, cfg):
        directions = np.column_stack((np.cos(path[:, 2]), np.sin(path[:, 2])))
        centres = np.vstack([path[:, :2]+offset*directions for offset in cfg['hull_circle_offsets_m']])
        nearest = float(tree.query(centres)[0].min()) if tree is not None else None
        # Bounds movement of any covering circle between adjacent path samples.
        guard = cfg['path_step_m']/2*(1+max(map(abs, cfg['hull_circle_offsets_m']))*detail['max_curvature_per_m'])
        clearance = nearest-radius-guard if nearest is not None else None
        detail.update(minimum_path_clearance_m=clearance, collision_free=clearance is not None and clearance > 0)
        summary.append(detail)
        if detail['collision_free']:
            valid.append((detail, path))
    chosen = min(valid, key=lambda pair: pair[0]['length_m']) if valid else None
    return chosen, summary


def save_plots(output, obstacles, target, chosen, candidates, cfg, status):
    radius = cfg['hull_half_width_m']+cfg['safety_margin_m']
    for filename, show_path in (('obstacles.png', False), ('path.png', True)):
        fig, ax = plt.subplots(figsize=(9, 7))
        if len(obstacles):
            ax.add_collection(PatchCollection([Circle(p, radius) for p in obstacles],
                                              color='tomato', alpha=0.10, linewidth=0))
            ax.scatter(obstacles[:, 0], obstacles[:, 1], s=3, color='firebrick', label='Depth obstacle points')
        ax.scatter([0], [0], marker='^', color='black', s=80, label='Selene start (0, 0, 0)')
        ax.arrow(0, 0, 0.8, 0, width=0.025, color='black')
        extent = 12.0
        if target and target['target_local_m']:
            point, goal = target['target_local_m'], target['goal_local_m']
            ax.scatter(*point, marker='x', s=100, color='purple', label='Estimated entrance')
            ax.scatter(*goal, marker='*', s=140, color='green', label='1 m stand-off goal')
            extent = max(extent, goal[0]+3)
            if show_path:
                for _, path in candidate_paths(goal, cfg):
                    ax.plot(path[:, 0], path[:, 1], color='gray', alpha=0.35, linewidth=1)
        if show_path and chosen:
            detail, path = chosen
            ax.plot(path[:, 0], path[:, 1], color='royalblue', linewidth=2.5, label=f"Shortest valid candidate: {detail['length_m']:.2f} m")
            for row in path[::max(1, len(path)//8)]:
                ax.arrow(row[0], row[1], 0.25*math.cos(row[2]), 0.25*math.sin(row[2]), width=0.025, color='royalblue')
        ax.set(xlim=(-1.5, min(28, extent)), ylim=(-8, 8), xlabel='Boat-local forward X (m)', ylabel='Boat-local left Y (m)')
        ax.set_aspect('equal')
        ax.grid(alpha=0.3)
        ax.legend(loc='upper right', fontsize=8)
        ax.set_title(f"{output.name}: {status}\nForward only; Rmin={cfg['minimum_turning_radius_m']:.1f} m; inflation={radius:.3f} m")
        fig.text(0.5, 0.015, 'Sparse depth: unseen/invalid regions are unverified. No path execution.', ha='center', fontsize=9)
        fig.tight_layout(rect=(0, 0.03, 1, 1))
        fig.savefig(output/filename, dpi=150)
        plt.close(fig)


def annotate_rgb(left, detections, selected, target, masks, status):
    """Readable numbered boxes and a separate confidence legend, no inference."""
    annotated = left.copy()
    for mask in masks:
        annotated[mask] = (0.65*annotated[mask]+0.35*np.array([255, 0, 255])).astype(np.uint8)
    for i, detection in enumerate(detections):
        x1, y1, x2, y2 = map(round, detection['xyxy'])
        color = (0, 255, 0) if i == selected else (0, 180, 255)
        cv2.rectangle(annotated, (x1, y1), (x2, y2), color, 2)
        cv2.putText(annotated, f'#{i}', (max(0, x1), max(15, y1-5)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1, cv2.LINE_AA)
    if target:
        cv2.drawMarker(annotated, tuple(map(round, target['centre_pixel'])), (255, 255, 0), cv2.MARKER_CROSS, 14, 2)
    annotated = cv2.copyMakeBorder(annotated, 0, 65+22*len(detections), 0, 0, cv2.BORDER_CONSTANT)
    cv2.putText(annotated, status, (8, 500), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1, cv2.LINE_AA)
    detail = 'No target estimate'
    if target:
        detail = f"Range {target['range_m']:.3f}m; bearing {target['bearing_deg']:.2f}deg" if target['range_m'] else 'Target depth unavailable'
    cv2.putText(annotated, detail, (8, 522), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 0), 1, cv2.LINE_AA)
    for i, detection in enumerate(detections):
        color = (0, 255, 0) if i == selected else (0, 180, 255)
        label = f"#{i} {detection['class_name']}  confidence={detection['confidence']:.4f}"+('  SELECTED' if i == selected else '')
        cv2.putText(annotated, label, (8, 547+22*i), cv2.FONT_HERSHEY_SIMPLEX, 0.48, color, 1, cv2.LINE_AA)
    return annotated


def process_snapshot(left, right, intrinsic, baseline, camera, model, cfg, depth_cfg, output, seed):
    cv2.imwrite(str(output/'left_rgb.png'), left)
    # RGB-only YOLO runs BEFORE stereo depth is calculated or queried.
    prediction = model.predict(source=left, imgsz=640, conf=cfg['confidence_threshold'],
                               iou=cfg['nms_iou'], max_det=100, device='cpu', verbose=False, save=False)[0]
    detections = [dict(index=i, class_id=int(box.cls.item()),
                       class_name=model.names[int(box.cls.item())], confidence=float(box.conf.item()),
                       xyxy=box.xyxy[0].cpu().tolist()) for i, box in enumerate(prediction.boxes)]
    selected, tied = select_detection(detections, cfg['tie_tolerance'], seed)
    depth_mm, validity, disparity = stereo_depth(left, right, intrinsic[0, 0], baseline, depth_cfg)
    depth = depth_mm.astype(np.float32)*0.001
    depth[validity == 0] = np.nan
    good, obstacles = filtered_points(depth, disparity, intrinsic, camera, cfg)
    cv2.imwrite(str(output/'depth_mm.png'), depth_mm)
    fig, ax = plt.subplots(figsize=(9, 6))
    cmap = plt.colormaps['turbo'].copy()
    cmap.set_bad('black')
    im = ax.imshow(np.ma.masked_invalid(depth), cmap=cmap, vmin=cfg['minimum_depth_m'], vmax=cfg['maximum_depth_m'])
    fig.colorbar(im, ax=ax, label='Stereo optical-axis depth (m); invalid = black')
    ax.set_title('Existing SGBM + left/right, texture and photometric validity filters')
    fig.tight_layout()
    fig.savefig(output/'depth.png', dpi=150)
    plt.close(fig)
    target, chosen, candidates, masks = None, None, [], []
    status = 'no detections'
    if selected is not None:
        target, masks = estimate_target(detections[selected], depth, good, intrinsic, camera, cfg)
        status = target['status']
        if status == 'estimated':
            chosen, candidates = plan_path(target['goal_local_m'], obstacles, cfg)
            status = 'valid path against observed obstacles' if chosen else 'no collision-free path'
    annotated = annotate_rgb(left, detections, selected, target, masks, status)
    cv2.imwrite(str(output/'annotated.png'), annotated)
    save_plots(output, obstacles, target, chosen, candidates, cfg, status)
    if chosen:
        np.savetxt(output/'path.csv', chosen[1], delimiter=',', header='forward_m,left_m,yaw_rad', comments='')
    np.savetxt(output/'obstacles.csv', obstacles, delimiter=',', header='forward_m,left_m', comments='')
    result = dict(status=status, detections=detections,
                  selected_detection=detections[selected] if selected is not None else None,
                  tie_candidate_indices=tied, tie_breaking_seed=seed if len(tied)>1 else None,
                  random_seed=seed, target=target,
                  target_bearing_deg=target['bearing_deg'] if target else None,
                  target_range_m=target['range_m'] if target else None,
                  valid_depth_percentage=target['valid_depth_percentage'] if target else None,
                  path_length_m=chosen[0]['length_m'] if chosen else None,
                  minimum_path_clearance_m=chosen[0]['minimum_path_clearance_m'] if chosen else None,
                  maximum_curvature_per_m=chosen[0]['max_curvature_per_m'] if chosen else None,
                  valid_path_found=chosen is not None, candidates=candidates,
                  obstacle_points=len(obstacles), full_image_valid_depth_percentage=100*float(np.isfinite(depth).mean()),
                  coordinate_frame='selene/base_link: forward X, left Y; start yaw=0',
                  model_task=model.task, model_names=model.names,
                  limitation='Class is quay-detection, not a verified berth-entrance label. Sparse stereo does not certify unobserved space; finite candidate family is incomplete. No execution.',
                  clearance_definition='Minimum distance from swept covering circles to observed points minus inflated radius and intersample motion bound')
    save_json(output/'result.json', result)
    print(f"{output.name}: {status}; detections={len(detections)}; selected={selected}; range={result['target_range_m']}", flush=True)
    return result


def capture_two(model, cfg, output):
    import rclpy
    from rclpy.node import Node
    from rclpy.parameter import Parameter
    from rclpy.parameter_client import AsyncParameterClient
    from sensor_msgs.msg import CameraInfo, Image
    from stonefish_ros2.srv import Respawn
    from cv_bridge import CvBridge

    rclpy.init()
    node = Node('berth_path_demo')
    messages, subscriptions = {}, []
    prefix = '/selene/sensors/stereo_native'
    for side in ('left', 'right'):
        for suffix, cls in (('image_color', Image), ('camera_info', CameraInfo)):
            key = f'{side}/{suffix}'
            subscriptions.append(node.create_subscription(cls, f'{prefix}/{key}',
                                 lambda msg, k=key: messages.__setitem__(k, msg), 20))
    client = node.create_client(Respawn, '/selene/dataset/capture')
    params = AsyncParameterClient(node, '/vessel_dataset_simulator')

    def wait(predicate, timeout, label):
        deadline = time.monotonic()+timeout
        while not predicate():
            if time.monotonic() > deadline:
                raise RuntimeError(f'Timeout: {label}; no automatic retry')
            rclpy.spin_once(node, timeout_sec=0.05)

    bridge = CvBridge()
    results = []
    try:
        wait(lambda: client.service_is_ready() and params.services_are_ready(), 120, 'paused Selene host')
        wait(lambda: all(node.count_publishers(f'{prefix}/{key}') == 1 for key in
                        ('left/image_color', 'right/image_color', 'left/camera_info', 'right/camera_info')), 20, 'stereo publishers')
        future = params.set_parameters([Parameter('sun_azimuth_deg', value=180.0),
                                        Parameter('sun_elevation_deg', value=70.0)])
        wait(future.done, 10, 'fixed noon lighting')
        if not all(r.successful for r in future.result().results):
            raise RuntimeError('Fixed lighting configuration rejected')
        runtime = json.loads((ROOT/'config/vessel_runtime.json').read_text())['stereo']
        camera = [runtime['x_m'], -runtime['y_center_m']+runtime['baseline_m']/2, -runtime['z_m']]
        depth_cfg = yaml.safe_load((ROOT/'config/vessel_stereo_depth.yaml').read_text())
        for number, test in enumerate(cfg['tests']):
            folder = output/test['name']
            folder.mkdir()
            messages.clear()
            request = Respawn.Request(name='selene')
            request.origin.position.x, request.origin.position.y, request.origin.position.z = test['spawn_ned']
            request.origin.orientation.z = math.sin(math.radians(test['heading_deg'])/2)
            request.origin.orientation.w = math.cos(math.radians(test['heading_deg'])/2)
            # Exactly one service request per predefined test, no pose search.
            future = client.call_async(request)
            wait(future.done, 60, test['name']+' capture')
            response = future.result()
            if not response.success:
                raise RuntimeError(response.message)
            save_json(folder/'setup_only.json', {'predefined_view': test, 'capture_metadata': json.loads(response.message),
                                                'usage': 'Setup label only; not provided to detector, estimator or planner'})
            wait(lambda: len(messages) == 4, 15, 'one complete native stereo pair')
            stamps = {m.header.stamp.sec*1000000000+m.header.stamp.nanosec for m in messages.values()}
            if len(stamps) != 1:
                raise RuntimeError('Stereo images/CameraInfo are not exactly synchronized')
            infos = [messages[f'{s}/camera_info'] for s in ('left', 'right')]
            for info in infos:
                if (info.width, info.height) != (640, 480) or not np.allclose(info.d, 0) or not np.allclose(np.array(info.r).reshape(3, 3), np.eye(3)):
                    raise RuntimeError('Expected existing identity-rectified benchmark pinhole cameras')
            intrinsic = np.array(infos[0].k).reshape(3, 3)
            baseline = -infos[1].p[3]/infos[1].p[0]
            if not np.allclose(infos[0].k, infos[1].k) or abs(baseline-0.12) > 1e-5:
                raise RuntimeError('Unexpected stereo intrinsics/baseline')
            save_json(folder/'calibration.json', {'stamp_ns': next(iter(stamps)), 'K': intrinsic.tolist(),
                       'baseline_m': baseline, 'camera_xyz_flu_m': camera,
                       'frames': [i.header.frame_id for i in infos],
                       'encodings': [messages[f'{s}/image_color'].encoding for s in ('left', 'right')],
                       'rectification': 'Existing parallel ideal pinhole pair; identity rectification verified'})
            left, right = [bridge.imgmsg_to_cv2(messages[f'{s}/image_color'], 'bgr8') for s in ('left', 'right')]
            results.append(process_snapshot(left, right, intrinsic, baseline, camera, model, cfg,
                                            depth_cfg, folder, cfg['random_seed']+number))
        save_json(output/'interfaces.json', {
            'subscriptions': node.get_subscriber_names_and_types_by_node('berth_path_demo', '/'),
            'actuator_topic_publishers': {t: [i.node_name for i in node.get_publishers_info_by_topic(t)]
                                         for t in ('/thruster_setpoints', '/servo_setpoints', '/selene/manual/thruster_setpoints')},
            'capture_requests': 2, 'inference_calls': 2})
    finally:
        node.destroy_node()
        rclpy.try_shutdown()
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', type=Path, default=ROOT/'config/berth_path_demo.json')
    parser.add_argument('--output', type=Path, default=ROOT/'validation/berth_path_demo')
    args = parser.parse_args()
    cfg = json.loads(args.config.read_text())
    if len(cfg['tests']) != 2 or [t['name'] for t in cfg['tests']] != ['test_1', 'test_2']:
        raise ValueError('Exactly the two predefined tests are required')
    if any((args.output/t['name']).exists() for t in cfg['tests']):
        raise FileExistsError('Snapshot results already exist; refusing overwrite or automatic rerun')
    from ultralytics import YOLO, __version__
    import torch
    torch.set_num_threads(2)
    cv2.setNumThreads(2)
    model_path = Path(cfg['model'])
    before = hashlib.sha256(model_path.read_bytes()).hexdigest()
    model = YOLO(str(model_path))
    if model.task != 'detect':
        raise RuntimeError(f'Inspected model was detection; actual task is {model.task}. Stop without misusing outputs.')
    args.output.mkdir(parents=True, exist_ok=True)
    save_json(args.output/'configuration.json', cfg)
    save_json(args.output/'model_metadata.json', {'path': str(model_path), 'sha256': before, 'task': model.task,
              'class_names': model.names, 'checkpoint_version': model.ckpt.get('version'),
              'ultralytics_version': __version__, 'torch_version': torch.__version__, 'input': 'RGB only'})
    command = ['ros2', 'launch', 'docking_sim', 'vessel_site.launch.py', 'dataset_mode:=true',
               'use_sim_time:=true', 'control_source:=manual', 'camera_profile:=benchmark',
               'camera_mode:=stereo', 'inspection_cameras:=false', 'ocean_state:=0',
               'rain:=0', 'fog:=0', 'snow:=0', 'sea_spray:=0', 'start_stereo_adapter:=false',
               'start_weather_node:=false', 'graphics_quality:=minimal']
    log = open(args.output/'runtime.log', 'x')
    process = subprocess.Popen(command, stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
    try:
        results = capture_two(model, cfg, args.output)
        lines = ['# Two-snapshot berth/path prototype', '', 'Exactly two predefined views; no motion commands or execution.', '',
                 'Model task: detection. Its sole label is `quay-detection`; detections are candidate entrances, not semantically verified berth slots.', '',
                 '| Test | Detections | Selected confidence | Range (m) | Boundary valid depth | Path result |',
                 '|---|---:|---:|---:|---:|---|']
        for test, r in zip(cfg['tests'], results):
            selected = r['selected_detection']
            confidence = f"{selected['confidence']:.4f}" if selected else 'N/A'
            distance = f"{r['target_range_m']:.3f}" if r['target_range_m'] is not None else 'unavailable'
            percentage = f"{r['valid_depth_percentage']:.2f}%" if r['valid_depth_percentage'] is not None else 'N/A'
            lines.append(f"| {test['name']} | {len(r['detections'])} | {confidence} | {distance} | {percentage} | {r['status']} |")
        lines += ['', 'Local axes: X forward, Y left. Bearing uses the detection centre and left intrinsics. Range uses median/MAD depth in both boundary bands, never the centre pixel. Invalid, inconsistent, low-texture and water-height samples are rejected using existing stereo filters.', '',
                  'Planning uses six forward straight-then-arc candidates with minimum radius 2 m, 5 cm sampling, a 1 m stand-off goal, and 0.595126 m obstacle inflation. Three overlapping hull-covering circles account for vessel length. Collision checks include an intersample motion bound. The shortest valid candidate is selected; this finite family is not a complete planner.', '',
                  'Sparse stereo observes only some surfaces. Invalid depth is not evidence of free water; unseen space remains unverified. A valid result only means clearance from observed obstacle points. Bounding-box edges may describe quay surfaces rather than actual berth jambs. No path was executed.', '',
                  'Saved per view: `left_rgb.png`, `annotated.png`, `depth.png`, `depth_mm.png`, `obstacles.png`, `path.png`, `result.json`, calibration and setup labels. `path.csv` exists only for a valid path.', '',
                  'The existing paused capture/respawn mechanism supplied exactly two snapshots. No dataset collector, AMCL, SLAM, GPS or ground-truth planner inputs were used. Ground-truth capture metadata is isolated in `setup_only.json`.', '',
                  'API reference: [Ultralytics prediction results](https://docs.ultralytics.com/modes/predict/) (`boxes`, confidence and class output).']
        (args.output/'REPORT.md').write_text('\n'.join(lines)+'\n')
    finally:
        os.killpg(process.pid, signal.SIGINT)
        try:
            process.wait(timeout=15)
        except subprocess.TimeoutExpired:
            os.killpg(process.pid, signal.SIGTERM)
            process.wait(timeout=10)
        log.close()
        after = hashlib.sha256(model_path.read_bytes()).hexdigest()
        save_json(args.output/'model_preservation.json', {'before_sha256': before, 'after_sha256': after, 'unchanged': before == after})
        if before != after:
            raise RuntimeError('Model hash unexpectedly changed')


if __name__ == '__main__':
    main()
