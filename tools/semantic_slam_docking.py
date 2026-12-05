#!/usr/bin/env python3
"""Reuse staged docking with real Stereo/IMU pose and neural-filtered metric depth.

No MockSlamPoseProvider is instantiated. Truth is read only in the separate
evaluator executable mode, which publishes neither pose nor TF.
"""
import argparse
import copy
import json
import math
from pathlib import Path
import signal
import time

import cv2
import numpy as np
import rclpy
from rclpy.node import Node
from rclpy.parameter import Parameter
from rclpy.executors import MultiThreadedExecutor
from rclpy.signals import SignalHandlerOptions
from rclpy.qos import qos_profile_sensor_data
from cv_bridge import CvBridge
from nav_msgs.msg import Odometry
from rtabmap_msgs.msg import RGBDImage
from std_msgs.msg import Float64MultiArray, String
from std_srvs.srv import SetBool
from visualization_msgs.msg import Marker
from scipy.spatial.transform import Rotation

from continuous_mock_approach import Evidence, CAMERA, stamp
from full_mock_slam_docking import FullMockDocking
from decoupled_stereo import freeze
from berth_path_demo import filtered_points
from vessel_dataset import atomic_json

ROOT = Path(__file__).resolve().parents[1]


def metric_observation(rgb, depth, k, pose, pc):
    """Resize coherently for existing 640px YOLO/planner; retain optical Z metres."""
    h, w = depth.shape
    if rgb.shape[:2] != (h, w):
        raise ValueError('RGB/depth dimensions differ')
    k = np.array(k, dtype=float, copy=True)
    k[0] *= 640/w
    k[1] *= 480/h
    rgb = cv2.resize(rgb, (640, 480), interpolation=cv2.INTER_AREA)
    depth = cv2.resize(depth, (640, 480), interpolation=cv2.INTER_NEAREST)
    disparity = np.zeros_like(depth)
    valid = np.isfinite(depth) & (depth > 0)
    disparity[valid] = k[0, 0]*.12/depth[valid]
    # Height belongs to the gravity-aligned map, not the pitching boat frame.
    rotation = Rotation.from_quat(pose['quaternion']).as_matrix()
    v_all,u_all=np.indices(depth.shape)
    body_x=CAMERA[0]+depth
    body_y=CAMERA[1]-(u_all-k[0,2])*depth/k[0,0]
    body_z=CAMERA[2]-(v_all-k[1,2])*depth/k[1,1]
    height=rotation[2,0]*body_x+rotation[2,1]*body_y+rotation[2,2]*body_z+pose['position'][2]
    good, _ = filtered_points(depth, disparity, k, CAMERA, pc,point_height=height)
    v, u = np.nonzero(good)
    z = depth[v, u]
    body = np.column_stack((CAMERA[0]+z, CAMERA[1]-(u-k[0, 2])*z/k[0, 0],
                            CAMERA[2]-(v-k[1, 2])*z/k[1, 1]))
    points = body@rotation.T+pose['position']
    camera = rotation@CAMERA+pose['position']
    return rgb, depth, k, good, points, camera


class SemanticDocking(FullMockDocking):
    def __init__(self, output, model, cfg, evidence):
        super().__init__(output, model, cfg, evidence)
        if cfg.get('target_mode') == 'post_pair':
            from post_pair_docking import PostPairLandmarks
            self.landmarks = PostPairLandmarks(cfg, self.pc)
        if 'command_timer_sim_period_s' in cfg:
            # The unchanged guard expires after 0.5 WALL seconds. At 0.1x,
            # the inherited 0.05 ROS-second timer reaches that limit exactly.
            # Run control more frequently; do not extend the watchdog or replay
            # old PWM in a separate heartbeat process.
            period=float(cfg['command_timer_sim_period_s'])
            if not 0 < period <= .05:raise ValueError('Invalid command timer period')
            for timer in self.timers:
                if timer.callback == self.tick:timer.timer_period_ns=round(period*1e9)
            self.evidence.write('command_timer',ros_period_s=period,
                expected_wall_period_s=period/cfg['realtime_factor'],guard_wall_timeout_s=.5)
        # Native cameras belong to SLAM. Consume one coherent RGB + metric stream.
        for f in self.filters:
            self.destroy_subscription(f.sub)
        self.bridge = CvBridge()
        self.create_subscription(RGBDImage, '/selene/slam/navigation_rgbd', self.metric, 2)
        self.camera_clients = {side: self.create_client(SetBool,
            f'/selene/sensors/stereo_native/{side}/set_enabled') for side in ('left', 'right')}
        self.camera_requests = {}
        self.last_metric_source = -math.inf
        self.first_localisation = True

    def stereo(self, left, right):
        pass  # Explicitly bypass the old independent stereo worker.

    def localisation(self, msg):
        super().localisation(msg)
        if self.first_localisation:
            # GPS/site coordinates are not coordinates in the unanchored SLAM map.
            self.trajectory.clear(); self.trajectory_phases.clear()
            self.first_localisation = False
            self.evidence.write('real_slam_localisation_started', source_topic='/localization/odometry',
                frame=msg.header.frame_id, child_frame=msg.child_frame_id, pose=self.pose,
                truth_input=False, gps_site_trajectory_saved_separately=True)

    def transition(self, phase, now):
        super().transition(phase, now)
        if phase == 'MOCK_SLAM_OVERLAP':
            # Legacy enum retained to reuse the existing state machine. It is real SLAM here.
            atomic_json(self.output/'ACTIVATE_SLAM.json', self.trigger)

    def tick(self):
        super().tick()
        if self.active:
            for side, client in self.camera_clients.items():
                if side not in self.camera_requests and client.service_is_ready():
                    request = client.call_async(SetBool.Request(data=True))
                    self.camera_requests[side] = request
                    request.add_done_callback(lambda f, s=side: self.evidence.write(
                        'camera_enabled', side=s, success=f.result().success, stamp_s=self.now()))

    def metric(self, msg):
        source = stamp(msg.rgb)
        if not self.active or source <= max(self.last_metric_source, self.trigger['stamp_s']):
            return
        if abs(stamp(msg.depth)-source) > .001 or msg.depth.encoding != '32FC1':
            self.evidence.write('metric_rejected', reason='incoherent_metric_source', source=source)
            return
        with self.lock:
            if not self.poses:
                return
            pose = min(self.poses, key=lambda p:abs(p['stamp_s']-source))
            if abs(pose['stamp_s']-source) > self.mc['pose_alignment_tolerance_s']:
                self.evidence.write('metric_rejected', reason='capture_pose_unavailable', source=source,
                    nearest_pose_stamp=pose['stamp_s'])
                return
            pose = copy.deepcopy(pose)
        self.last_metric_source = source
        self.depth_worker.submit(dict(message=msg, source=source, pose=pose, queued=time.monotonic()))

    def depth_job(self, job):
        start = time.monotonic(); msg = job['message']; source = job['source']
        age = self.now()-source
        if not 0 <= age <= self.ac['perception_max_age_s']:
            self.evidence.write('discard_stale_depth', source_stamp_s=source, source_age_s=age)
            return
        rgb, depth, k, good, points, camera = metric_observation(
            self.bridge.imgmsg_to_cv2(msg.rgb, 'bgr8'), self.bridge.imgmsg_to_cv2(msg.depth, '32FC1'),
            np.array(msg.rgb_camera_info.k).reshape(3, 3), job['pose'], self.pc)
        with self.lock:
            self.local_map.integrate(camera[:2], points[:, :2], source)
            snapshot = self.local_map.snapshot()
            data = freeze(dict(source=source, pose=job['pose'], left=rgb, k=k, camera=camera,
                points=points[:, :2], depth=depth, good=good, snapshot=snapshot,
                rgb_stamp=source, depth_stamp=source, pose_capture_stamp=job['pose']['stamp_s'],
                stereo_received_mono=job['queued'], depth_completed_mono=time.monotonic()))
            self.latest_depth = data
        self.pairs += 1
        self.rates.receive('fresh_pairs', source, self.now(), time.monotonic())
        self.evidence.write('semantic_map_update', source_stamp_s=source, source_age_s=age,
            generation=snapshot['generation'], points=len(points), processing_s=time.monotonic()-start,
            pose_source='RTAB-Map Stereo/IMU', water_marked_free=False)
        self.on_depth_snapshot(data)
        if source-self.last_detection_submit >= self.cfg['detection_period_s']:
            self.last_detection_submit = source
            self.schedule_association(data)

    def save_progress(self, now):
        super().save_progress(now)
        if self.cfg.get('target_mode') == 'post_pair' and self.geometry and self.pose:
            from post_pair_docking import bow_to_wall
            self.evidence.write('bow_wall_measurement',stamp_s=now,phase=self.phase,
                bow_gap_m=bow_to_wall(self.pose,self.geometry,self.mc['hull_half_length_m']),
                desired_gap_m=self.cfg['desired_final_bow_gap_m'],source='SLAM pose and observed rear-wall map geometry')
        self.text_pub.publish(String(data=f'GPS -> Stereo/IMU SLAM\n{self.phase}\n'
            f'eWaSR + DA-V2 + {"RF-DETR posts" if self.cfg.get("target_mode")=="post_pair" else "YOLO"}\nMap generation {self.local_map.generation}\n'
            f'Locked: {self.landmarks.locked_id or "searching"}\nReal SLAM pose; no truth feedback'))


class TruthEvaluator(Node):
    """Evaluation-only process: no publishers and no TF broadcaster."""
    def __init__(self, output):
        super().__init__('test1_truth_evaluator', parameter_overrides=[Parameter('use_sim_time', value=True)])
        self.output = output; self.rows = (output/'evaluation.jsonl').open('x', buffering=1)
        self.travel = self.powered = 0.; self.previous = self.initial = self.last = None
        self.pwm = [1500.]*4; self.contacts = 0; self.first_pwm = None
        self.create_subscription(Odometry, '/sensors/odometry', self.truth, qos_profile_sensor_data)
        self.create_subscription(Float64MultiArray, '/thruster_setpoints', self.command, 10)
        self.create_subscription(Marker, '/selene/inspection/pier_contact', self.contact, 10)

    def write(self, kind, **data):
        self.rows.write(json.dumps(dict(kind=kind, **data))+'\n')

    def command(self, msg):
        self.pwm = list(msg.data)
        if self.first_pwm is None and any(v != 1500 for v in self.pwm):
            self.first_pwm = dict(stamp_s=self.get_clock().now().nanoseconds*1e-9, pwm=self.pwm)
        self.write('pwm', stamp_s=self.get_clock().now().nanoseconds*1e-9, pwm=self.pwm)

    def contact(self, msg):
        self.contacts += 1
        self.write('mainpier_contact', stamp_s=stamp(msg), points=[[p.x, p.y, p.z] for p in msg.points])

    def truth(self, msg):
        p = msg.pose.pose.position; q = msg.pose.pose.orientation
        now = stamp(msg); xy = [p.x, p.y]
        if self.initial is None:
            self.initial = xy
        if self.previous is not None and now > self.previous[0]:
            distance = math.dist(xy, self.previous[1]); self.travel += distance
            if any(v != 1500 for v in self.pwm): self.powered += distance
        self.previous = now, xy
        self.last = dict(stamp_s=now, position_ned=[p.x,p.y,p.z], quaternion_ned=[q.x,q.y,q.z,q.w],
            speed_mps=math.hypot(msg.twist.twist.linear.x,msg.twist.twist.linear.y))
        self.write('truth', **self.last, travel_m=self.travel, powered_travel_m=self.powered)

    def close(self):
        atomic_json(self.output/'evaluation_summary.json', dict(initial_position_ned=self.initial,
            final=self.last, travelled_m=self.travel, powered_travelled_m=self.powered,
            first_non_neutral_pwm=self.first_pwm, mainpier_contacts=self.contacts,
            contact_coverage='MainPier sensor only; other-body contacts unverified'))
        self.rows.close()


def main():
    parser = argparse.ArgumentParser(); parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--evaluator', action='store_true'); args = parser.parse_args()
    rclpy.init(args=['--ros-args', '-r', '/map:=/selene/navigation/observed_map',
        '-r', '/selene/mock_slam/activate:=/selene/navigation/activate',
        '-r', '/selene/mock_slam/landmarks:=/selene/navigation/landmarks',
        '-r', '/selene/mock_slam/path:=/selene/navigation/path',
        '-r', '/selene/mock_slam/entry_submap:=/selene/navigation/entry_submap'],
        signal_handler_options=SignalHandlerOptions.NO)
    if args.evaluator:
        node = TruthEvaluator(args.output)
    else:
        import torch
        from ultralytics import YOLO
        torch.set_num_threads(2); cv2.setNumThreads(1)
        cfg = json.loads((args.output/'docking.json').read_text())
        if cfg.get('target_mode') == 'post_pair':
            from post_pair_docking import PostDetector
            model = PostDetector(cfg['detector_weights'])
        else:
            model = YOLO('./github_export/stereo-inertial-usv-docking/models/legacy_detector.pt')
        model.predict(np.zeros((480,640,3),np.uint8), imgsz=640, device='cpu', verbose=False)
        evidence = Evidence(args.output)
        node = SemanticDocking(args.output, model, cfg, evidence)
        (args.output/'CONTROLLER_READY').write_text('YOLO warm; GPS/IMU control ready\n')
    executor = MultiThreadedExecutor(num_threads=3); executor.add_node(node)
    def interrupt(*_): raise KeyboardInterrupt()
    signal.signal(signal.SIGINT, interrupt); signal.signal(signal.SIGTERM, interrupt)
    try:
        while rclpy.ok() and not getattr(node, 'done', False): executor.spin_once(timeout_sec=.05)
    except KeyboardInterrupt:
        if not args.evaluator: node.reason = node.reason or 'MANUAL_OR_RUNNER_SHUTDOWN'
    finally:
        node.close(); executor.shutdown(); node.destroy_node(); rclpy.try_shutdown()


if __name__ == '__main__': main()
