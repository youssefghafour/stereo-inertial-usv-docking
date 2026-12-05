#!/usr/bin/env python3
"""GPS handoff, observed-only Mock SLAM mapping, independent continuous planning.

Simulation research only. The sole true-pose reader is MockSlamPoseProvider.
No global occupancy map or mapped-berth database is loaded. Low-level command
limits and manual stop are reused; no new runtime safety-abort layers are added.
"""
import argparse
from collections import deque
import copy
import json
import math
from pathlib import Path
import signal
import threading
import time

import cv2
import message_filters
import numpy as np
import rclpy
from rclpy.executors import MultiThreadedExecutor
from rclpy.node import Node
from rclpy.parameter import Parameter
from rclpy.qos import QoSProfile, ReliabilityPolicy, DurabilityPolicy, HistoryPolicy, qos_profile_sensor_data
from rclpy.signals import SignalHandlerOptions
from scipy.spatial.transform import Rotation
from geometry_msgs.msg import TransformStamped, PoseStamped
from nav_msgs.msg import Odometry, OccupancyGrid, Path as RosPath
from sensor_msgs.msg import CameraInfo, Image
from std_msgs.msg import Bool, Float64MultiArray, String
from tf2_ros import TransformBroadcaster
from visualization_msgs.msg import Marker
import yaml

from gps_imu_quay_approach import Approach, force_pwm
from vessel_berth_approach import forward_pwm
from vessel_dataset import stereo_depth, atomic_json
from berth_path_demo import filtered_points
from mapped_stereo_support import supported_obstacles
from vessel_stereo_rate_audit import native_camera_info, valid_stereo_calibration, RateWindow
from decoupled_stereo import LatestWorker, freeze
from incremental_mock_mapping import ObservedMap, Landmarks, observed_entrances, associate_observed, plan_local, project_point
from mapped_reverse_control import signed_pursuit, reverse_pwm, NeutralGearStop
from mapped_berth_geometry import wrap
from mock_slam_provider import NED_TO_ENU, FRD_TO_FLU
from vessel_slam_frames import SensorFrames

ROOT = Path(__file__).resolve().parents[1]
CAMERA = np.array([.596, .06, .23])
LATCHED = QoSProfile(depth=1, reliability=ReliabilityPolicy.RELIABLE,
                     durability=DurabilityPolicy.TRANSIENT_LOCAL)
SENSOR = QoSProfile(depth=20, reliability=ReliabilityPolicy.RELIABLE,
                    durability=DurabilityPolicy.VOLATILE, history=HistoryPolicy.KEEP_LAST)


def stamp(msg):
    return msg.header.stamp.sec+msg.header.stamp.nanosec*1e-9


def json_value(value):
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    raise TypeError(type(value).__name__)


class Evidence:
    def __init__(self, output):
        self.output = output
        self.lock = threading.Lock()
        self.file = (output/'events.jsonl').open('x', buffering=1)

    def write(self, kind, **data):
        with self.lock:
            self.file.write(json.dumps(dict(kind=kind, **data), default=json_value)+'\n')


class MockSlamPoseProvider(Node):
    """Only true-pose subscriber. Generic pose/TF enabled by the GPS trigger.

    The fixed ENU map and ideal odometry coincide: map->odom is identity;
    odom->base_link carries converted Stonefish pose. Neither edge is estimated.
    """
    def __init__(self, cfg, evidence):
        super().__init__('incremental_mock_slam_provider', parameter_overrides=[Parameter('use_sim_time', value=True)])
        self.cfg, self.evidence = cfg, evidence
        self.active = False
        self.publisher = self.create_publisher(Odometry, '/localization/odometry', 20)
        self.tf = TransformBroadcaster(self)
        self.create_subscription(Bool, '/selene/mock_slam/activate', self.activate, LATCHED)
        self.create_subscription(Odometry, '/sensors/odometry', self.truth, qos_profile_sensor_data)
        self.create_subscription(Float64MultiArray, '/thruster_setpoints', self.pwm, 10)
        self.create_subscription(Marker, '/selene/inspection/pier_contact', self.contact, 10)
        self.previous = self.initial = self.last = None
        self.travel = self.powered_travel = 0.
        self.actual_pwm = [1500.]*4
        self.first_pwm = None
        self.contacts = 0
        self.last_record = 0.

    def activate(self, msg):
        self.active = bool(msg.data)

    def pwm(self, msg):
        self.actual_pwm = list(msg.data)
        now = self.get_clock().now().nanoseconds*1e-9
        if self.first_pwm is None and any(v != 1500 for v in self.actual_pwm):
            self.first_pwm = dict(stamp_s=now, pwm=self.actual_pwm)
        self.evidence.write('guarded_pwm', stamp_s=now, pwm=self.actual_pwm)

    def contact(self, msg):
        # Existing sensor monitors MainPier. Do not claim complete contact coverage.
        self.contacts += 1
        self.evidence.write('mainpier_contact', stamp_s=stamp(msg), points=[dict(x=p.x, y=p.y, z=p.z) for p in msg.points])

    def truth(self, msg):
        if msg.header.frame_id != 'world_ned':
            raise ValueError('Unexpected Stonefish pose basis')
        p, q = msg.pose.pose.position, msg.pose.pose.orientation
        position = NED_TO_ENU@np.array([p.x, p.y, p.z])
        matrix = NED_TO_ENU@Rotation.from_quat([q.x, q.y, q.z, q.w]).as_matrix()@FRD_TO_FLU
        quaternion = Rotation.from_matrix(matrix).as_quat()
        yaw = math.atan2(matrix[1, 0], matrix[0, 0])
        result = Odometry()
        result.header.stamp = msg.header.stamp
        result.header.frame_id, result.child_frame_id = 'map', 'base_link'
        result.pose.pose.position.x, result.pose.pose.position.y, result.pose.pose.position.z = map(float, position)
        result.pose.pose.orientation.x, result.pose.pose.orientation.y, result.pose.pose.orientation.z, result.pose.pose.orientation.w = map(float, quaternion)
        for source, target in ((msg.twist.twist.linear, result.twist.twist.linear), (msg.twist.twist.angular, result.twist.twist.angular)):
            target.x, target.y, target.z = source.x, -source.y, -source.z
        for i in (0, 7, 14):
            result.pose.covariance[i] = self.cfg['ideal_position_variance_m2']
        for i in (21, 28, 35):
            result.pose.covariance[i] = self.cfg['ideal_angle_variance_rad2']
        if self.active:
            self.publisher.publish(result)
            fixed = TransformStamped()
            fixed.header.stamp, fixed.header.frame_id, fixed.child_frame_id = msg.header.stamp, 'map', 'odom'
            fixed.transform.rotation.w = 1.
            moving = TransformStamped()
            moving.header.stamp, moving.header.frame_id, moving.child_frame_id = msg.header.stamp, 'odom', 'base_link'
            moving.transform.translation.x, moving.transform.translation.y, moving.transform.translation.z = map(float, position)
            moving.transform.rotation = result.pose.pose.orientation
            self.tf.sendTransform([fixed, moving])
        now = stamp(msg)
        pose = [*position[:2], yaw]
        if self.initial is None:
            self.initial = pose
        if self.previous is not None and now > self.previous[0]:
            distance = math.dist(pose[:2], self.previous[1][:2])
            self.travel += distance
            if any(v != 1500 for v in self.actual_pwm):
                self.powered_travel += distance
        self.previous = now, pose
        self.last = dict(stamp_s=now, pose=pose, speed_mps=math.hypot(result.twist.twist.linear.x, result.twist.twist.linear.y))
        if now-self.last_record >= .1:
            self.last_record = now
            self.evidence.write('provider_evaluation', **self.last, travel_m=self.travel,
                                powered_travel_m=self.powered_travel, output_enabled=self.active)

    def summary(self):
        return dict(initial_pose=self.initial, final_pose=self.last, travelled_distance_m=self.travel,
                    powered_distance_m=self.powered_travel, first_non_neutral=self.first_pwm,
                    mainpier_contact_messages=self.contacts,
                    contact_coverage='Existing MainPier monitor only; not complete scene collision coverage')


class ContinuousApproach(Approach):
    def __init__(self, output, model, cfg, evidence):
        # Reuse GPS estimation, GPS approach law, manual stop and actuator publisher.
        super().__init__()
        self.set_parameters([Parameter('use_sim_time', value=True)])
        self.output, self.model, self.cfg, self.evidence = output, model, cfg, evidence
        self.pc = json.loads((ROOT/'config/berth_path_demo.json').read_text())
        self.ac = json.loads((ROOT/'config/autonomous_berth_approach.json').read_text())
        self.ac.update(cfg.get('motion_overrides', {}))
        self.pc['path_step_m'] = cfg.get('planner_path_step_m', self.pc['path_step_m'])
        self.mc = json.loads((ROOT/'config/mapped_berth_approach.json').read_text())
        self.rc = json.loads((ROOT/'config/mapped_reverse_alignment.json').read_text())
        self.depth_cfg = yaml.safe_load((ROOT/'config/vessel_stereo_depth.yaml').read_text())
        self.waypoint = self.goal = tuple(cfg['gps_wait_pose_site_xy'])
        self.phase = 'GPS_APPROACH'
        self.active = False
        self.trigger = None
        self.done = False
        self.reason = None
        self.start_stamp = None
        self.hold_since = None
        self.lock = threading.RLock()
        self.local_map = ObservedMap(cfg)
        self.landmarks = Landmarks(cfg, self.pc)
        self.poses = deque(maxlen=1200)
        self.pose = None
        self.calibration = {}
        self.latest_depth = None
        self.path = None
        self.path_generation = 0
        self.path_index = self.segment_index = 0
        self.last_pair = self.last_depth_submit = self.last_detection_submit = -math.inf
        self.last_plan_submit = self.last_stats = -math.inf
        self.pairs = self.replan_requests = self.replan_completions = self.accepted_plans = 0
        self.last_plan_request = 0
        self.last_plan_committed = 0
        self.seen_after_lock = self.out_of_view_cycles = self.persistent_cycles = 0
        self.latest_observed_ids = set()
        self.direction_sequences = []
        self.last_requested_pwm = self.actual_pwm = [1500.]*4
        self.active_direction = 1
        self.reverse_travel = 0.
        self.reverse_completed = False
        self.gear_stop = NeutralGearStop(self.rc)
        self.rates = RateWindow()
        self.preflight = None
        self.metrics = dict(max_cross_track_m=0., max_heading_error_deg=0., final_position_error_m=None,
                            final_heading_error_deg=None, final_speed_mps=None)
        self.map_pub = self.create_publisher(OccupancyGrid, '/map', LATCHED)
        self.landmark_pub = self.create_publisher(String, '/selene/mock_slam/landmarks', LATCHED)
        self.path_pub = self.create_publisher(RosPath, '/selene/mock_slam/path', 1)
        self.activation_pub = self.create_publisher(Bool, '/selene/mock_slam/activate', LATCHED)
        self.image_pub = self.create_publisher(Image, '/selene/berth_approach/annotated', 1)
        self.text_pub = self.create_publisher(String, '/selene/berth_approach/presentation', 1)
        self.create_subscription(Odometry, '/localization/odometry', self.localisation, 20)
        self.create_subscription(Float64MultiArray, '/thruster_setpoints', self.actual_command, 10)
        self.filters = []
        for side in ('left', 'right'):
            prefix = '/selene/sensors/stereo_native/'+side
            self.create_subscription(CameraInfo, prefix+'/camera_info', lambda m, s=side:self.info(s, m), SENSOR)
            f = message_filters.Subscriber(self, Image, prefix+'/image_color', qos_profile=SENSOR)
            self.filters.append(f)
        self.sync = message_filters.TimeSynchronizer(self.filters, 20)
        self.sync.registerCallback(self.stereo)
        self.depth_worker = LatestWorker('observed_stereo_map', self.depth_job, self.worker_error)
        self.detect_worker = LatestWorker('observed_entrance_rgb', self.detection_job, self.worker_error)
        self.plan_worker = LatestWorker('continuous_local_plan', self.planning_job, self.worker_error)
        self.evidence.write('configuration', cfg=cfg, pc=self.pc, unknown_policy='Forward unknown carries explicit cost, never relabelled free; reverse requires observed swept hull',
            true_pose_subscription=cfg.get('true_pose_subscription','MockSlamPoseProvider only'), complete_site_map_loaded=False)

    def now(self):
        return self.get_clock().now().nanoseconds*1e-9

    def actual_command(self, msg):
        self.actual_pwm = list(msg.data)

    def info(self, side, msg):
        valid = native_camera_info(msg, side, .12)
        if valid is not None:
            self.calibration[side] = valid

    def localisation(self, msg):
        q, p = msg.pose.pose.orientation, msg.pose.pose.position
        yaw = math.atan2(2*(q.w*q.z+q.x*q.y), 1-2*(q.y*q.y+q.z*q.z))
        value = dict(stamp_s=stamp(msg), position=[p.x, p.y, p.z], quaternion=[q.x, q.y, q.z, q.w],
                     yaw=yaw, speed_mps=math.hypot(msg.twist.twist.linear.x, msg.twist.twist.linear.y),
                     forward_speed_mps=msg.twist.twist.linear.x)
        with self.lock:
            if self.pose is None or value['stamp_s'] > self.pose['stamp_s']:
                if (self.pose is not None and self.phase == 'LOCAL_APPROACH' and
                        value['forward_speed_mps'] < -.005):
                    self.reverse_travel += math.dist(value['position'][:2], self.pose['position'][:2])
                self.pose = value
                self.poses.append(value)

    def stereo(self, left, right):
        now, source = self.now(), stamp(left)
        if not self.active or source <= self.last_pair or source <= self.trigger['stamp_s']:
            return
        if stamp(right) != source or not 0 <= now-source < self.ac['sensor_max_age_s']:
            return  # Existing input validity, not a new stop/abort layer.
        if set(self.calibration) != {'left', 'right'}:
            return
        if not valid_stereo_calibration((left, right, self.calibration['left'], self.calibration['right'])):
            return
        self.last_pair = source
        self.pairs += 1
        self.rates.receive('fresh_pairs', source, now, time.monotonic())
        if source-self.last_depth_submit < self.cfg['mapping_period_s']:
            return
        with self.lock:
            if not self.poses:
                return
            pose = min(self.poses, key=lambda p:abs(p['stamp_s']-source))
            if abs(pose['stamp_s']-source) > self.mc['pose_alignment_tolerance_s']:
                return
        self.last_depth_submit = source
        self.depth_worker.submit(dict(left=left, right=right, source=source, pose=copy.deepcopy(pose),
                                      k=np.array(self.calibration['left'].k).reshape(3, 3), queued=time.monotonic()))

    @staticmethod
    def bgr(msg):
        if msg.encoding not in ('rgb8', 'bgr8'):
            raise ValueError('Unsupported native image encoding: '+msg.encoding)
        pixels = np.frombuffer(msg.data, np.uint8).reshape(msg.height, msg.step)[:, :msg.width*3].reshape(msg.height, msg.width, 3)
        return cv2.cvtColor(pixels, cv2.COLOR_RGB2BGR) if msg.encoding == 'rgb8' else pixels.copy()

    def depth_job(self, job):
        started = time.monotonic()
        left, right = self.bgr(job['left']), self.bgr(job['right'])
        k = job['k']
        t = time.monotonic()
        mm, validity, disparity = stereo_depth(left, right, k[0, 0], .12, self.depth_cfg)
        depth = mm.astype(np.float32)*.001
        depth[validity == 0] = np.nan
        depth_time = time.monotonic()-t
        t = time.monotonic()
        good, _ = filtered_points(depth, disparity, k, CAMERA, self.pc)
        supported = supported_obstacles(depth, disparity, k, CAMERA, self.pc, good)
        v, u = np.nonzero(supported['good'])
        z = depth[v, u]
        body = np.column_stack((CAMERA[0]+z, CAMERA[1]-(u-k[0, 2])*z/k[0, 0], CAMERA[2]-(v-k[1, 2])*z/k[1, 1]))
        pose = job['pose']
        rotation = Rotation.from_quat(pose['quaternion']).as_matrix()
        points = body@rotation.T+pose['position']
        camera = rotation@CAMERA+pose['position']
        filter_time = time.monotonic()-t
        # Keep original source age. Completed but expired data never reveals cells.
        age = self.now()-job['source']
        if not 0 <= age <= self.ac['perception_max_age_s']:
            self.evidence.write('discard_stale_depth', source_stamp_s=job['source'], source_age_s=age)
            return
        t = time.monotonic()
        with self.lock:
            self.local_map.integrate(camera[:2], points[:, :2], job['source'])
            snapshot = self.local_map.snapshot()
            data = freeze(dict(source=job['source'], pose=pose, left=left, k=k, camera=camera,
                               points=points[:, :2], depth=depth, good=supported['good'], snapshot=snapshot,
                               rgb_stamp=stamp(job['left']), depth_stamp=stamp(job['right']),
                               pose_capture_stamp=pose['stamp_s'], stereo_received_mono=job['queued'],
                               depth_completed_mono=time.monotonic()))
            self.latest_depth = data
        self.evidence.write('depth_timing', source_stamp_s=job['source'], source_age_s=self.now()-job['source'],
            queue_s=started-job['queued'], depth_s=depth_time, filter_s=filter_time,
            map_s=time.monotonic()-t, total_s=time.monotonic()-started, points=len(points), map_generation=snapshot['generation'])
        self.on_depth_snapshot(data)
        if job['source']-self.last_detection_submit >= self.cfg['detection_period_s']:
            self.last_detection_submit = job['source']
            self.schedule_association(data)

    def on_depth_snapshot(self, data):
        """Extension hook; baseline accumulated-map behavior is unchanged."""

    def schedule_association(self, data):
        self.detect_worker.submit(data)

    def detection_job(self, data):
        began = time.monotonic()
        prediction = self.model.predict(source=data['left'].copy(), imgsz=640, conf=self.pc['confidence_threshold'],
            iou=self.pc['nms_iou'], max_det=100, device='cpu', verbose=False, save=False)[0]
        detections = [dict(index=i, class_name=self.model.names[int(b.cls.item())], confidence=float(b.conf.item()),
                           xyxy=b.xyxy[0].cpu().tolist()) for i, b in enumerate(prediction.boxes)]
        yolo_time = time.monotonic()-began
        candidates, line = observed_entrances(data['points'], data['camera'][:2], self.cfg)
        matches = associate_observed(detections, candidates, data['pose'], data['k'], CAMERA)
        # A fresh current stereo observation must establish/update semantic geometry.
        if not 0 <= self.now()-data['source'] <= self.ac['perception_max_age_s']:
            self.evidence.write('discard_stale_association', source_stamp_s=data['source'])
            return
        with self.lock:
            observed = self.landmarks.update(matches, data['source'])
            self.latest_observed_ids = observed
            target = self.landmarks.target()
            if target:
                self.seen_after_lock += int(target['berth_id'] in observed)
                self.persistent_cycles += int(target['berth_id'] not in observed)
                projected = project_point(target['entrance_centre'], data['pose'], data['k'], CAMERA)
                outside = projected is None or not (0 <= projected[0] < 640 and 0 <= projected[1] < 480)
                self.out_of_view_cycles += int(outside)
            landmarks = copy.deepcopy(self.landmarks.items)
        self.evidence.write('association', source_stamp_s=data['source'], detections=detections,
            candidates=candidates, matches=matches, selected_id=target['berth_id'] if target else None,
            observed_ids=sorted(observed), yolo_s=yolo_time, total_s=time.monotonic()-began,
            geometry_method='Stereo-supported pair of protruding structures plus dominant quay line',
            locked_available=bool(target), locked_in_image=(not outside) if target else None)
        self.landmark_pub.publish(String(data=json.dumps(landmarks, default=json_value)))
        image = prediction.plot()
        for m in matches:
            p = tuple(np.round(m['projected_pixel']).astype(int))
            cv2.circle(image, p, 6, (0, 255, 255), 2)
        if target:
            cv2.putText(image, target['berth_id']+' (observed geometry)', (10, 30), cv2.FONT_HERSHEY_SIMPLEX, .6, (0, 255, 255), 2)
        msg = Image(height=480, width=640, encoding='bgr8', step=640*3, data=image.tobytes())
        msg.header.stamp = self.get_clock().now().to_msg()
        msg.header.frame_id = 'selene/StereoLeft'
        self.image_pub.publish(msg)
        cv2.imwrite(str(self.output/'latest_annotated.png'), image)
        if not (self.output/'initial_annotated.png').exists():
            cv2.imwrite(str(self.output/'initial_annotated.png'), image)
            np.save(self.output/'initial_metric_depth.npy', data['depth'])

    def planning_job(self, job):
        began = time.monotonic()
        plan = plan_local(job['start'], job['target']['predock_pose'], job['snapshot'], self.pc, self.mc, job['planner_cfg'])
        accepted = False
        with self.lock:
            self.replan_completions += 1
            # Never let an older worker result replace a newer route/target.
            if (plan is not None and job['request'] > self.last_plan_committed and
                    job['target']['berth_id'] == self.landmarks.locked_id and self.phase != 'HOLD'):
                self.path_generation += 1
                self.last_plan_committed = job['request']
                self.path = plan
                self.path_index = self.segment_index = 0
                self.accepted_plans += 1
                self.direction_sequences.append(plan['direction_sequence'])
                accepted = True
        self.evidence.write('replan', request=job['request'], pose_source=job['pose_stamp'],
            map_source=job['snapshot']['source_stamp'], map_generation=job['snapshot']['generation'],
            began_monotonic=began, duration_s=time.monotonic()-began, accepted=accepted,
            plan=plan, reason=None if plan else 'No bounded candidate through observed obstacles')
        if accepted:
            msg = RosPath()
            msg.header.stamp = self.get_clock().now().to_msg()
            msg.header.frame_id = 'map'
            for x, y, yaw in plan['path']:
                p = PoseStamped(header=msg.header)
                p.pose.position.x, p.pose.position.y = float(x), float(y)
                p.pose.orientation.z, p.pose.orientation.w = math.sin(yaw/2), math.cos(yaw/2)
                msg.poses.append(p)
            self.path_pub.publish(msg)

    def worker_error(self, job, error):
        self.evidence.write('worker_error', worker=threading.current_thread().name,
                            error=repr(error))
        self.get_logger().error(repr(error))

    def publish(self, pwm):
        # Keep finite-value and existing absolute limits, plus the original guard.
        if len(pwm) != 4 or not np.isfinite(pwm).all() or not all(1100 <= v <= 1900 for v in pwm):
            raise ValueError('Malformed, non-finite or unbounded actuator request')
        self.last_requested_pwm = list(pwm)
        super().publish(list(pwm))

    def tick(self):
        if not hasattr(self, 'phase'):
            return
        now = self.now()
        if now <= 0:
            self.publish([1500.]*4)
            return
        if self.start_stamp is None:
            self.start_stamp = now
        if self.halted:
            self.reason, self.done = 'MANUAL_STOP', True
        if now-self.start_stamp >= self.cfg['maximum_runtime_sim_s']:
            self.reason, self.done = 'EXPERIMENT_DURATION_COMPLETE', True
        if self.done:
            self.publish([1500.]*4)
            return
        if not self.active and self.position is not None:
            distance = math.dist(self.position, self.cfg['coarse_region_site_xy'])
            if distance <= self.cfg['gps_trigger_distance_m']:
                self.active = True
                self.trigger = dict(stamp_s=now, elapsed_s=now-self.start_stamp,
                                    gps_distance_m=distance, gps_position_site_xy=list(self.position))
                with self.lock:
                    self.local_map.activate(now)
                self.activation_pub.publish(Bool(data=True))
                self.rates.reset(now, time.monotonic())
                self.evidence.write('gps_to_mock_slam_trigger', **self.trigger)
                self.get_logger().info('GPS trigger: '+json.dumps(self.trigger))
        with self.lock:
            pose = copy.deepcopy(self.pose)
            target = self.landmarks.target()
            path = self.path
            data = self.latest_depth
            if (self.active and pose and target and data and
                    now-self.last_plan_submit >= self.cfg['replan_period_s'] and self.phase != 'HOLD'):
                self.last_plan_submit = now
                self.replan_requests += 1
                self.plan_worker.submit(dict(request=self.replan_requests,
                    start=np.array([*pose['position'][:2], pose['yaw']]), pose_stamp=pose['stamp_s'],
                    target=target, snapshot=self.local_map.snapshot(),
                    planner_cfg=dict(self.cfg, maximum_reverse_distance_m=0. if self.reverse_completed else
                                     max(0., self.cfg['maximum_reverse_distance_m']-self.reverse_travel))))
        if self.phase == 'GPS_APPROACH' and path is not None and target and pose:
            # Mapping and association ran in parallel while the original GPS law continued.
            self.phase = 'LOCAL_APPROACH'
            self.evidence.write('control_handoff', stamp_s=now, pose=pose, target=target,
                                gps_distance_m=math.dist(self.position, self.cfg['coarse_region_site_xy']))
        tracking = None
        if self.phase == 'GPS_APPROACH':
            Approach.tick(self)
        elif self.phase == 'LOCAL_APPROACH' and pose and path is not None:
            goal = target['predock_pose']
            distance = math.dist(pose['position'][:2], goal[:2])
            heading = abs(math.degrees(wrap(goal[2]-pose['yaw'])))
            self.metrics.update(final_position_error_m=distance, final_heading_error_deg=heading,
                                final_speed_mps=pose['speed_mps'])
            if distance <= .30 and heading <= 10. and pose['speed_mps'] < .05:
                self.phase = 'HOLD'
                self.hold_since = now
                self.publish([1500.]*4)
            else:
                with self.lock:
                    path = self.path
                    segment = path['segments'][self.segment_index]
                    values = signed_pursuit(path['path'], np.array([*pose['position'][:2], pose['yaw']]),
                        self.path_index, segment, self.ac['lookahead_m'], self.pc['path_step_m'], self.cfg['controller_curvature_per_m'])
                    self.path_index = values['index']
                    endpoint = path['path'][segment['end_index']]
                    if (self.segment_index+1 < len(path['segments']) and
                            math.dist(pose['position'][:2], endpoint[:2]) < .05):
                        self.segment_index += 1
                        segment = path['segments'][self.segment_index]
                    direction = segment['direction']
                if direction != self.active_direction:
                    if self.gear_stop.start is None:
                        self.gear_stop.begin(now, time.monotonic())
                    gate = self.gear_stop.update(now, time.monotonic(), pose['speed_mps'], self.actual_pwm)
                    self.publish([1500.]*4)
                    self.evidence.write('gear_neutral', stamp_s=now, next_direction=direction, **gate)
                    if gate['ready']:
                        if self.active_direction == -1 and direction == 1:
                            self.reverse_completed = True
                        self.active_direction = direction
                        self.gear_stop.start = None
                else:
                    speed = min(self.ac['cruise_speed_mps'], .25*distance)
                    if values['saturated']:
                        speed *= .5
                    if distance < .30 and heading <= 10.:
                        speed = 0.
                    if direction < 0:
                        pwm = reverse_pwm(-min(.10, speed), pose['forward_speed_mps'], values['commanded_curvature_per_m'],
                                          -self.yaw_rate, self.ac, self.rc, force_pwm)
                    else:
                        pwm = forward_pwm(speed, pose['forward_speed_mps'], values['commanded_curvature_per_m'], -self.yaw_rate, self.ac)
                    self.publish(pwm)
                tracking = values
                self.metrics['max_cross_track_m'] = max(self.metrics['max_cross_track_m'], values['cross_track_error_m'])
                self.metrics['max_heading_error_deg'] = max(self.metrics['max_heading_error_deg'], abs(values['heading_error_deg']))
        elif self.phase == 'HOLD':
            self.publish([1500.]*4)
            if now-self.hold_since >= self.cfg['goal_hold_s']:
                self.reason, self.done = 'PREDOCK_REACHED', True
        self.evidence.write('control', stamp_s=now, phase=self.phase, requested_pwm=self.last_requested_pwm,
                            pose=pose, path_generation=self.path_generation, tracking=tracking,
                            imu_yaw_ned_rad=self.yaw, imu_yaw_rate_enu=-self.yaw_rate)
        if now-self.last_stats >= 1.:
            self.last_stats = now
            self.save_progress(now)

    def save_progress(self, now):
        with self.lock:
            stats = self.local_map.statistics()
            snapshot = self.local_map.snapshot()
            target = self.landmarks.target()
            landmarks = copy.deepcopy(self.landmarks.items)
        self.evidence.write('map_growth', stamp_s=now, **stats)
        msg = OccupancyGrid()
        msg.header.frame_id, msg.header.stamp = 'map', self.get_clock().now().to_msg()
        msg.info.resolution = self.local_map.resolution
        msg.info.height, msg.info.width = self.local_map.shape
        msg.info.origin.position.x, msg.info.origin.position.y = map(float, self.local_map.origin)
        msg.info.origin.orientation.w = 1.
        msg.data = snapshot['grid'].ravel().tolist()
        if self.active:
            self.map_pub.publish(msg)
        rates = self.rates.snapshot(now, time.monotonic())
        if self.preflight is None and self.active and rates['simulation_duration_s'] >= 3:
            self.preflight = rates
        report = dict(label=self.cfg['label'], phase=self.phase, termination_reason=self.reason,
            gps_trigger=self.trigger, map=stats, persistent_landmarks=len(landmarks), selected_berth_id=self.landmarks.locked_id,
            selected_landmark=target, selected_available_without_new_detection_cycles=self.persistent_cycles,
            selected_out_of_view_cycles=self.out_of_view_cycles, selected_seen_cycles=self.seen_after_lock,
            replan_requests=self.replan_requests, replans_completed=self.replan_completions,
            accepted_plans=self.accepted_plans, direction_sequences=self.direction_sequences,
            measured_reverse_travel_m=self.reverse_travel,
            goal_hold_s=max(0., now-self.hold_since) if self.hold_since is not None else 0.,
            metrics=self.metrics, stereo_rates=rates, first_three_second_input=self.preflight,
            depth_jobs=self.depth_worker.completed, detection_jobs=self.detect_worker.completed,
            planner_jobs=self.plan_worker.completed,
            limitations=[self.cfg.get('localisation_description','Ideal simulated localisation, not SLAM accuracy.'),
                'Forward unknown-space coverage is a separate cost, not certified free space.',
                'Stereo free cells describe only observed rays in the existing height band.',
                'Berths are RGB-associated geometric hypotheses, not verified trained entrance labels.',
                'No additional runtime safety-stop layers were introduced.'])
        atomic_json(self.output/'controller_summary.json', report)
        atomic_json(self.output/'landmarks.json', landmarks)
        text = f'GPS -> incremental Mock SLAM\n{self.phase} | {len(landmarks)} observed berth hypotheses\n'
        text += f'Map observed {stats["observed_percent"]:.1f}% | replans {self.replan_completions}\n'
        text += f'Target: {self.landmarks.locked_id or "acquiring geometry"}\nIdeal pose; stereo-only map; no real SLAM claim'
        self.text_pub.publish(String(data=text))

    def close(self):
        self.done = True
        self.depth_worker.close()
        self.detect_worker.close()
        self.plan_worker.close()
        self.publish([1500.]*4)
        self.save_progress(self.now())
        with self.lock:
            snap = self.local_map.snapshot()
            np.savez_compressed(self.output/'observed_map.npz', grid=snap['grid'], last_seen=self.local_map.last_seen,
                                origin=self.local_map.origin, resolution=self.local_map.resolution,
                                activation_stamp=self.local_map.activation_stamp)


def main(node_class=ContinuousApproach, config_name='continuous_mock_mapping.json'):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    cfg = json.loads((ROOT/'config'/config_name).read_text())
    import torch
    from ultralytics import YOLO
    torch.set_num_threads(2)
    cv2.setNumThreads(1)
    model = YOLO(json.loads((ROOT/'config/berth_path_demo.json').read_text())['model'])
    if model.task != 'detect':
        raise ValueError('Expected RGB detection model')
    warm = np.zeros((480, 640, 3), np.uint8)
    began = time.monotonic()
    model.predict(warm, imgsz=640, device='cpu', verbose=False)
    depth_cfg = yaml.safe_load((ROOT/'config/vessel_stereo_depth.yaml').read_text())
    stereo_depth(warm, warm, 440.44221455, .12, depth_cfg)
    rclpy.init(signal_handler_options=SignalHandlerOptions.NO)
    evidence = Evidence(args.output)
    evidence.write('warmup_complete', monotonic_duration_s=time.monotonic()-began, discarded_all_results=True)
    provider = MockSlamPoseProvider(cfg, evidence)
    node = node_class(args.output, model, cfg, evidence)
    frames = SensorFrames()
    frames.set_parameters([Parameter('use_sim_time', value=True)])
    # SensorFrames defaults to selene/base_link; add one fixed base alias, not pose feedback.
    from tf2_ros import StaticTransformBroadcaster
    alias_pub = StaticTransformBroadcaster(provider)
    alias = TransformStamped()
    alias.header.frame_id, alias.child_frame_id, alias.transform.rotation.w = 'base_link', 'selene/base_link', 1.
    alias_pub.sendTransform(alias)
    executor = MultiThreadedExecutor(num_threads=3)
    for n in (node, provider, frames):
        executor.add_node(n)
    (args.output/'READY').write_text('Model/depth warm-up discarded; GPS controller ready; map entirely unknown.\n')
    signal.signal(signal.SIGINT, lambda *_: (_ for _ in ()).throw(KeyboardInterrupt()))
    signal.signal(signal.SIGTERM, lambda *_: (_ for _ in ()).throw(KeyboardInterrupt()))
    start = time.monotonic()
    try:
        while rclpy.ok() and not node.done:
            executor.spin_once(timeout_sec=.05)
            if time.monotonic()-start > cfg['maximum_runtime_wall_s']:
                node.reason, node.done = 'WALL_EXPERIMENT_DURATION_COMPLETE', True
    except KeyboardInterrupt:
        node.reason = 'MANUAL_INTERRUPTION'
    except Exception as exc:
        node.reason = 'PROCESS_FAILURE: '+repr(exc)
        evidence.write('process_failure', error=repr(exc))
        raise
    finally:
        node.close()
        for _ in range(8):
            node.publish([1500.]*4)
            executor.spin_once(timeout_sec=.05)
        atomic_json(args.output/'provider_summary.json', provider.summary())
        executor.shutdown()
        for n in (node, provider, frames):
            n.destroy_node()
        rclpy.try_shutdown()
        evidence.file.close()


if __name__ == '__main__':
    main()
