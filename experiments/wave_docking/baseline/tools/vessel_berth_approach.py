#!/usr/bin/env python3
"""Local visual approach and a separately launched read-only evaluator.

Controller inputs: synchronized stereo/CameraInfo, IMU yaw rate, actuator/guard
feedback and clock. No truth, GPS, AMCL, odometry, global TF or setup pose input.
"""
import argparse
from collections import deque
from concurrent.futures import ThreadPoolExecutor
import csv
import hashlib
import json
import math
import os
from pathlib import Path
import signal
import textwrap
import time

import cv2
import numpy as np
import rclpy
from rclpy.clock import Clock, ClockType
from rclpy.node import Node
from rclpy.parameter import Parameter
from rclpy.qos import qos_profile_sensor_data, QoSProfile, ReliabilityPolicy, HistoryPolicy, DurabilityPolicy
from rclpy.signals import SignalHandlerOptions
from rclpy.time import Time
from sensor_msgs.msg import CameraInfo, Image, Imu, JointState
from rosgraph_msgs.msg import Clock as ClockMessage
from std_msgs.msg import Float64MultiArray, String
from std_srvs.srv import Trigger
import yaml

from berth_path_demo import (ROOT, annotate_rgb, estimate_target, filtered_points,
                             plan_path, select_detection)
from gps_imu_quay_approach import Approach, force_pwm
from vessel_dataset import atomic_json, stereo_depth
from vessel_temporal_depth import TemporalTargetDepth, compensate_point
from vessel_stereo_rate_audit import RateWindow, valid_stereo_calibration, native_camera_info, preflight_passes


def stamp(msg):
    return msg.header.stamp.sec+msg.header.stamp.nanosec*1e-9


def stereo_pair_issue(messages, now, cutoff, previous, processed, maximum_age):
    """Image timestamps alone govern freshness; calibration is cached separately."""
    times = [stamp(m) for m in messages[:2]]
    if now <= 0:
        return 'clock_not_ready'
    if times[0] != times[1]:
        return 'stereo_stamp_difference'
    if any(t <= cutoff for t in times[:2]):
        return 'captured_before_warmup_completed'
    if any(t <= old for t, old in zip(times[:2], processed)):
        return 'pair_already_processed'
    if any(t <= old for t, old in zip(times[:2], previous)):
        return 'image_stamp_not_advancing'
    if any(not 0 <= now-t < maximum_age for t in times):
        return 'image_not_fresh'
    return None


class Freshness:
    """Keep ROS header stamps and monotonic receipt times in separate fields."""
    SENSOR_NAMES = ('left_image', 'right_image', 'left_info', 'right_info', 'imu')

    def __init__(self, cfg):
        self.cfg = cfg
        self.epoch = 0
        self.clear()

    def clear(self):
        self.messages = {}
        self.validated_calibrations = set()
        self.clock_stamp = self.clock_received_mono = self.clock_advanced_mono = None
        self.clock_ready = False
        self.epoch += 1

    def clock(self, ros_stamp, mono):
        reset = self.clock_stamp is not None and ros_stamp < self.clock_stamp
        if reset:
            self.clear()
        if ros_stamp > 0 and self.clock_stamp is not None and ros_stamp > self.clock_stamp:
            self.clock_ready = True
            self.clock_advanced_mono = mono
        self.clock_stamp, self.clock_received_mono = ros_stamp, mono
        return reset

    def receive(self, name, ros_stamp, mono):
        self.messages[name] = (ros_stamp, mono)

    def cache_calibration(self, name, ros_stamp, mono):
        assert name in ('left_info', 'right_info')
        self.receive(name, ros_stamp, mono)
        self.validated_calibrations.add(name)

    def snapshot(self, ros_now, mono_now, require_depth=False):
        result = dict(ros_now_s=ros_now, monotonic_now_s=mono_now, epoch=self.epoch,
                      clock_stamp_s=self.clock_stamp, clock_ready=self.clock_ready,
                      clock_ros_age_s=ros_now-self.clock_stamp if self.clock_stamp is not None else None,
                      clock_receive_age_s=mono_now-self.clock_received_mono if self.clock_received_mono is not None else None,
                      clock_advance_age_s=mono_now-self.clock_advanced_mono if self.clock_advanced_mono is not None else None,
                      messages={}, failed_gates=[])
        ready = self.clock_ready and ros_now > 0
        result['clock_ready'] = ready
        result['clock_status'] = 'advancing' if ready else 'waiting_for_positive_advancing_clock'
        if ready:
            for key in ('clock_receive_age_s', 'clock_advance_age_s'):
                if result[key] is None or result[key] > self.cfg['wall_sensor_timeout_s']:
                    result['failed_gates'].append('clock.'+key)
                    result['clock_status'] = 'stalled_or_unreceived'
        for name in (*self.SENSOR_NAMES, 'depth'):
            value = self.messages.get(name)
            # Do not evaluate stamp ages until ROS time is positive and advancing.
            entry = dict(stamp_s=value[0] if value else None,
                         received_monotonic_s=value[1] if value else None,
                         ros_stamp_age_s=ros_now-value[0] if value and ready else None,
                         monotonic_receive_age_s=mono_now-value[1] if value else None)
            result['messages'][name] = entry
            if name in self.validated_calibrations and value is not None:
                entry['validated_cached_calibration'] = True
                continue  # Original stamp is logged, but calibration does not expire with image age.
            if not ready or (name == 'depth' and not require_depth and value is None):
                continue
            if value is None:
                result['failed_gates'].append(name+'.missing')
                continue
            limit = self.cfg['perception_max_age_s'] if name == 'depth' else self.cfg['sensor_max_age_s']
            if value[0] <= 0 or entry['ros_stamp_age_s'] < 0:
                result['failed_gates'].append(name+'.invalid_or_future_ros_stamp')
            elif entry['ros_stamp_age_s'] > limit:
                result['failed_gates'].append(name+'.ros_stamp_age')
            if entry['monotonic_receive_age_s'] > self.cfg['wall_sensor_timeout_s']:
                result['failed_gates'].append(name+'.monotonic_receive_age')
        return result


def overlap(a, b):
    x1, y1 = max(a[0], b[0]), max(a[1], b[1])
    x2, y2 = min(a[2], b[2]), min(a[3], b[3])
    area = max(0, x2-x1)*max(0, y2-y1)
    return area/max(1e-9, (a[2]-a[0])*(a[3]-a[1])+(b[2]-b[0])*(b[3]-b[1])-area)


def match_target(detections, previous, expected_bearing, intrinsic, cfg):
    matches = []
    for i, d in enumerate(detections):
        bearing = math.atan2(intrinsic[0, 2]-(d['xyxy'][0]+d['xyxy'][2])/2, intrinsic[0, 0])
        iou = overlap(d['xyxy'], previous['xyxy'])
        if (d['class_id'] == previous['class_id'] and iou >= cfg['minimum_iou'] and
                abs(bearing-expected_bearing) <= math.radians(cfg['maximum_bearing_change_deg'])):
            matches.append((iou, i))
    matches.sort(reverse=True)
    # Ambiguity cannot silently switch the locked target.
    if not matches or (len(matches) > 1 and matches[0][0]-matches[1][0] < 0.05):
        return None
    return matches[0][1]


def forward_pwm(speed_command, speed_estimate, curvature, yaw_rate_enu, cfg):
    """Original force curve/mixer with positive surge and bounded steering only."""
    speed_command = max(0.0, min(cfg['maximum_forward_speed_mps'], speed_command))
    if speed_command == 0:
        return [1500.0]*4
    surge = max(0.0, min(cfg['maximum_force_per_thruster_n'], 10*(speed_command-speed_estimate)))
    differential = 0.0
    if speed_estimate >= 0.03 and surge > 0:
        desired_rate = min(speed_command, speed_estimate)*curvature
        # Convert ENU yaw to the original clockwise NED differential mixer.
        torque_ned = -30*(desired_rate-yaw_rate_enu)-105*desired_rate*abs(desired_rate)
        differential = max(-0.6*surge, min(0.6*surge, torque_ned/1.16))
    maximum = cfg['maximum_force_per_thruster_n']
    return [force_pwm(min(maximum, surge+differential))]*2+[force_pwm(min(maximum, surge-differential))]*2


class VisualApproach(Approach):
    def __init__(self, output, model, presentation_gui=False):
        from cv_bridge import CvBridge
        from message_filters import Subscriber, TimeSynchronizer
        # Do not invoke the GPS controller constructor or its subscriptions.
        Node.__init__(self, 'vessel_berth_approach', parameter_overrides=[Parameter('use_sim_time', value=True)])
        self.output, self.model = output, model
        self.cfg = json.loads((ROOT/'config/autonomous_berth_approach.json').read_text())
        self.plan_cfg = json.loads((ROOT/'config/berth_path_demo.json').read_text())
        self.depth_cfg = yaml.safe_load((ROOT/'config/vessel_stereo_depth.yaml').read_text())
        self.freshness = Freshness(self.cfg)
        self.freshness_file = open(output/'freshness.jsonl', 'x', buffering=1)
        self.last_freshness_log = 0.0
        self.last_failed_freshness = None
        self.future_epoch = None
        self.pending_depth = None
        self.camera_receipts = {}
        self.perception_file = open(output/'perception_timing.jsonl', 'x', buffering=1)
        self.prearm_start_mono = self.warmup_started_mono = None
        self.warmup_duration_s = None
        self.warmup_complete = False
        self.future_warmup = False
        self.last_perception_timing = None
        self.maximum_fresh_streak = 0
        self.last_input_stamp = 0.0
        self.latest_receipt = None
        self.warmup_completed_ros = self.warmup_completed_mono = None
        self.last_pair_stamps = self.processed_pair_stamps = (0.0, 0.0)
        self.first_postwarmup_pair = None
        self.camera_traffic = {}
        self.pair_rejections = {}
        self.startup_file = open(output/'startup_events.jsonl', 'x', buffering=1)
        self.last_startup_log = 0.0
        self.armed_ros = self.armed_mono = self.approach_ros = None
        self.first_non_neutral = None
        self.rates = RateWindow()
        self.rate_file = open(output/'stereo_rates.jsonl', 'x', buffering=1)
        self.preflight_result = None
        self.calibration_cache = None
        self.native_info = {}
        self.native_info_received = {}
        self.calibration_audit = {}
        self.image_encodings = {}
        self.topic_audit = {}
        stereo = json.loads((ROOT/'config/vessel_runtime.json').read_text())['stereo']
        self.stereo_baseline = stereo['baseline_m']
        self.camera = [stereo['x_m'], -stereo['y_center_m']+stereo['baseline_m']/2, -stereo['z_m']]
        self.temporal_cfg = json.loads((ROOT/'config/vessel_temporal_depth.json').read_text())
        tc = self.temporal_cfg
        if not (0 < tc['movement_max_age_s'] <= self.cfg['perception_max_age_s'] and
                0 < tc['window_s'] <= tc['movement_max_age_s'] and tc['minimum_observations'] >= 3 and
                0 < tc['bbox_ema_alpha'] <= 1 and 0 < tc['depth_wait_timeout_s'] <= 3 and
                tc['recovery_results'] >= 2 and 0 < tc['perception_period_s'] < tc['window_s']/2):
            raise ValueError('Temporal configuration would violate freshness/support/recovery bounds')
        self.temporal = TemporalTargetDepth(tc, self.plan_cfg, self.camera)
        self.temporal_file = open(output/'temporal_depth.jsonl', 'x', buffering=1)
        self.wait_file = open(output/'depth_wait_events.jsonl', 'x', buffering=1)
        self.speed_history = deque(maxlen=100)
        self.motion_reference = None
        self.last_rgb_match = self.last_rgb_yaw = self.last_rgb_bearing = 0.0
        self.current_depth_supported = False
        self.target_depth_stamp = 0.0
        self.temporal_record = {}
        self.wait_started = self.wait_started_mono = None
        self.wait_count = self.wait_total_s = self.recovery_consecutive = 0
        self.bridge = CvBridge()
        self.tp = self.create_publisher(Float64MultiArray, '/selene/manual/thruster_setpoints', 10)
        self.sp = self.create_publisher(JointState, '/selene/manual/servo_setpoints', 10)
        self.status_pub = self.create_publisher(String, '/selene/berth_approach/status', 10)
        self.presentation_image_pub = self.presentation_text_pub = None
        self.presented_image = None
        if presentation_gui:
            self.presentation_image_pub = self.create_publisher(Image, '/selene/berth_approach/annotated', 1)
            self.presentation_text_pub = self.create_publisher(String, '/selene/berth_approach/presentation', 1)
        self.create_service(Trigger, '/selene/approach/stop', self.stop)
        self.create_subscription(Imu, '/sensors/imu', self.imu_received, qos_profile_sensor_data)
        self.create_subscription(Float64MultiArray, '/thruster_setpoints', self.actual_received, 10)
        self.create_subscription(String, '/selene/control/status', self.guard_received, 10)
        self.create_subscription(ClockMessage, '/clock', self.clock_received, qos_profile_sensor_data)
        prefix = '/selene/sensors/stereo_native'
        self.camera_qos = QoSProfile(reliability=ReliabilityPolicy.RELIABLE,
            history=HistoryPolicy.KEEP_LAST, depth=20, durability=DurabilityPolicy.VOLATILE)
        self.info_subs = [self.create_subscription(CameraInfo, f'{prefix}/{side}/camera_info',
                         lambda msg, s=side: self.info_received(msg, s), self.camera_qos)
                         for side in ('left', 'right')]
        self.subs = [Subscriber(self, Image, f'{prefix}/{side}/image_color', qos_profile=self.camera_qos)
                     for side in ('left', 'right')]
        for name, subscriber in zip(('left_image', 'right_image'), self.subs):
            subscriber.registerCallback(self.camera_received, name)
        self.sync = TimeSynchronizer(self.subs, 20)
        self.sync.registerCallback(self.pair)
        self.pool = ThreadPoolExecutor(max_workers=1)
        self.future = None
        self.latest = None
        self.imu_stamp = self.imu_wall = self.pair_wall = self.actual_wall = 0.0
        self.yaw_integral = self.yaw_rate = 0.0
        self.imu_history = deque(maxlen=2000)
        self.actual_pwm = [1500.0]*4
        self.stage, self.reason = 'WAIT_TARGET', 'Neutral pre-arm checks'
        self.halted = self.done = self.armed = self.locked = False
        self.consecutive = self.replans_moving = 0
        self.previous = self.last_target = self.chosen = None
        self.last_image = None
        self.speed = self.curvature = 0.0
        self.last_match = self.last_perception = self.last_submit = self.last_status = 0.0
        self.last_match_yaw = 0.0
        self.last_path = []
        self.path_stamp = 0.0
        self.minimum_clearance = math.inf
        self.current_clearance = None
        self.start = self.stop_sim = self.stop_wall = None
        self.wall_start = self.last_clock_wall = time.monotonic()
        self.last_clock = 0.0
        self.create_timer(0.05, self.tick, clock=Clock(clock_type=ClockType.STEADY_TIME))

    def pair(self, left, right):
        now = self.get_clock().now().nanoseconds*1e-9
        t = stamp(left)
        self.count_rate('image_pairs', t)
        if self.calibration_cache is None:
            self.pair_rejections['calibration_pending'] = self.pair_rejections.get('calibration_pending', 0)+1
            return
        messages = (left, right, *self.calibration_cache)
        if any(image.encoding not in ('rgb8', 'bgr8') for image in (left, right)):
            self.finish('ABORT', f'Unsupported native image encoding: {left.encoding}, {right.encoding}')
            return
        self.image_encodings = dict(left=left.encoding, right=right.encoding, worker_conversion='cv_bridge.imgmsg_to_cv2(..., bgr8)')
        if not valid_stereo_calibration(messages):
            self.pair_rejections['invalid_calibration'] = self.pair_rejections.get('invalid_calibration', 0)+1
            return
        self.count_rate('calibration_validated_pairs', t)
        issue = stereo_pair_issue(messages, now, self.warmup_completed_ros or 0.0,
                                  self.last_pair_stamps, self.processed_pair_stamps,
                                  self.cfg['sensor_max_age_s'])
        if issue:
            self.pair_rejections[issue] = self.pair_rejections.get(issue, 0)+1
            return
        self.count_rate('fresh_validated_pairs', t)
        self.last_pair_stamps = (t, stamp(messages[1]))
        # One replaceable pending pair; never enqueue work behind the running job.
        self.latest = messages
        self.pair_wall = time.monotonic()
        self.latest_receipt = (self.camera_receipts[('left_image', t)], self.pair_wall)
        for name, message in zip(('left_image', 'right_image'), messages[:2]):
            self.freshness.receive(name, stamp(message), self.camera_receipts[(name, stamp(message))])
        if self.warmup_complete and self.first_postwarmup_pair is None:
            self.first_postwarmup_pair = dict(ros_now_s=now, stamps_s=[stamp(m) for m in messages[:2]],
                                              ages_s=[now-stamp(m) for m in messages[:2]],
                                              calibration_stamps_s=[stamp(m) for m in self.calibration_cache],
                                              frames=[m.header.frame_id for m in messages[:2]])
            self.startup_record('first_fresh_postwarmup_pair')

    def info_received(self, msg, side):
        self.camera_received(msg, side+'_info')  # Count on this sole control subscription.
        if side in self.native_info and stamp(msg) <= stamp(self.native_info[side]):
            return
        info = native_camera_info(msg, side, self.stereo_baseline)
        if info is None:
            self.pair_rejections['invalid_native_calibration'] = self.pair_rejections.get('invalid_native_calibration', 0)+1
            return
        self.native_info[side] = info
        self.native_info_received[side] = time.monotonic()
        self.calibration_audit[side] = dict(source_stamp_s=stamp(msg), frame=msg.header.frame_id,
            dimensions=[msg.width, msg.height], k=list(msg.k), d=list(msg.d), r=list(msg.r),
            native_p=list(msg.p), cached_p=list(info.p))
        if len(self.native_info) == 2:
            infos = tuple(self.native_info[s] for s in ('left', 'right'))
            if valid_stereo_calibration((*infos, *infos)):
                self.calibration_cache = infos
                for s, ci in zip(('left', 'right'), infos):
                    self.freshness.cache_calibration(s+'_info', stamp(ci), self.native_info_received[s])

    def camera_received(self, msg, name):
        mono, source = time.monotonic(), stamp(msg)
        self.count_rate(name, source)
        self.camera_receipts[(name, source)] = mono
        traffic = self.camera_traffic.setdefault(name, dict(count=0, advancing=0, nonadvancing=0,
            first_stamp_s=source, last_stamp_s=None, first_receive_mono_s=mono, last_receive_mono_s=mono))
        traffic['count'] += 1
        traffic['advancing' if traffic['last_stamp_s'] is None or source > traffic['last_stamp_s'] else 'nonadvancing'] += 1
        traffic.update(last_stamp_s=source, last_receive_mono_s=mono)
        if len(self.camera_receipts) > 200:
            self.camera_receipts.pop(next(iter(self.camera_receipts)))

    def count_rate(self, name, source):
        self.rates.receive(name, source, self.get_clock().now().nanoseconds*1e-9, time.monotonic())

    def record_rates(self, event='progress'):
        now, mono = self.get_clock().now().nanoseconds*1e-9, time.monotonic()
        result = self.rates.snapshot(now, mono)
        result.update(event=event, state=self.stage, clock_advancing=self.freshness.clock_ready,
                      seconds_since_clock_advance=mono-self.freshness.clock_advanced_mono if self.freshness.clock_advanced_mono else None,
                      preflight=self.preflight_result, calibration_valid=self.calibration_cache is not None,
                      camera_info_mode='independent validated native calibration cache; source age is diagnostic only',
                      controller_sync=dict(type='TimeSynchronizer', queue_size=20, slop_s=0.0, includes_camera_info=False),
                      direct_native=True, duplicate_image_subscriptions=False, image_encodings=self.image_encodings,
                      calibration_stamps_s=[stamp(m) for m in self.calibration_cache] if self.calibration_cache else None,
                      benchmark_camera=dict(width=640, height=480, configured_hz=20),
                      worker_pending_pairs=int(self.latest is not None), worker_running=self.future is not None)
        self.rate_file.write(json.dumps(result, allow_nan=False)+'\n')
        return result

    def audit_camera_topics(self):
        from rclpy.qos import qos_check_compatible
        names = [f'/selene/sensors/stereo_native/{side}/{suffix}'
                 for side in ('left', 'right') for suffix in ('image_color', 'camera_info')]
        audit = {}
        for name in names:
            pubs = self.get_publishers_info_by_topic(name)
            subs = self.get_subscriptions_info_by_topic(name)
            rows = []
            for pub in pubs:
                for sub in subs:
                    compatibility, reason = qos_check_compatible(pub.qos_profile, sub.qos_profile)
                    def profile(qos):
                        return dict(reliability=qos.reliability.name, durability=qos.durability.name,
                                    history=qos.history.name, depth=qos.depth)
                    rows.append(dict(publisher=pub.node_name, subscriber=sub.node_name, message_type=pub.topic_type,
                                     publisher_qos=profile(pub.qos_profile), subscriber_qos=profile(sub.qos_profile),
                                     compatibility=compatibility.name, reason=reason))
            audit[name] = rows
        self.topic_audit = audit
        atomic_json(self.output/'stereo_topics.json', audit)
        atomic_json(self.output/'native_calibration.json', dict(cameras=self.calibration_audit,
            baseline_m=self.stereo_baseline, encodings=self.image_encodings,
            rig='tools/build_vessel_site.py: equal CAMERA_RPY; left/right y=-/+baseline/2',
            rectification='parallel ideal pinholes; validated D=0, R=I, matching K and P[:3,:3]=K',
            projection_correction='same as stereo_adapter.calibrated_info: right P[3]=-fx*baseline; source header preserved'))

    def check_sensor_preflight(self):
        if not self.warmup_complete or self.preflight_result is not None or self.stage == 'ABORT':
            return
        snapshot = self.rates.snapshot(self.get_clock().now().nanoseconds*1e-9, time.monotonic())
        if snapshot['simulation_duration_s'] < 3.0:
            return
        self.publish([1500.0]*4)
        self.consecutive = self.maximum_fresh_streak = 0
        passed = preflight_passes(snapshot, self.calibration_cache is not None, self.cfg['sensor_max_age_s'])
        self.preflight_result = dict(passed=passed, **snapshot)
        atomic_json(self.output/'stereo_preflight.json', self.preflight_result)
        self.audit_camera_topics()
        self.record_rates('preflight_pass' if passed else 'preflight_fail')
        if not passed:
            rate = snapshot['streams'].get('fresh_validated_pairs', {}).get('advancing_rate_per_sim_s', 0)
            self.finish('ABORT', f'stereo_rate_preflight_failed: {rate:.3f} fresh pairs/simulated second < 5 Hz or invalid calibration')
        else:
            self.reason = 'Stereo rate preflight passed; awaiting three qualifying perception results'
        self.get_logger().info('Stereo preflight '+json.dumps(self.preflight_result))

    def startup_snapshot(self):
        now, mono = self.get_clock().now().nanoseconds*1e-9, time.monotonic()
        duration = mono-(self.warmup_completed_mono if self.warmup_completed_mono is not None else self.wall_start)
        traffic = {}
        for name in Freshness.SENSOR_NAMES[:4]:
            item = dict(self.camera_traffic.get(name, {}))
            item['observed_receive_rate_hz'] = item.get('count', 0)/max(1e-9, duration)
            item['last_source_age_s'] = now-item['last_stamp_s'] if item.get('last_stamp_s') is not None and now > 0 else None
            traffic[name] = item
        return dict(ros_now_s=now, monotonic_now_s=mono, state=self.stage, reason=self.reason,
                    warmup_complete=self.warmup_complete, warmup_completed_ros_s=self.warmup_completed_ros,
                    warmup_completed_elapsed_s=self.warmup_completed_ros-self.start if self.warmup_completed_ros is not None and self.start is not None else None,
                    warmup_duration_s=self.warmup_duration_s, observation_duration_s=duration,
                    camera_info_mode='independent_native_calibration_cache', camera_traffic=traffic,
                    first_postwarmup_pair=self.first_postwarmup_pair,
                    last_accepted_pair_stamps_s=self.last_pair_stamps,
                    processed_pair_stamps_s=self.processed_pair_stamps, pair_rejections=self.pair_rejections,
                    maximum_fresh_streak=self.maximum_fresh_streak,
                    armed_ros_s=self.armed_ros, approach_ros_s=self.approach_ros,
                    first_non_neutral_guarded_pwm=self.first_non_neutral)

    def startup_record(self, event):
        record = dict(event=event, **self.startup_snapshot())
        self.startup_file.write(json.dumps(record, allow_nan=False)+'\n')
        if event != 'progress':
            self.startup_file.flush()
            os.fsync(self.startup_file.fileno())
            self.get_logger().info('Startup '+json.dumps(record))

    def reset_after_warmup(self):
        """No capture at/before this ROS-time boundary can enter pre-arm."""
        self.publish([1500.0]*4)
        self.warmup_completed_ros = self.get_clock().now().nanoseconds*1e-9
        self.warmup_completed_mono = self.prearm_start_mono = time.monotonic()
        self.latest = self.latest_receipt = self.pending_depth = None
        if self.future is not None:
            self.future.cancel()
        self.future = None
        self.future_epoch = None
        self.camera_receipts.clear()
        for queue in self.sync.queues:
            queue.clear()
        self.rates.reset(self.warmup_completed_ros, self.warmup_completed_mono)
        self.preflight_result = None
        # Calibration is independent of captures and may have been published once.
        for name in ('left_image', 'right_image', 'depth'):
            self.freshness.messages.pop(name, None)
        self.temporal.clear()
        self.speed_history.clear()
        self.motion_reference = None
        self.previous = self.last_target = self.chosen = None
        self.last_image = self.presented_image = None
        self.last_path = []
        self.last_rgb_match = self.last_rgb_yaw = self.last_rgb_bearing = 0.0
        self.last_match = self.last_match_yaw = self.last_perception = self.last_submit = self.path_stamp = 0.0
        self.target_depth_stamp = self.speed = self.curvature = 0.0
        self.current_depth_supported = False
        self.temporal_record = {}
        self.consecutive = self.maximum_fresh_streak = 0
        self.locked = self.armed = False
        self.last_input_stamp = self.warmup_completed_ros
        self.last_pair_stamps = self.processed_pair_stamps = (self.warmup_completed_ros,)*2
        self.first_postwarmup_pair = None
        self.camera_traffic.clear()
        self.pair_rejections.clear()
        self.reason = 'Warm-up discarded and caches cleared; waiting for new advancing stereo captures'
        self.startup_record('warmup_complete_caches_cleared')

    def clock_received(self, msg):
        value = msg.clock.sec+msg.clock.nanosec*1e-9
        if self.freshness.clock(value, time.monotonic()):
            self.reset_timestamp_state(value)

    def reset_timestamp_state(self, ros_now):
        """Discard old-epoch measurements/results; preserve a latched ABORT."""
        self.publish([1500.0]*4)
        self.rates.reset(ros_now, time.monotonic())
        self.preflight_result = None
        self.calibration_cache = None
        self.native_info.clear()
        self.native_info_received.clear()
        self.calibration_audit.clear()
        self.warmup_completed_ros = self.warmup_completed_mono = None
        self.last_pair_stamps = self.processed_pair_stamps = (0.0, 0.0)
        self.first_postwarmup_pair = None
        self.camera_traffic.clear()
        self.pair_rejections.clear()
        self.armed_ros = self.armed_mono = self.approach_ros = None
        self.first_non_neutral = None
        if self.wait_started is not None:
            self.close_depth_wait('clock_reset')
        self.temporal.clear()
        self.speed_history.clear()
        self.motion_reference = None
        self.last_rgb_match = self.last_rgb_yaw = self.last_rgb_bearing = 0.0
        self.current_depth_supported = False
        self.target_depth_stamp = 0.0
        self.temporal_record = {}
        self.latest = None
        self.latest_receipt = None
        self.last_input_stamp = 0.0
        self.prearm_start_mono = self.warmup_started_mono = None
        self.warmup_complete = False
        self.warmup_duration_s = None
        self.maximum_fresh_streak = 0
        self.pending_depth = None
        self.camera_receipts.clear()
        for queue in self.sync.queues:
            queue.clear()
        self.imu_history.clear()
        self.imu_stamp = self.imu_wall = self.pair_wall = 0.0
        self.yaw_integral = self.yaw_rate = 0.0
        self.previous = self.last_target = self.chosen = None
        self.last_match = self.last_perception = self.last_submit = self.path_stamp = 0.0
        self.last_match_yaw = self.speed = self.curvature = 0.0
        self.last_path = []
        self.consecutive = 0
        self.armed = self.locked = False
        self.start = None
        self.last_clock = ros_now
        if self.stage != 'ABORT':
            self.stage, self.reason, self.halted = 'WAIT_TARGET', 'Clock reset; neutral pre-arm checks restarted', False
            self.stop_sim = self.stop_wall = None
        else:
            self.stop_sim, self.stop_wall = ros_now, time.monotonic()
        self.get_logger().warning(f'Clock reset: ROS now={ros_now:.9f}; epoch={self.freshness.epoch}; neutral')

    def check_freshness(self, require_depth=False, force_log=False):
        result = self.freshness.snapshot(self.get_clock().now().nanoseconds*1e-9,
                                         time.monotonic(), require_depth)
        result['use_sim_time'] = self.get_parameter('use_sim_time').value
        if self.pending_depth and 'depth' not in self.freshness.messages:
            source_stamp, source_received_mono = self.pending_depth
            result['depth_pending'] = dict(source_header_stamp_s=source_stamp,
                                          source_received_monotonic_s=source_received_mono,
                                          ros_stamp_age_s=result['ros_now_s']-source_stamp if result['clock_ready'] else None,
                                          monotonic_source_receive_age_s=result['monotonic_now_s']-source_received_mono)
            if result['clock_ready'] and result['depth_pending']['ros_stamp_age_s'] > self.cfg['perception_max_age_s']:
                result['failed_gates'].append('depth_pending.ros_stamp_age')
        # Startup sensor messages only establish readiness. Their limits are
        # unchanged and still block processing/arming. Clock faults remain fatal;
        # after arming every original freshness failure remains fatal as well.
        result['readiness_gates'] = []
        if not self.armed:
            result['readiness_gates'] = [g for g in result['failed_gates']
                                         if g.startswith(tuple(n+'.' for n in (*Freshness.SENSOR_NAMES, 'depth', 'depth_pending')))]
            result['failed_gates'] = [g for g in result['failed_gates']
                                      if g not in result['readiness_gates']]
        if force_log or result['monotonic_now_s']-self.last_freshness_log >= 1.0:
            self.last_freshness_log = result['monotonic_now_s']
            encoded = json.dumps(result, allow_nan=False)
            self.freshness_file.write(encoded+'\n')
            self.get_logger().info('Freshness '+encoded)
            if force_log:
                self.freshness_file.flush()
                os.fsync(self.freshness_file.fileno())
        return result

    def abort_freshness(self, result):
        self.last_failed_freshness = result
        self.check_freshness(require_depth='depth' in self.freshness.messages, force_log=True)
        self.finish('ABORT', 'Freshness failed: '+', '.join(result['failed_gates']))

    def imu_received(self, msg):
        t = stamp(msg)
        if not math.isfinite(msg.angular_velocity.z) or t <= self.imu_stamp:
            return
        rate = -msg.angular_velocity.z  # FRD clockwise -> FLU counterclockwise
        if self.imu_stamp and t-self.imu_stamp < 0.2:
            self.yaw_integral += 0.5*(rate+self.yaw_rate)*(t-self.imu_stamp)
        self.yaw_rate, self.imu_stamp, self.imu_wall = rate, t, time.monotonic()
        self.freshness.receive('imu', t, self.imu_wall)
        self.imu_history.append((t, self.yaw_integral))

    def actual_received(self, msg):
        self.actual_pwm, self.actual_wall = list(msg.data), time.monotonic()
        if self.armed and self.stage != 'ABORT':
            maximum = force_pwm(self.cfg['maximum_force_per_thruster_n'])
            if len(msg.data) != 4 or any(not math.isfinite(v) or not 1500 <= v <= maximum+1e-6 for v in msg.data):
                self.finish('ABORT', 'guarded_pwm_out_of_limits')
            elif (self.stage == 'APPROACH' and self.first_non_neutral is None and
                  self.armed_mono is not None and self.actual_wall-self.armed_mono <= 1.0 and
                  any(v != 1500 for v in msg.data)):
                self.first_non_neutral = dict(ros_time_s=self.get_clock().now().nanoseconds*1e-9,
                                              delay_from_armed_s=self.actual_wall-self.armed_mono,
                                              pwm=list(msg.data), maximum_allowed_pwm=maximum)
                self.startup_record('first_non_neutral_guarded_pwm')

    def guard_received(self, msg):
        data = json.loads(msg.data)
        if self.armed and data.get('active_timeout_events', 0):
            self.finish('ABORT', 'Existing command guard reported an active command timeout')

    def check_actuation_started(self, now, mono):
        if (self.armed and self.stage != 'ABORT' and self.first_non_neutral is None and
                (now-self.armed_ros >= 1.0 or mono-self.armed_mono >= 1.0)):
            self.finish('ABORT', 'actuation_not_started')

    def finish(self, state, reason):
        if self.stage == 'ABORT':
            return
        if self.wait_started is not None:
            self.close_depth_wait(state.lower(), reason)
        if self.stage != state:
            self.stage, self.reason, self.halted = state, reason, True
            self.chosen, self.last_path = None, []
            self.stop_sim = self.get_clock().now().nanoseconds*1e-9
            self.stop_wall = time.monotonic()
            self.get_logger().info(f'{state}: {reason}; all PWM=1500')
        self.publish([1500.0]*4)

    def stop(self, request, response):
        response = super().stop(request, response)
        self.finish('ABORT', 'Emergency-stop service; neutral latched')
        return response

    def perceive(self, messages, capture_yaw, receipt):
        started = time.monotonic()
        left_msg, right_msg, info, right_info = messages
        if (left_msg.width, left_msg.height) != (640, 480):
            raise ValueError('Unexpected stereo resolution')
        for ci in (info, right_info):
            if not np.allclose(ci.d, 0) or not np.allclose(np.array(ci.r).reshape(3, 3), np.eye(3)):
                raise ValueError('Non-rectified stereo calibration')
        k = np.array(info.k).reshape(3, 3)
        baseline = -right_info.p[3]/right_info.p[0]
        if not np.allclose(info.k, right_info.k) or abs(baseline-0.12) > 1e-5:
            raise ValueError('Unexpected stereo baseline/intrinsics')
        left, right = [self.bridge.imgmsg_to_cv2(m, 'bgr8') for m in (left_msg, right_msg)]
        pc = self.plan_cfg
        yolo_started = time.monotonic()
        prediction = self.model.predict(left, imgsz=640, conf=pc['confidence_threshold'],
                                        iou=pc['nms_iou'], max_det=100, device='cpu', verbose=False, save=False)[0]
        yolo_done = time.monotonic()
        detections = [dict(index=i, class_id=int(b.cls.item()), class_name=self.model.names[int(b.cls.item())],
                           confidence=float(b.conf.item()), xyxy=b.xyxy[0].cpu().tolist())
                      for i, b in enumerate(prediction.boxes)]
        depth_started = time.monotonic()
        depth_mm, valid, disparity = stereo_depth(left, right, k[0, 0], baseline, self.depth_cfg)
        depth = depth_mm.astype(np.float32)*0.001
        depth[valid == 0] = np.nan
        good, obstacles = filtered_points(depth, disparity, k, self.camera, pc)
        completed = time.monotonic()
        timing = dict(source_stamp_s=stamp(left_msg), source_received_monotonic_s=receipt[0],
                      pair_received_monotonic_s=receipt[1], started_monotonic_s=started,
                      completed_monotonic_s=completed, queue_wait_s=started-receipt[1],
                      yolo_processing_s=yolo_done-yolo_started,
                      stereo_depth_processing_s=completed-depth_started,
                      total_processing_s=completed-started,
                      total_result_latency_s=completed-receipt[0])
        return dict(stamp=stamp(left_msg), yaw=capture_yaw, left=left, detections=detections,
                    k=k, depth=depth, good=good, obstacles=obstacles, timing=timing,
                    raw_disparity=disparity, right=right)

    def consume_perception(self, data):
        """Discard warm-up/stale results; only complete fresh results may arm."""
        now = self.get_clock().now().nanoseconds*1e-9
        timing = dict(data['timing'], ros_now_s=now, source_stamp_age_s=now-data['stamp'],
                      warmup=self.future_warmup, epoch=self.future_epoch)
        self.pending_depth = None
        if self.future_epoch != self.freshness.epoch or self.stage == 'ABORT':
            disposition = 'discarded_old_epoch_or_abort'
        elif self.future_warmup:
            self.warmup_complete = True
            self.warmup_duration_s = data['timing']['completed_monotonic_s']-self.warmup_started_mono
            self.reset_after_warmup()
            disposition = 'discarded_warmup'
        elif not self.armed and (self.warmup_completed_ros is None or data['stamp'] <= self.warmup_completed_ros or
                                not 0 <= timing['source_stamp_age_s'] < self.cfg['sensor_max_age_s']):
            self.consecutive = 0
            disposition = 'discarded_prearm_old_image_source'
        elif not 0 <= timing['source_stamp_age_s'] <= self.cfg['perception_max_age_s']:
            self.consecutive = 0
            disposition = 'discarded_stale_result'
            if self.armed:
                # Record the rejected source so the original armed freshness
                # safety gate explains and latches this abort.
                self.freshness.receive('depth', data['stamp'], time.monotonic())
                self.abort_freshness(self.check_freshness(require_depth=True))
        elif self.preflight_result is None or not self.preflight_result['passed']:
            self.consecutive = 0
            disposition = 'discarded_neutral_rate_preflight'
        else:
            self.freshness.receive('depth', data['stamp'], time.monotonic())
            check = self.check_freshness(require_depth=True)
            if check['clock_ready'] and not check['failed_gates'] and not check['readiness_gates']:
                self.accept(data)
                # Planning also takes time. Recheck before granting an arm or
                # permitting a non-neutral command, rather than using old now.
                check = self.check_freshness(require_depth=True)
                qualified = (self.chosen is not None and self.stage != 'ABORT' and
                             check['clock_ready'] and not check['failed_gates'] and
                             not check['readiness_gates'])
                disposition = 'accepted_fresh' if qualified else 'not_ready_or_safety_abort'
                if qualified and not self.armed:
                    self.maximum_fresh_streak = max(self.maximum_fresh_streak, self.consecutive)
                    self.arm_if_ready(check)
                elif not qualified and not self.armed:
                    self.consecutive = 0
                if check['failed_gates'] and self.stage != 'ABORT':
                    self.abort_freshness(check)
            else:
                self.consecutive = 0
                disposition = 'discarded_freshness_gate'
                if check['clock_ready'] and check['failed_gates']:
                    self.abort_freshness(check)
        timing.update(disposition=disposition, warmup_duration_s=self.warmup_duration_s,
                      fresh_streak=self.consecutive, armed=self.armed,
                      post_validation_source_age_s=self.get_clock().now().nanoseconds*1e-9-data['stamp'])
        self.last_perception_timing = timing
        self.perception_file.write(json.dumps(timing, allow_nan=False)+'\n')
        self.get_logger().info('Perception timing '+json.dumps(timing))

    def arm_if_ready(self, check):
        now, mono = check['ros_now_s'], time.monotonic()
        if (self.warmup_complete and self.preflight_result and self.preflight_result['passed'] and
                not self.halted and self.chosen is not None and self.current_depth_supported and
                0 <= now-self.target_depth_stamp <= self.temporal_cfg['movement_max_age_s'] and
                self.prearm_start_mono is not None and mono-self.prearm_start_mono < 15.0 and
                self.start is not None and now-self.start >= self.cfg['settle_s'] and
                check['clock_ready'] and not check['failed_gates'] and not check['readiness_gates'] and
                self.consecutive >= self.cfg['stable_detections'] and self.actual_pwm == [1500.0]*4 and
                mono-self.actual_wall < 0.5 and abs(self.yaw_rate) < 0.02):
            self.locked = self.armed = True
            self.armed_ros, self.armed_mono = now, mono
            self.approach_ros = self.first_non_neutral = None
            self.stage, self.reason = 'ARMED', 'Three fresh consistent complete results; warm-up discarded; neutral verified'
            self.last_status = 0.0
            self.publish([1500.0]*4)
            self.startup_record('armed')
            self.get_logger().info('Target locked and automatically armed')

    def accept(self, data):
        try:
            self.accept_target(data)
        finally:
            self.temporal_file.write(json.dumps(dict(
                ros_now_s=self.get_clock().now().nanoseconds*1e-9,
                state=self.stage, reason=self.reason, locked=self.locked,
                target=self.last_target, path_valid=self.chosen is not None,
                obstacle_clearance_m=self.current_clearance,
                recovery_consecutive=self.recovery_consecutive, **self.temporal_record), allow_nan=False)+'\n')

    def depth_wait_event(self, event, reason='', **extra):
        record = dict(event=event, ros_time_s=self.get_clock().now().nanoseconds*1e-9,
                      monotonic_time_s=time.monotonic(), reason=reason, **extra)
        self.wait_file.write(json.dumps(record)+'\n')
        self.wait_file.flush()
        os.fsync(self.wait_file.fileno())
        self.get_logger().info('Depth wait '+json.dumps(record))

    def close_depth_wait(self, event, reason=''):
        now = self.get_clock().now().nanoseconds*1e-9
        duration = max(0.0, now-self.wait_started)
        self.wait_total_s += duration
        self.depth_wait_event(event, reason, duration_s=duration)
        self.wait_started = self.wait_started_mono = None
        self.recovery_consecutive = 0

    def wait_for_depth(self, reason):
        self.publish([1500.0]*4)
        self.current_depth_supported = False
        self.chosen, self.last_path = None, []
        self.recovery_consecutive = 0
        if self.stage == 'HOLD':
            self.finish('ABORT', 'Depth unavailable during HOLD: '+reason)
        elif self.armed and self.stage != 'ABORT':
            if self.wait_started is None:
                self.wait_started = self.get_clock().now().nanoseconds*1e-9
                self.wait_started_mono = time.monotonic()
                self.wait_count += 1
                self.depth_wait_event('entry', reason)
            self.stage, self.reason = 'WAIT_FOR_DEPTH', reason
        elif self.stage != 'ABORT':
            self.reason = 'Neutral pre-arm: '+reason

    def update_visual_motion(self, target, t, yaw, consistent):
        """Retain the existing 0.5-filtered visual forward-speed calculation."""
        if target['target_local_m'] is None:
            return
        reference = self.motion_reference
        if reference and consistent:
            dt = t-reference['stamp_s']
            delta = yaw-reference['yaw']
            co, si = math.cos(delta), math.sin(delta)
            old = np.array([[co, si], [-si, co]])@reference['point']
            change = old-np.array(target['target_local_m'])
            if self.armed and np.linalg.norm(change) > self.cfg['maximum_target_step_m']:
                self.finish('ABORT', f'Locked target depth discontinuity: {np.linalg.norm(change):.3f} m')
                return
            if 0.1 < dt <= self.cfg['perception_max_age_s']:
                self.speed = 0.5*self.speed+0.5*float(change[0]/dt)
                self.speed_history.append(dict(start_s=reference['stamp_s'], end_s=t, speed_mps=self.speed))
        self.motion_reference = dict(stamp_s=t, yaw=yaw, point=target['target_local_m'])

    def recover_depth(self):
        now = self.get_clock().now().nanoseconds*1e-9
        if (now-self.wait_started >= self.temporal_cfg['depth_wait_timeout_s'] or
                time.monotonic()-self.wait_started_mono >= self.temporal_cfg['depth_wait_timeout_s']):
            self.finish('ABORT', 'WAIT_FOR_DEPTH timeout: recovery arrived after 3 seconds')
            return
        self.recovery_consecutive += 1
        self.depth_wait_event('recovery_result', fresh_results=self.recovery_consecutive)
        if self.recovery_consecutive >= self.temporal_cfg['recovery_results']:
            self.close_depth_wait('resume', 'Two fresh fused-depth results with safe replanned paths')
            self.stage, self.reason = 'APPROACH', 'Locked target depth recovered; safe path replanned'

    def check_obstacles(self, obstacles, coasting=False):
        from scipy.spatial import cKDTree
        pc = self.plan_cfg
        if not len(obstacles):
            self.finish('ABORT', 'No supported observed obstacle representation')
            return False
        radius = pc['hull_half_width_m']+pc['safety_margin_m']
        # Neutral PWM does not remove inertia: check the last turning corridor
        # and straight coasting at the existing speed safety bound while waiting.
        speed_bound = max(0, self.speed, self.cfg['overspeed_abort_mps'] if coasting else 0)
        length = 0.5+1.5*speed_bound
        s = np.linspace(0, length, max(2, math.ceil(length/pc['path_step_m'])+1))
        centres = []
        for curvature in (self.curvature, 0.0) if coasting else (self.curvature,):
            angle = curvature*s
            x = np.sin(angle)/curvature if abs(curvature)>1e-8 else s
            y = (1-np.cos(angle))/curvature if abs(curvature)>1e-8 else s*0
            centres.extend(np.column_stack((x+o*np.cos(angle), y+o*np.sin(angle))) for o in pc['hull_circle_offsets_m'])
        tree = cKDTree(obstacles)
        corridor_clearance = float(tree.query(np.vstack(centres))[0].min())-radius-pc['path_step_m']
        body = np.array([[o, 0] for o in pc['hull_circle_offsets_m']])
        self.current_clearance = float(tree.query(body)[0].min())-radius
        self.minimum_clearance = min(self.minimum_clearance, self.current_clearance)
        self.temporal_record['coasting_corridor'] = dict(coasting=coasting, speed_bound_mps=speed_bound,
                                                       length_m=length, clearance_m=corridor_clearance)
        if corridor_clearance <= 0:
            self.finish('ABORT', f'Observed obstacle entered inflated stopping corridor: {corridor_clearance:.3f} m')
            return False
        return True

    def accept_target(self, data):
        c, pc = self.cfg, self.plan_cfg
        t, detections = data['stamp'], data['detections']
        self.last_perception = t
        self.current_depth_supported = False
        self.temporal_record = dict(source_stamp_s=t, raw_bbox=None, smoothed_bbox=None, raw_observations=[], fusion=None)
        selected, _ = select_detection(detections, pc['tie_tolerance'], pc['random_seed'])
        consistent = False
        if self.previous is not None:
            expected = self.last_rgb_bearing-(data['yaw']-self.last_rgb_yaw)
            matched = match_target(detections, self.previous, expected, data['k'], c)
            consistent = selected == matched and matched is not None
            if self.locked:
                selected = matched
                consistent = matched is not None
        if selected is None:
            self.consecutive = 0
            self.last_image = annotate_rgb(data['left'], detections, None, None, [], 'Locked target missing; neutral')
            if not (self.output/'initial_annotated.png').exists():
                cv2.imwrite(str(self.output/'initial_annotated.png'), self.last_image)
            self.wait_for_depth('Locked RGB target temporarily unmatched; retaining identity')
            self.check_obstacles(data['obstacles'], coasting=self.armed)
            return
        detection = detections[selected]
        if not consistent and not self.locked:
            self.temporal.clear()
            self.motion_reference = None
            self.speed_history.clear()
        raw_target, masks, observation = self.temporal.observe(detection, data, self.locked)
        self.temporal_record.update(observation)
        self.previous = detection
        self.last_rgb_match, self.last_rgb_yaw = t, data['yaw']
        self.last_rgb_bearing = raw_target['bearing_rad']
        self.update_visual_motion(raw_target, t, data['yaw'], consistent)
        if self.stage == 'ABORT':
            return
        target, fusion = self.temporal.fuse(
            raw_target, t, self.get_clock().now().nanoseconds*1e-9,
            lambda point, a, b: compensate_point(point, a, b, self.imu_history, self.speed_history,
                                                 self.temporal_cfg, self.cfg['overspeed_abort_mps']))
        self.temporal_record['fusion'] = fusion
        self.last_target = target
        self.last_image = annotate_rgb(data['left'], detections, selected, target, masks, self.stage)
        if not (self.output/'initial_annotated.png').exists():
            cv2.imwrite(str(self.output/'initial_annotated.png'), self.last_image)
        if target['range_m'] is None:
            self.wait_for_depth(target.get('reason', 'boundary depth unavailable'))
            self.check_obstacles(data['obstacles'], coasting=self.armed)
            return
        self.current_depth_supported = fusion['current_contributes']
        self.target_depth_stamp = fusion['newest_depth_stamp_s']
        self.last_match, self.last_match_yaw = self.target_depth_stamp, data['yaw']
        self.consecutive = self.consecutive+1 if consistent else 1
        bearing, distance = target['bearing_rad'], target['range_m']
        obstacles = data['obstacles']
        if not self.check_obstacles(obstacles, coasting=self.stage == 'WAIT_FOR_DEPTH'):
            return
        if self.stage == 'HOLD':
            if not c['hold_min_range_m'] <= distance <= c['hold_max_range_m'] or abs(math.degrees(bearing)) > c['hold_heading_error_deg']:
                self.finish('ABORT', 'Neutral HOLD drifted outside range or heading tolerance')
            return
        if self.stage == 'ABORT':
            return
        if self.armed and self.stage != 'WAIT_FOR_DEPTH' and distance <= c['hold_entry_range_m']:
            if distance >= c['hold_min_range_m'] and abs(math.degrees(bearing)) <= c['hold_heading_error_deg']:
                self.finish('HOLD', 'Stereo stand-off reached; no further movement commanded')
            else:
                self.finish('ABORT', 'Too close or heading unsuitable for forward-only final approach')
            return
        # Camera-referenced stop: move toward the target by (range - 1 m).
        # Snapshot planner itself remains unchanged; only its supplied goal differs.
        goal = (distance-c['stand_off_m'])*np.array([math.cos(bearing), math.sin(bearing)])
        self.chosen, _ = plan_path(goal, obstacles, pc)
        if self.chosen is None:
            self.finish('ABORT', 'No collision-free forward curvature-constrained path')
            return
        if abs(math.degrees(bearing)) > c['maximum_heading_error_deg']:
            self.finish('ABORT', 'Heading error too large for a forward-only manoeuvre')
            return
        path = self.chosen[1]
        look = path[min(len(path)-1, int(c['lookahead_m']/pc['path_step_m'])), :2]
        self.curvature = float(2*look[1]/max(0.01, np.dot(look, look)))
        if abs(self.curvature) > 1/pc['minimum_turning_radius_m']+1e-6:
            self.finish('ABORT', 'Pure-pursuit curvature exceeds configured minimum radius')
            return
        self.last_path = path[::2].tolist()
        self.path_stamp = t
        if self.stage == 'WAIT_FOR_DEPTH':
            self.recover_depth()
        if self.armed and self.stage == 'APPROACH':
            self.replans_moving += 1

    def publish_presentation(self, now):
        """Read-only display output; no GUI value feeds perception or control."""
        if self.presentation_text_pub is None:
            return
        target = self.last_target or {}
        distance, bearing = target.get('range_m'), target.get('bearing_deg')
        confidence = f'{self.previous["confidence"]:.2f}' if self.previous else '--'
        lines = [f'{self.stage} | confidence {confidence}',
                 f'Target locked: {self.locked}',
                 f'Range: {distance:.2f} m' if distance is not None else 'Range: unavailable',
                 f'Bearing: {bearing:+.1f} deg' if bearing is not None else 'Bearing: unavailable',
                 f'Path valid: {self.chosen is not None} | replans: {self.replans_moving}',
                 'PWM: '+', '.join(f'{v:.0f}' for v in self.actual_pwm),
                 f'Last perception age: {max(0, now-self.last_perception):.1f} s' if self.last_perception else 'Warming up; neutral',
                 *textwrap.wrap(self.reason, width=42)[:2]]
        self.presentation_text_pub.publish(String(data='\n'.join(lines)))
        if self.last_image is not None and self.last_image is not self.presented_image:
            image = self.bridge.cv2_to_imgmsg(self.last_image, encoding='bgr8')
            image.header.stamp = Time(seconds=self.last_perception).to_msg()
            self.presentation_image_pub.publish(image)
            self.presented_image = self.last_image

    def approach_pwm(self, desired):
        return forward_pwm(desired, max(0, self.speed), self.curvature, self.yaw_rate, self.cfg)

    def tick(self):
        now = self.get_clock().now().nanoseconds*1e-9
        wall = time.monotonic()
        was_armed_state = self.stage == 'ARMED'
        if now < self.last_clock:
            self.freshness.clear()
            self.reset_timestamp_state(now)
        if self.freshness.clock_ready and now > 0 and self.start is None:
            self.start = now
            self.prearm_start_mono = wall
        if now != self.last_clock:
            self.last_clock_wall = wall
        self.last_clock = now
        elapsed = now-self.start if self.start is not None else 0
        if self.stage != 'ABORT' and (elapsed >= self.cfg['runtime_timeout_s'] or wall-self.wall_start > self.cfg['wall_timeout_s']):
            self.finish('ABORT', '90-second simulation timeout or wall-time watchdog')
        if (not self.armed and self.stage != 'ABORT' and self.prearm_start_mono is not None and
                wall-self.prearm_start_mono >= 15.0):
            if not self.warmup_complete:
                timeout = '15-second perception warm-up timeout'
            elif self.first_postwarmup_pair is None:
                timeout = 'No fresh advancing stereo pair within 15 seconds after warm-up'
            else:
                timeout = '15-second post-warm-up perception qualification timeout'
            self.finish('ABORT', timeout+'; '
                        f'fresh complete streak={self.consecutive}/{self.cfg["stable_detections"]}; '
                        f'last latency={self.last_perception_timing}')
            self.startup_record('startup_timeout_with_publisher_rates_and_stamps')
        if (self.stage == 'WAIT_FOR_DEPTH' and
                (now-self.wait_started >= self.temporal_cfg['depth_wait_timeout_s'] or
                 wall-self.wait_started_mono >= self.temporal_cfg['depth_wait_timeout_s'])):
            self.finish('ABORT', 'WAIT_FOR_DEPTH timeout: no two consecutive safe fresh fused-depth results within 3 seconds')
        if self.future and self.future.done():
            future, self.future = self.future, None
            try:
                data = future.result()
                self.count_rate('worker_completed', data['stamp'])
                self.consume_perception(data)
            except Exception as exc:
                self.finish('ABORT', f'Perception exception: {type(exc).__name__}: {exc}')
        # Refresh both clocks after processing; never reuse an earlier "now"
        # across a potentially expensive callback.
        now = self.get_clock().now().nanoseconds*1e-9
        wall = time.monotonic()
        check = self.check_freshness(require_depth='depth' in self.freshness.messages)
        self.check_sensor_preflight()
        if self.stage != 'ABORT':
            if not check['clock_ready']:
                self.consecutive = 0
            if check['clock_ready'] and check['failed_gates'] and elapsed >= self.cfg['settle_s']:
                self.abort_freshness(check)
            if not self.armed and check['readiness_gates']:
                self.consecutive = 0
            sensors_not_ready = any(g.startswith(tuple(n+'.' for n in Freshness.SENSOR_NAMES))
                                    for g in check['readiness_gates'])
            if (self.stage != 'ABORT' and check['clock_ready'] and not check['failed_gates'] and
                    not sensors_not_ready and self.latest is not None and self.imu_history and self.future is None and
                    (not self.armed or now-self.last_submit >= self.temporal_cfg['perception_period_s'])):
                # An accepted pair may have aged while the previous job ran.
                issue = stereo_pair_issue(self.latest, now, self.warmup_completed_ros or 0.0,
                                          self.processed_pair_stamps, self.processed_pair_stamps,
                                          self.cfg['sensor_max_age_s'])
                if issue:
                    self.pair_rejections[issue] = self.pair_rejections.get(issue, 0)+1
                    self.consecutive = 0
                    self.latest = self.latest_receipt = None
                else:
                    t = stamp(self.latest[0])
                    capture_yaw = min(self.imu_history, key=lambda v: abs(v[0]-t))[1]
                    self.last_submit = now
                    self.last_input_stamp = t
                    self.processed_pair_stamps = (t, stamp(self.latest[1]))
                    self.future_epoch = self.freshness.epoch
                    self.future_warmup = not self.warmup_complete
                    if self.future_warmup:
                        self.warmup_started_mono = wall
                    self.pending_depth = (t, self.latest_receipt[0])
                    self.count_rate('worker_submitted', t)
                    self.future = self.pool.submit(self.perceive, self.latest, capture_yaw, self.latest_receipt)
                    self.latest = self.latest_receipt = None
        if self.armed and self.stage != 'ABORT':
            if now-self.last_rgb_match > self.cfg['target_lost_timeout_s']:
                self.finish('ABORT', 'Locked target lost for more than 2 seconds')
            elif self.speed > self.cfg['overspeed_abort_mps']:
                self.finish('ABORT', f'Visual forward-speed estimate exceeded safety limit: {self.speed:.3f} m/s')
            elif self.speed > 0.04 and abs(self.yaw_rate) > self.speed/self.plan_cfg['minimum_turning_radius_m']+0.01:
                self.finish('ABORT', 'Measured IMU yaw rate exceeds visual-speed/minimum-radius bound')
        self.check_actuation_started(now, wall)
        if (was_armed_state and self.stage == 'ARMED' and not self.halted and self.chosen is not None and
                check['clock_ready'] and not check['failed_gates'] and not check['readiness_gates'] and
                self.current_depth_supported and
                0 <= now-self.target_depth_stamp <= self.temporal_cfg['movement_max_age_s']):
            self.stage, self.reason = 'APPROACH', 'Armed checks passed; following the fresh local path'
            self.approach_ros, self.last_status = now, 0.0
            self.startup_record('approach')
        pwm = [1500.0]*4
        if (self.armed and self.stage == 'APPROACH' and self.chosen is not None and check['clock_ready'] and
                not check['failed_gates'] and self.current_depth_supported and
                0 <= now-self.target_depth_stamp <= self.temporal_cfg['movement_max_age_s'] and
                now-self.last_match <= self.cfg['perception_max_age_s']):
            desired = min(self.cfg['cruise_speed_mps'], max(0, 0.12*(self.last_target['range_m']-self.cfg['stand_off_m'])))
            pwm = self.approach_pwm(desired)
        self.publish(pwm)
        if wall-self.last_startup_log >= 1.0:
            self.last_startup_log = wall
            self.startup_record('progress')
            self.record_rates()
        if wall-self.last_status >= 0.1:
            self.last_status = wall
            target = self.last_target or {}
            value = dict(stamp_s=now, elapsed_s=elapsed, state=self.stage, reason=self.reason,
                         confidence=self.previous['confidence'] if self.previous else None,
                         target_range_m=target.get('range_m'), bearing_deg=target.get('bearing_deg'),
                         target_stamp_s=self.last_match, path_valid=self.chosen is not None,
                         pwm=pwm, locked=self.locked, stable_detections=self.consecutive,
                         visual_speed_mps=self.speed, curvature_per_m=self.curvature,
                         yaw_rate_enu=self.yaw_rate, minimum_observed_clearance_m=self.current_clearance,
                         replans_moving=self.replans_moving, path_stamp_s=self.path_stamp,
                         path_local=self.last_path, neutral_s=now-self.stop_sim if self.stop_sim else 0,
                         freshness_failure=self.last_failed_freshness,
                         warmup_complete=self.warmup_complete, warmup_duration_s=self.warmup_duration_s,
                         maximum_fresh_streak=self.maximum_fresh_streak,
                         stereo_preflight_passed=self.preflight_result['passed'] if self.preflight_result else None,
                         armed_ros_s=self.armed_ros, approach_ros_s=self.approach_ros,
                         first_non_neutral_guarded_pwm=self.first_non_neutral,
                         perception_timing=self.last_perception_timing,
                         rgb_stamp_s=self.last_rgb_match, current_target_depth_supported=self.current_depth_supported,
                         newest_target_depth_age_s=now-self.target_depth_stamp if self.target_depth_stamp else None,
                         depth_wait_count=self.wait_count,
                         depth_wait_total_s=self.wait_total_s+(now-self.wait_started if self.wait_started is not None else 0),
                         depth_recovery_consecutive=self.recovery_consecutive)
            self.status_pub.publish(String(data=json.dumps(value)))
            self.publish_presentation(now)
        if self.stop_wall is not None:
            duration = now-self.stop_sim if wall-self.last_clock_wall < 2 else wall-self.stop_wall
            if duration >= self.cfg['neutral_duration_s']:
                self.done = True


class Evaluation(Node):
    """Separate process. Truth is used only to measure motion and draw the plot."""
    def __init__(self, output):
        from nav_msgs.msg import Odometry
        from visualization_msgs.msg import Marker
        from vessel_terminal_docking import quay_geometry
        Node.__init__(self, 'evaluate_visual_approach', parameter_overrides=[Parameter('use_sim_time', value=True)])
        self.output = output
        self.truth, self.paths, self.states, self.actual = [], [], [], []
        self.status = {}
        self.last_truth = self.last_path = 0.0
        self.contacts = self.overlaps = 0
        self.journal = open(output/'evaluator_samples.jsonl', 'x', buffering=1)
        self.last_journal_sync = time.monotonic()
        self.audit_error = None
        self.pier, self.fingers = quay_geometry(json.loads((ROOT/'config/site_environment.json').read_text()))
        self.file = open(output/'telemetry.csv', 'x', buffering=1)
        self.writer = csv.writer(self.file)
        self.writer.writerow(['time_s', 'elapsed_s', 'confidence', 'target_range_m', 'bearing_deg', 'path_valid',
                              'pwm_1', 'pwm_2', 'pwm_3', 'pwm_4', 'state', 'reason', 'locked', 'replans_moving',
                              'visual_speed_mps', 'curvature_per_m', 'observed_clearance_m', 'target_stamp_s'])
        self.create_subscription(Odometry, '/sensors/odometry', self.truth_received, qos_profile_sensor_data)
        self.create_subscription(Marker, '/selene/inspection/pier_contact', self.contact_received, 10)
        self.create_subscription(String, '/selene/berth_approach/status', self.status_received, 10)
        self.create_subscription(Float64MultiArray, '/thruster_setpoints', self.pwm_received, 10)
        self.graph = {}
        self.create_timer(2.0, self.audit)
        self.create_timer(1.0, self.persist_summary)

    def persist(self, kind, data):
        now = time.monotonic()
        self.journal.write(json.dumps(dict(kind=kind, received_monotonic_s=now, data=data), allow_nan=False)+'\n')
        if kind == 'contact' or now-self.last_journal_sync >= 1.0:
            self.journal.flush()
            os.fsync(self.journal.fileno())
            self.last_journal_sync = now

    def persist_summary(self, final=False):
        # Recoverable even if plotting fails or the process is killed later.
        self.file.flush()
        self.journal.flush()
        os.fsync(self.file.fileno())
        os.fsync(self.journal.fileno())
        summary = dict(final_partial=final, last_status={k:v for k,v in self.status.items() if k != 'path_local'},
                       truth_samples=len(self.truth), last_truth=self.truth[-1] if self.truth else None,
                       contacts=self.contacts, conservative_overlaps=self.overlaps,
                       last_actual_pwm=self.actual[-1] if self.actual else None,
                       graph=self.graph, audit_error=self.audit_error,
                       use_sim_time=self.get_parameter('use_sim_time').value,
                       recovery_source='evaluator_samples.jsonl contains incremental truth, contacts, PWM, status and paths')
        atomic_json(self.output/'partial_summary.json', summary)

    def truth_received(self, msg):
        from vessel_terminal_docking import footprint, polygon_distance, yaw
        t = stamp(msg)
        p = msg.pose.pose.position
        angle = math.pi/2-yaw(msg.pose.pose.orientation)
        hull = footprint(p.y, p.x, angle, {'hull_half_width_m': 0.445126, 'hull_half_length_m': 0.656283})
        overlap_now = int(min(polygon_distance(hull, poly) for poly in [self.pier, *self.fingers]) <= 0)
        self.overlaps += overlap_now
        if overlap_now:
            self.persist('contact', dict(source='conservative_hull_overlap', stamp_s=t, count=self.overlaps))
        if t-self.last_truth >= 0.1:
            self.last_truth = t
            self.truth.append([t, p.y, p.x, angle])
            self.persist('truth', self.truth[-1])

    def contact_received(self, _msg):
        self.contacts += 1
        self.persist('contact', dict(source='MainPier_contact', stamp_s=stamp(_msg), count=self.contacts))

    def pwm_received(self, msg):
        now = self.get_clock().now().nanoseconds*1e-9
        if now > 0:
            self.actual.append([now, list(msg.data)])
            self.persist('actual_pwm', self.actual[-1])

    def status_received(self, msg):
        d = json.loads(msg.data)
        self.status = d
        self.states.append(d)
        self.persist('status', {k:v for k,v in d.items() if k != 'path_local'})
        self.writer.writerow([d['stamp_s'], d['elapsed_s'], d['confidence'], d['target_range_m'], d['bearing_deg'], d['path_valid'],
                              *d['pwm'], d['state'], d['reason'], d['locked'], d['replans_moving'], d['visual_speed_mps'],
                              d['curvature_per_m'], d['minimum_observed_clearance_m'], d['target_stamp_s']])
        if d['path_local'] and d['path_stamp_s'] != self.last_path:
            self.last_path = d['path_stamp_s']
            self.paths.append((self.last_path, np.array(d['path_local'])))
            self.persist('path', dict(stamp_s=self.last_path, local=d['path_local']))

    def audit(self):
        try:
            subs = self.get_subscriber_names_and_types_by_node('vessel_berth_approach', '/')
            if subs:
                self.graph = dict(controller_subscriptions=subs,
                                  truth_subscribers=[i.node_name for i in self.get_subscriptions_info_by_topic('/sensors/odometry')],
                                  gps_subscribers=[i.node_name for i in self.get_subscriptions_info_by_topic('/sensors/gps')])
        except Exception as exc:
            # Graph discovery races with normal controller startup/shutdown.
            self.audit_error = f'{type(exc).__name__}: {exc}'
            self.persist('audit_unavailable', self.audit_error)

    def report(self):
        import matplotlib.pyplot as plt
        d = self.status
        starts = [s['stamp_s'] for s in self.states if s['state'] == 'APPROACH']
        armed_at = min(starts) if starts else math.inf
        track = np.array(self.truth)
        moving = track[track[:, 0] >= armed_at] if len(track) else np.empty((0, 4))
        travelled = float(np.linalg.norm(np.diff(moving[:, 1:3], axis=0), axis=1).sum()) if len(moving)>1 else 0.0
        total_travelled = float(np.linalg.norm(np.diff(track[:, 1:3], axis=0), axis=1).sum()) if len(track)>1 else 0.0
        actual_neutral = []
        for sample in reversed(self.actual):
            if sample[1] != [1500.0]*4:
                break
            actual_neutral.append(sample)
        neutral_s = actual_neutral[0][0]-actual_neutral[-1][0] if len(actual_neutral)>1 else 0.0
        neutral_gap = max((actual_neutral[i][0]-actual_neutral[i+1][0] for i in range(len(actual_neutral)-1)), default=math.inf)
        holds = [s['stamp_s'] for s in self.states if s['state'] == 'HOLD']
        hold_s = holds[-1]-holds[0] if len(holds)>1 and d.get('state') == 'HOLD' else 0.0
        clearance = [s['minimum_observed_clearance_m'] for s in self.states if s['minimum_observed_clearance_m'] is not None]
        stopped_s = 0.0
        if len(track)>1:
            speeds = np.linalg.norm(np.diff(track[:, 1:3], axis=0), axis=1)/np.diff(track[:, 0])
            for i in range(len(speeds)-1, -1, -1):
                if speeds[i] >= 0.05:
                    break
                stopped_s += track[i+1, 0]-track[i, 0]
        collision = self.contacts > 0 or self.overlaps > 0
        target_range, bearing = d.get('target_range_m'), d.get('bearing_deg')
        fresh = bool(d and d['stamp_s']-d['target_stamp_s'] <= 1.8)
        success = bool(travelled >= 2 and d.get('locked') and d.get('replans_moving', 0)>0 and
                       not collision and target_range is not None and 0.8 <= target_range <= 1.2 and
                       bearing is not None and abs(bearing)<=10 and min(neutral_s, hold_s, stopped_s)>=10 and fresh and neutral_gap<=0.2)
        evidence = dict(final_actual_pwm=self.actual[-1][1] if self.actual else None,
                        consecutive_neutral_duration_s=neutral_s, final_neutral_samples=list(reversed(actual_neutral)),
                        maximum_neutral_sample_gap_s=neutral_gap if math.isfinite(neutral_gap) else None,
                        source='/thruster_setpoints AFTER existing command guard', graph=self.graph)
        (self.output/'neutral_evidence.json').write_text(json.dumps(evidence, indent=2)+'\n')
        summary = dict(success=success, armed=bool(starts), travelled_after_arming_m=travelled,
                       total_physical_travel_m=total_travelled, final_target_range_m=target_range,
                       final_bearing_error_deg=abs(bearing) if bearing is not None else None,
                       target_measurement_fresh=fresh, minimum_observed_clearance_m=min(clearance) if clearance else None,
                       hold_duration_s=hold_s, neutral_duration_s=neutral_s, stopped_duration_s=stopped_s,
                       collision=collision if self.truth else None, contacts=self.contacts, overlaps=self.overlaps,
                       truth_samples=len(self.truth), state=d.get('state'), reason=d.get('reason'),
                       freshness_failure=d.get('freshness_failure'), graph=self.graph)
        atomic_json(self.output/'summary.json', summary)
        # Write the numeric report before attempting plotting.
        atomic_json(self.output/'partial_summary.json', dict(final_partial=True, **summary))
        (self.output/'REPORT.md').write_text('# Single autonomous visual approach\n\nFinal persisted summary:\n\n```json\n'+json.dumps(summary, indent=2)+'\n```\n')
        fig, ax = plt.subplots(figsize=(9, 7))
        if len(track):
            origin = track[0, 1:3]
            a = track[0, 3]
            local_rotation = np.array([[math.cos(a), math.sin(a)], [-math.sin(a), math.cos(a)]])
            trajectory = (track[:, 1:3]-origin)@local_rotation.T
            for t, path in self.paths:
                pose = track[np.argmin(abs(track[:, 0]-t))]
                a = pose[3]
                rotation = np.array([[math.cos(a), -math.sin(a)], [math.sin(a), math.cos(a)]])
                transformed = (path[:, :2]@rotation.T+pose[1:3]-origin)@local_rotation.T
                ax.plot(transformed[:, 0], transformed[:, 1], color='steelblue', alpha=0.22)
            ax.plot(trajectory[:, 0], trajectory[:, 1], color='black', linewidth=2, label='Executed trajectory (evaluation truth only)')
            ax.scatter(trajectory[0, 0], trajectory[0, 1], color='green', label='Start')
            ax.scatter(trajectory[-1, 0], trajectory[-1, 1], color='red', label='Stop')
        ax.plot([], [], color='steelblue', label='Successive locally planned paths')
        ax.set_aspect('equal', adjustable='datalim')
        ax.set(xlabel='Initial boat-frame forward (m)', ylabel='Initial boat-frame left (m)',
               title=f"Single autonomous approach: {d.get('state', 'no status')}; Rmin=2 m")
        ax.grid(alpha=0.3)
        ax.legend()
        fig.tight_layout()
        fig.savefig(self.output/'paths_trajectory.png', dpi=150)
        plt.close(fig)
        text = f'''# Single autonomous visual approach

Result: **{'PASS' if success else 'FAIL'}**. One runtime test; no tuning/retry.

- Moved under approach control: {bool(starts and travelled > 0.05)}.
- Travelled distance after arming (separate truth evaluation): {travelled:.6f} m.
- Total physical travel including pre-arm settling: {total_travelled:.6f} m.
- Final stereo range: {target_range} m; measurement fresh: {fresh}.
- Final approach-direction heading error (absolute target bearing): {abs(bearing) if bearing is not None else None} degrees.
- Minimum observed inflated-body clearance: {min(clearance) if clearance else None} m.
- Final state: {d.get('state')}; reason: {d.get('reason')}.
- Locked target: {d.get('locked')}; replans after arming: {d.get('replans_moving', 0)}.
- HOLD duration: {hold_s:.3f} s; consecutive actual neutral PWM: {neutral_s:.3f} s.
- Final continuous speed below 0.05 m/s: {stopped_s:.3f} s.
- Collision observed: {collision}; MainPier contact messages: {self.contacts}; conservative hull/pier-or-finger overlaps: {self.overlaps}.

The detector is RGB-only and retains its original `quay-detection` label. A target is locked after three consecutive highest-confidence detections agreeing in IoU/bearing. Afterwards only that lock is matched; it is never replaced by a new highest-confidence target. Depth, observed obstacles and the original finite car-like candidate planner update at approximately 1 Hz. Speed is estimated from successive target positions corrected only by integrated IMU yaw rate. GPS, AMCL, SLAM, world pose and setup metadata are absent from controller inputs. The evaluator alone reads ground truth for travel, collision checks and plot alignment.

Goal distance is stereo range from the left camera (1.0 m), not boat-origin distance. Heading error means the current centre-ray bearing of the locked target, not an inferred quay orientation. Clearances concern supported stereo points only; unseen surfaces and berth semantics are unverified. Positive surge with positive-only differential thrust prohibits commanded reverse/lateral/in-place rotation. The controller caps commanded curvature and checks IMU yaw rate against visual speed. Stop events latch all four PWM values to 1500.

Input audit: `{json.dumps(self.graph)}`.

Freshness failure raw values: `{json.dumps(d.get('freshness_failure'))}`.
Trajectory, collisions, actual PWM and path samples were persisted incrementally in `evaluator_samples.jsonl`. Numeric summaries were flushed before plotting. Simulation time is enabled on this evaluator.
'''
        (self.output/'REPORT.md').write_text(text)
        print(text.split('The detector')[0], flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--evaluate', action='store_true')
    parser.add_argument('--presentation-gui', action='store_true', help='Publish read-only live Stonefish overlay')
    args = parser.parse_args()
    rclpy.init(signal_handler_options=SignalHandlerOptions.NO)
    if args.evaluate:
        node = Evaluation(args.output)
    else:
        from ultralytics import YOLO
        import torch
        torch.set_num_threads(2)
        cv2.setNumThreads(2)
        cfg = json.loads((ROOT/'config/berth_path_demo.json').read_text())
        model = YOLO(cfg['model'])
        if model.task != 'detect':
            raise ValueError('Expected existing RGB detection model')
        node = VisualApproach(args.output, model, args.presentation_gui)

    def interrupted(_signal, _frame):
        raise KeyboardInterrupt

    signal.signal(signal.SIGINT, interrupted)
    signal.signal(signal.SIGTERM, interrupted)
    try:
        while rclpy.ok() and (args.evaluate or not node.done):
            rclpy.spin_once(node, timeout_sec=0.05)
    except KeyboardInterrupt:
        if not args.evaluate:
            node.finish('ABORT', 'Process interrupted/emergency shutdown')
    finally:
        # A launch signal can arrive after a controller exit has already started
        # cleanup. Do not interrupt durable writes or the final partial report.
        signal.signal(signal.SIGINT, signal.SIG_IGN)
        signal.signal(signal.SIGTERM, signal.SIG_IGN)
        if args.evaluate:
            try:
                node.persist_summary(final=True)
                node.report()
            finally:
                node.file.close()
                node.journal.close()
        else:
            for _ in range(5):
                node.publish([1500.0]*4)
                time.sleep(0.04)
            node.pool.shutdown(wait=True, cancel_futures=True)
            node.freshness_file.flush()
            os.fsync(node.freshness_file.fileno())
            node.freshness_file.close()
            node.perception_file.flush()
            os.fsync(node.perception_file.fileno())
            node.perception_file.close()
            atomic_json(node.output/'startup_summary.json', node.startup_snapshot())
            node.audit_camera_topics()
            node.record_rates('shutdown')
            for file in (node.temporal_file, node.wait_file, node.startup_file, node.rate_file):
                file.flush()
                os.fsync(file.fileno())
                file.close()
            if node.last_image is not None:
                cv2.rectangle(node.last_image, (0, 480), (640, 505), (0, 0, 0), -1)
                cv2.putText(node.last_image, f'{node.stage}: {node.reason}'[:85], (8, 499),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.38, (255, 255, 255), 1, cv2.LINE_AA)
                cv2.imwrite(str(args.output/'final_annotated.png'), node.last_image)
        node.destroy_node()
        rclpy.try_shutdown()


if __name__ == '__main__':
    main()
