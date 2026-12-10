#!/usr/bin/env python3
"""Independent lightweight GPS/SLAM + IMU azimuth command process."""
import argparse
import json
import math
import os
from pathlib import Path
import signal
import sys
import time
from functools import wraps

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path[:0] = [str(ROOT/'tools'), str(HERE.parent/'wave_docking')]
import numpy as np
from scipy.spatial.transform import Rotation
import rclpy
from rclpy.clock import Clock, ClockType
from rclpy.signals import SignalHandlerOptions
from sensor_msgs.msg import JointState
from nav_msgs.msg import Odometry
from rtabmap_msgs.msg import OdomInfo
from std_msgs.msg import String, Float64MultiArray
from gps_imu_quay_approach import Approach
from wave_control import imu_planar_yaw_rate
from free_motion import AzimuthDrive, guidance
from path_progress import route_target
from drift_recovery import DriftCompensator, motion_limits
from predictive_tracking import make_drift
from near_quay import approach_speed


def measured_callback(name):
    def decorate(function):
        @wraps(function)
        def call(self, *args):
            began = time.monotonic()
            try:
                return function(self, *args)
            finally:
                self.callback_max_s[name] = max(self.callback_max_s.get(name, 0.), time.monotonic()-began)
        return call
    return decorate


class FreeDrive(Approach):
    stsmc = None
    vo_loss_ignored_near_quay = False
    paused_for_vo_loss = False

    def __init__(self, output, cfg):
        super().__init__()
        self.output, self.cfg = output, cfg
        self.motion_cfg = cfg['wave_control']['free_motion']
        self.drive = AzimuthDrive(ROOT/'data/vehicle_assets/drones/selene.scn', self.motion_cfg)
        if self.motion_cfg.get('tracking_controller') == 'stsmc':
            from stsmc import SuperTwisting
            self.stsmc = SuperTwisting(self.motion_cfg['stsmc'])
        self.drift = make_drift(self.motion_cfg)
        self.reference = None
        self.reference_epoch = None
        self.callback_max_s = {}
        self.last_log_s = self.last_telemetry_s = 0.
        self.angles = [math.pi]*4
        self.intent = dict(mode='neutral', sequence=-1)
        self.pose = None
        self.pose_covariance_diagonal = None
        self.plan = None
        self.index = 0
        self.last_ros = None
        self.last_publish = None
        self.rate = 0.
        self.vo_lost = None
        self.vo_stamp = None
        self.log = (output/'drive.jsonl').open('x', buffering=1)
        self.commanded_angles = self.angles.copy()
        for timer in list(self.timers):
            self.destroy_timer(timer)
        self.create_subscription(String, '/selene/free_motion/intent', self.receive, 1)
        self.create_subscription(Odometry, '/localization/odometry', self.localisation, 10)
        self.create_subscription(OdomInfo, '/selene/slam/odom_info', self.vo_status, 10)
        self.create_subscription(JointState, '/servo_states', self.servos, 10)
        self.create_subscription(String, '/selene/control/status', self.guard, 10)
        self.telemetry = self.create_publisher(String, '/selene/free_motion/telemetry', 1)
        self.create_timer(.05, self.tick, clock=Clock(clock_type=ClockType.STEADY_TIME))
        (output/'DRIVE_READY.json').write_text(json.dumps(dict(pid=os.getpid(),
            subscriptions=[s.topic_name for s in self.subscriptions],
            publishers=[p.topic_name for p in self.publishers], use_sim_time=True), indent=2))

    def imu(self, msg):
        began = time.monotonic()
        super().imu(msg)
        q, w = msg.orientation, msg.angular_velocity
        self.rate = imu_planar_yaw_rate([q.x,q.y,q.z,q.w], [w.x,w.y,w.z])
        self.callback_max_s['imu'] = max(self.callback_max_s.get('imu', 0.), time.monotonic()-began)

    def gps(self, msg):
        began = time.monotonic()
        super().gps(msg)
        self.callback_max_s['gps'] = max(self.callback_max_s.get('gps', 0.), time.monotonic()-began)

    @measured_callback('localisation')
    def localisation(self, msg):
        q, p, v = msg.pose.pose.orientation, msg.pose.pose.position, msg.twist.twist.linear
        stamp = msg.header.stamp.sec+msg.header.stamp.nanosec*1e-9
        if self.pose is not None and stamp <= self.pose['stamp']:
            return
        yaw = math.atan2(2*(q.w*q.z+q.x*q.y), 1-2*(q.y*q.y+q.z*q.z))
        velocity = [v.x, v.y]
        if self.motion_cfg.get('predictive_tracking'):
            # Twist is child-frame FLU, including wave roll/pitch/heave. First
            # rotate all THREE components into map, then express horizontal
            # velocity in the heading frame used by the planar controller.
            world = Rotation.from_quat([q.x, q.y, q.z, q.w]).apply([v.x, v.y, v.z])
            c, s = math.cos(yaw), math.sin(yaw)
            velocity = (np.array([[c, s], [-s, c]]) @ world[:2]).tolist()
        self.pose = dict(stamp=stamp, xy=[p.x,p.y], yaw=yaw, velocity=velocity,
                         body_velocity=[v.x,v.y,v.z], quaternion=[q.x,q.y,q.z,q.w])
        self.pose_covariance_diagonal = [float(msg.pose.covariance[i*7]) for i in range(6)]

    @measured_callback('servos')
    def servos(self, msg):
        values = dict(zip(msg.name, msg.position))
        names = [f'selene/Joint{i}' for i in range(1, 5)]
        if all(n in values for n in names) and np.isfinite([values[n] for n in names]).all():
            self.angles = [values[n] % (2*math.pi) for n in names]

    def vo_status(self, msg):
        """Record status; tick applies the selected distance-dependent pause policy."""
        stamp = msg.header.stamp.sec + msg.header.stamp.nanosec * 1e-9
        if self.vo_stamp is not None and stamp <= self.vo_stamp:
            return
        lost = bool(msg.lost)
        if lost != self.vo_lost:
            self.log.write(json.dumps(dict(kind='visual_tracking', stamp_s=stamp,
                lost=lost, inliers=int(msg.inliers), route_generation=self.intent.get('path_generation'),
                pose_source='/localization/odometry',
                speed_policy=('pause_outside_2m_continue_inside' if self.cfg.get('pause_for_vo_loss_before_entry') else 'unchanged'),
                mode='IMU_EKF_propagation' if lost else 'visual_tracking'))+'\n')
        self.vo_stamp, self.vo_lost = stamp, lost

    def visual_pause(self, mode, now):
        distance = None
        if self.cfg.get('pause_for_vo_loss_before_entry') and mode == 'path':
            self.vo_loss_ignored_near_quay |= bool(self.intent.get('stored_map_navigation', False))
            entrance = self.intent.get('quay_entrance')
            if self.pose is not None and entrance is not None:
                inward = np.asarray(entrance['inward_centreline'], float)
                norm = np.linalg.norm(inward)
                if np.isfinite(norm) and norm > 1e-9:
                    distance = float((np.asarray(entrance['entrance_centre'])-self.pose['xy']) @ inward/norm)
                    self.vo_loss_ignored_near_quay |= bool(math.isfinite(distance) and
                        distance <= self.cfg.get('stored_map_entry_distance_m', 2.))
            pause = not self.vo_loss_ignored_near_quay and self.vo_lost is not False
        else:
            pause = False  # GPS and profiles without this policy retain their behavior.
        if pause != self.paused_for_vo_loss:
            self.log.write(json.dumps(dict(kind='visual_tracking_pause', stamp_s=now,
                active=pause, vo_lost=self.vo_lost, entrance_plane_distance_m=distance,
                close_range_latched=self.vo_loss_ignored_near_quay,
                route_generation=self.intent.get('path_generation'),
                reason=('waiting_for_visual_tracking' if pause else
                        'stored_map_entry' if self.vo_loss_ignored_near_quay else 'tracking_recovered_or_mode_changed')))+'\n')
        self.paused_for_vo_loss = pause
        return pause

    def receive(self, msg):
        began = time.monotonic()
        value = json.loads(msg.data)
        if value['sequence'] <= self.intent['sequence']:
            return
        if 'path' in value:
            new_plan = np.array(value['path'], dtype=float)
            same_route = (self.plan is not None and
                          np.array_equal(new_plan, self.plan))
            # A stage/goal-epoch change on the identical complete route must
            # not rewind progress to an already-passed pre-dock junction.
            self.plan = new_plan
            if not same_route:
                self.index = (0 if self.pose is None else route_target(self.plan,
                    [*self.pose['xy'], self.pose['yaw']])['index'])
        if 'reference_path' in value and value['goal_epoch'] != self.reference_epoch:
            self.reference = np.array(value['reference_path'], dtype=float)
            self.reference.setflags(write=False)
            self.reference_epoch = value['goal_epoch']
        self.intent = value
        self.callback_max_s['intent'] = max(self.callback_max_s.get('intent', 0.), time.monotonic()-began)

    @measured_callback('guard')
    def guard(self, msg):
        self.log.write(json.dumps(dict(kind='guard', received=time.monotonic(), **json.loads(msg.data)))+'\n')

    def publish(self, pwm):
        if len(pwm) != 4 or not np.isfinite(pwm).all() or not all(1100 <= p <= 1900 for p in pwm):
            raise ValueError('Invalid PWM')
        angles = getattr(self, 'commanded_angles', [math.pi]*4)
        if not np.isfinite(angles).all() or not all(0 <= a <= 2*math.pi for a in angles):
            raise ValueError('Invalid servo command')
        self.tp.publish(Float64MultiArray(data=list(pwm)))
        message = JointState(name=[f'selene/Joint{i}' for i in range(1, 5)], position=list(angles))
        message.header.stamp = self.get_clock().now().to_msg()
        self.sp.publish(message)

    def tick(self):
        began = time.monotonic()
        now = self.get_clock().now().nanoseconds*1e-9
        clock_read_s = time.monotonic()-began
        if now <= 0 or self.last_ros is not None and now <= self.last_ros:
            return  # Preserve the existing paused-clock watchdog behavior.
        self.last_ros = now
        mode = self.intent['mode']
        desired, measured = np.zeros(3), np.array([0.,0.,self.rate])
        neutral, limit, tracking = True, self.cfg.get('motion_overrides', {}).get('maximum_force_per_thruster_n', 3.), {}
        source = None
        stsmc_in_zone = False
        imu_enu_yaw = math.pi/2-(self.yaw-self.heading)
        if mode == 'gps' and not self.halted:
            fresh = 0 <= now-self.gps_stamp < .5 and 0 <= now-self.imu_stamp < .5
            if fresh and self.position is not None and self.velocity is not None:
                xy, goal = np.asarray(self.position)[::-1], np.asarray(self.intent['goal'])
                yaw = math.pi/2-(self.yaw-self.heading)
                direction = goal-xy
                yaw_target = math.atan2(direction[1], direction[0])
                path = np.array([[*xy, yaw_target], [*goal, yaw_target]])
                desired, _, tracking = guidance(path, [*xy,yaw], 0, self.intent['speed'], self.motion_cfg)
                c, s = math.cos(yaw), math.sin(yaw)
                measured[:2] = np.array([[c,s],[-s,c]])@np.asarray(self.velocity)[::-1]
                measured[:2] = self.drift.velocity_update(measured, yaw, self.gps_stamp, 'gps_enu')
                source = self.gps_stamp
                neutral, limit = False, self.cfg.get('motion_overrides', {}).get('gps_maximum_force_per_thruster_n', 5.)
        elif mode == 'path' and not self.halted and self.pose is not None and self.plan is not None:
            stsmc_in_zone = self.stsmc is not None and self.stsmc.active_for(
                [*self.pose['xy'], self.pose['yaw']], self.intent.get('quay_entrance'))
            path_motion = motion_limits(self.motion_cfg, self.intent.get('recovery_active', False))
            speed, speed_audit = approach_speed(self.intent['speed'], self.pose['xy'],
                self.intent.get('quay_entrance'), self.motion_cfg, self.intent.get('stop_pose'))
            if stsmc_in_zone:
                desired, self.index, tracking = self.stsmc.reference(self.plan,
                    [*self.pose['xy'], self.pose['yaw']], self.index, speed, path_motion,
                    self.intent.get('quay_entrance'), now)
            else:
                desired, self.index, tracking = guidance(self.plan,
                    [*self.pose['xy'], self.pose['yaw']], self.index, speed, path_motion)
            if speed_audit is not None:
                tracking.update({k: v for k, v in speed_audit.items() if k not in tracking})
            measured[:2] = (self.pose['velocity'] if stsmc_in_zone else
                self.drift.velocity_update(self.pose['velocity'], self.pose['yaw'], self.pose['stamp'], 'slam_map'))
            source = self.pose['stamp']
            if self.reference is not None and not stsmc_in_zone:
                desired, drift = self.drift.correct(desired, [*self.pose['xy'], self.pose['yaw']],
                    self.plan, self.reference, self.intent.get('recovery_active', False), self.motion_cfg,
                    path_index=self.index)
                tracking.update(drift)
            neutral = False
        if self.visual_pause(mode, now):
            desired[:] = 0.
            neutral = True
        if mode == 'path':
            tracking.update(visual_tracking_pause=self.paused_for_vo_loss,
                            vo_loss_ignored_near_quay=self.vo_loss_ignored_near_quay)
        bias = self.drift.feedforward(imu_enu_yaw)
        if neutral and hasattr(self.drift, 'previous_request'):
            self.drift.previous_request = np.zeros(2)
        self.drive.fixed_azimuth_active = (mode == 'path' and
            self.motion_cfg.get('allocation_mode') == 'fixed_diagonal')
        stsmc_active = stsmc_in_zone and not neutral
        if stsmc_active:
            pwm, angles, audit = self.stsmc.step(self.drive, desired, measured,
                self.pose['yaw'], self.angles, now, limit, bias)
        else:
            if self.stsmc is not None:
                self.stsmc.reset()
            pwm, angles, audit = self.drive.step(desired, measured, self.angles, now, limit, neutral, bias)
        if not neutral and not stsmc_active:
            self.drift.observe_correction(audit['delivered_wrench'], imu_enu_yaw, source, mode,
                steady=abs(self.rate)<.04 and np.linalg.norm(desired[:2]-measured[:2])<.12 and abs(desired[1])<.05)
        self.commanded_angles = angles
        self.publish(pwm)
        ended = time.monotonic()
        row = dict(kind='command', pid=os.getpid(), stamp_s=now, wall=ended,
            wall_gap_s=None if self.last_publish is None else ended-self.last_publish,
            compute_s=ended-began, clock_read_s=clock_read_s, phase=self.intent.get('phase'), mode=mode, pwm=pwm,
            goal_epoch=self.intent.get('goal_epoch'), reference_epoch=self.reference_epoch,
            path_generation=self.intent.get('path_generation'), path_index=self.index,
            callback_max_s=dict(self.callback_max_s), prior_log_write_s=self.last_log_s,
            prior_telemetry_publish_s=self.last_telemetry_s,
            corrective_force_enu_n=self.drift.correction_enu.tolist(),
            corrective_force_observations=dict(self.drift.force_observations),
            measured_servo_rad=self.angles, commanded_servo_rad=angles,
            pose=self.pose, pose_covariance_diagonal=self.pose_covariance_diagonal,
            pose_age_s=None if self.pose is None else now-self.pose['stamp'],
            vo_lost=self.vo_lost, vo_source_stamp_s=self.vo_stamp,
            vo_source_age_s=None if self.vo_stamp is None else now-self.vo_stamp,
            imu_age_s=now-self.imu_stamp, tracking=tracking, **audit)
        self.last_publish = ended
        log_start = time.monotonic()
        self.log.write(json.dumps(row)+'\n')
        self.last_log_s = time.monotonic()-log_start
        telemetry_start = time.monotonic()
        self.telemetry.publish(String(data=json.dumps(row)))
        self.last_telemetry_s = time.monotonic()-telemetry_start
        self.callback_max_s.clear()


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args();cfg=json.loads((args.output/'docking.json').read_text())
    rclpy.init(args=['--ros-args','-p','use_sim_time:=true','-r','__node:=vessel_free_motion_drive',
        '-r','/selene/approach/stop:=/selene/free_motion/drive_stop'],signal_handler_options=SignalHandlerOptions.NO)
    node=FreeDrive(args.output,cfg)
    def stop(*_): raise KeyboardInterrupt()
    signal.signal(signal.SIGINT,stop);signal.signal(signal.SIGTERM,stop)
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.publish([1500.]*4)
        node.log.write(json.dumps(dict(kind='shutdown',pwm=[1500.]*4))+'\n')
        node.log.close();node.destroy_node();rclpy.try_shutdown()


if __name__ == '__main__':main()
