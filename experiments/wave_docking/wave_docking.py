#!/usr/bin/env python3
"""Isolated wave controller. Calm SemanticDocking source remains unchanged."""
import argparse
import copy
import json
import math
from pathlib import Path
import signal
import sys
import time
from collections import deque

ROOT = Path(__file__).resolve().parents[2]
BASELINE = Path(__file__).resolve().parent/'baseline'
sys.path.insert(0, str(BASELINE/'tools'))
sys.path.insert(1, str(ROOT/'tools'))

import numpy as np
import cv2
import rclpy
from rclpy.executors import MultiThreadedExecutor
from rclpy.callback_groups import MutuallyExclusiveCallbackGroup
from rclpy.clock import Clock, ClockType
from rclpy.signals import SignalHandlerOptions
from scipy.spatial.transform import Rotation
from geometry_msgs.msg import PoseStamped
from nav_msgs.msg import Path as RosPath
from nav_msgs.msg import Odometry
from rtabmap_msgs.msg import MapData
from std_msgs.msg import String

import semantic_slam_docking as calm
from continuous_mock_approach import Evidence, stamp
from mapped_reverse_control import signed_pursuit
from post_pair_progress import progress_speed
from post_pair_progress import outside_distance
from full_mock_docking_geometry import goal_metrics
from incremental_mock_mapping import plan_local
from wave_control import WaveDrive, PlanarMotion, imu_planar_yaw_rate, line_lookahead
from decoupled_stereo import LatestWorker
from wave_command_timing import (PublishedObservedMap, GraphPublishedMap, TimedRLock, TimingTrace,
                                 AdvancingControl)
from wave_report_process import ReportProcess, ProcessMapWriter, report_snapshot
from vessel_wave_pose import capture_pose, height_audit
from vessel_graph_map import transform


class WaveDocking(calm.SemanticDocking):
    def __init__(self, output, model, cfg, evidence):
        super().__init__(output, model, cfg, evidence)
        self.wave_cfg = cfg['wave_control']
        self.lock = TimedRLock()
        self.graph_reprojection = bool(cfg.get('graph_reprojection', False))
        self.odom_capture_history = deque(maxlen=6000)
        self.graph_nodes = {}
        self.graph_poses = {}
        self.graph_source = -math.inf
        self.local_map = self.new_observed_map()
        if self.graph_reprojection:
            self.create_subscription(Odometry, '/selene/slam/odom', self.capture_odometry, 100)
            self.create_subscription(MapData, '/selene/slam/mapData', self.graph_update, 10)
        self.progress_drive = WaveDrive(ROOT/'data/vehicle_assets/drones/selene.scn', cfg, self.wave_cfg)
        self.gps_motion = PlanarMotion(self.wave_cfg['velocity_filter_tau_s'])
        self.slam_motion = PlanarMotion(self.wave_cfg['velocity_filter_tau_s'])
        self.gps_line_start = None
        self.last_wave_log = -math.inf
        self.closing = False
        self.timing = TimingTrace(output/'command_timing.jsonl')
        self.last_command_mono = None
        self.command_sequence = 0
        self.clock_gate = AdvancingControl()
        self.report_process = ReportProcess(output)
        self.writer.close()  # Retire the idle inherited plotting thread.
        self.writer = ProcessMapWriter(self.report_process, self.png_error)
        for publisher in (self.map_pub, self.entry_map_pub, self.text_pub):
            self.destroy_publisher(publisher)
        self.report_worker = LatestWorker('wave_reporting', self.report_job, self.worker_error)
        # The guard runs in wall time; do not schedule command production at
        # 4 wall Hz simply because simulation is configured to run at 0.1x.
        # PID integration and sensor ages continue to use ROS/source time.
        for timer in list(self.timers):
            if timer.callback == self.tick:
                self.destroy_timer(timer)
        self.command_group = MutuallyExclusiveCallbackGroup()
        self.command_clock = Clock(clock_type=ClockType.STEADY_TIME)
        period = float(self.wave_cfg.get('command_wall_period_s', .05))
        if not 0 < period <= .05:
            raise ValueError('Invalid command wall period')
        self.command_period_s = period
        self.last_callback_mono = None
        self.command_timer = self.create_timer(period, self.command_tick,
            callback_group=self.command_group, clock=self.command_clock)
        self.create_subscription(String, '/selene/control/status', self.guard_status, 10)
        self.evidence.write('wave_command_timer', clock='STEADY_TIME', period_s=period,
            pid_time='ROS', watchdog_wall_timeout_s=.5,
            paused_ros_clock_refreshes_watchdog=False)

    def set_goal(self, goal, leg):
        if leg == 'predock':
            # A coarse entrance estimate must not veto a valid route to the
            # observation/alignment pose. Entry is planned after refinement.
            goal = self.landmarks.target()['predock_pose']
        super().set_goal(goal, leg)

    def transition(self, phase, now):
        super().transition(phase, now)
        if phase == 'ENTRY_MAPPING':
            # Retire the completed approach and invalidate in-flight plans.
            # This is the existing entry-observation pause, not a new abort.
            with self.lock:
                self.entry_map = self.new_observed_map()
                self.entry_map.activate(now)
                if self.graph_reprojection:
                    self.entry_map.graph(self.graph_source, self.graph_nodes, self.graph_poses)
                self.goal_epoch += 1
                self.path = None
                self.path_index = self.segment_index = 0
                self.path_goal_epoch = -1

    def new_observed_map(self):
        if self.graph_reprojection:
            return GraphPublishedMap(self.cfg, self.wave_cfg,
                lambda kind, **fields: self.evidence.write(kind, **fields))
        return PublishedObservedMap(self.cfg, self.wave_cfg)

    @staticmethod
    def pose_fields(pose, source):
        p, q = pose.position, pose.orientation
        return dict(stamp_s=source, position=[p.x, p.y, p.z],
                    quaternion=[q.x, q.y, q.z, q.w])

    def capture_odometry(self, msg):
        source = stamp(msg)
        with self.lock:
            if not self.odom_capture_history or source > self.odom_capture_history[-1]['stamp_s']:
                self.odom_capture_history.append(self.pose_fields(msg.pose.pose, source))

    def graph_update(self, msg):
        source = stamp(msg)
        nodes = {node.id: (node.stamp, transform(self.pose_fields(node.pose, node.stamp)))
                 for node in msg.nodes}
        poses = {k: transform(self.pose_fields(pose, source))
                 for k, pose in zip(msg.graph.poses_id, msg.graph.poses)}
        with self.lock:
            if source < self.graph_source:
                return
            self.graph_source = source
            self.graph_nodes.update(nodes)
            self.graph_poses = poses
            maps = [self.local_map, self.entry_map]
        for grid in maps:
            if grid is not None:
                grid.graph(source, nodes, poses)

    def metric(self, msg):
        source = stamp(msg.rgb)
        if not self.active or source <= max(self.last_metric_source, self.trigger['stamp_s']):
            return
        if abs(stamp(msg.depth)-source) > .001 or msg.depth.encoding != '32FC1':
            self.evidence.write('metric_rejected', reason='incoherent_metric_source', source=source)
            return
        with self.lock:
            history = list(self.poses)
            odometry = list(self.odom_capture_history)
        pose, audit = capture_pose(history, source, self.mc['pose_alignment_tolerance_s'])
        if pose is None:
            self.evidence.write('metric_rejected', **audit)
            return
        odom_pose = None
        if self.graph_reprojection:
            odom_pose, odom_audit = capture_pose(odometry, source, self.mc['pose_alignment_tolerance_s'])
            if odom_pose is None:
                self.evidence.write('metric_rejected', stream='raw_odometry', **odom_audit)
                return
        self.last_metric_source = source
        self.depth_worker.submit(dict(message=msg, source=source, pose=pose, odom_pose=odom_pose,
                                      queued=time.monotonic()))

    def depth_job(self, job):
        # Reuse the calm metric conversion and filters without changing model,
        # stereo or capture-time pose semantics. Only persistent map promotion
        # differs. Raw current points remain available to target/entry workers.
        start = time.monotonic()
        msg, source = job['message'], job['source']
        age = self.now()-source
        if not 0 <= age <= self.ac['perception_max_age_s']:
            self.evidence.write('discard_stale_depth', source_stamp_s=source, source_age_s=age)
            return
        rgb, depth, k, good, points, camera = calm.metric_observation(
            self.bridge.imgmsg_to_cv2(msg.rgb, 'bgr8'),
            self.bridge.imgmsg_to_cv2(msg.depth, '32FC1'),
            np.array(msg.rgb_camera_info.k).reshape(3, 3), job['pose'], self.pc)
        heights = height_audit(depth, k, calm.CAMERA, job['pose'], good, self.pc)
        map_start = time.monotonic()
        if self.graph_reprojection:
            self.local_map.integrate_observation(camera, points, source, job['pose'], job['odom_pose'])
        else:
            self.local_map.integrate(camera[:2], points[:, :2], source)
        snapshot = self.local_map.snapshot()
        confirmation = copy.deepcopy(self.local_map.confirmation_audit)
        data = calm.freeze(dict(source=source, pose=job['pose'], left=rgb, k=k,
            camera=camera, points=points[:, :2], points_3d=points, odom_pose=job['odom_pose'],
            depth=depth, good=good, snapshot=snapshot,
            rgb_stamp=source, depth_stamp=source, pose_capture_stamp=job['pose']['stamp_s'],
            stereo_received_mono=job['queued'], depth_completed_mono=time.monotonic()))
        self.timing.record('map_update', source_stamp_s=source,
            duration_s=time.monotonic()-map_start, generation=snapshot['generation'])
        with self.lock:
            self.latest_depth = data
        # Save every measured endpoint set for an exact future map replay.
        # This closes test7's evidence gap (semantic images were only periodic).
        folder = self.output/'map_observations'
        folder.mkdir(exist_ok=True)
        np.savez_compressed(folder/f'source_{round(source*1e9)}.npz',
            source_stamp=source, pose_stamp=job['pose']['stamp_s'], camera=camera,
            map_points=points, pose_position=job['pose']['position'],
            pose_quaternion=job['pose']['quaternion'],
            pose_bracket_stamps=job['pose']['capture_interpolation']['pose_bracket_stamps_s'],
            odom_position=job['odom_pose']['position'] if job['odom_pose'] else [],
            odom_quaternion=job['odom_pose']['quaternion'] if job['odom_pose'] else [])
        self.pairs += 1
        self.rates.receive('fresh_pairs', source, self.now(), time.monotonic())
        self.evidence.write('semantic_map_update', source_stamp_s=source, source_age_s=age,
            generation=snapshot['generation'], points=len(points), processing_s=time.monotonic()-start,
            pose_source='RTAB-Map Stereo/IMU', water_marked_free=False,
            map_confirmation=confirmation, height_filter=heights,
            pose_interpolation=job['pose']['capture_interpolation'])
        self.on_depth_snapshot(data)
        if source-self.last_detection_submit >= self.cfg['detection_period_s']:
            self.last_detection_submit = source
            self.schedule_association(data)

    def on_depth_snapshot(self, data):
        with self.lock:
            entry = self.entry_map
            previous_points = self.entry_points
        if entry is None or data['source'] <= entry.activation_stamp:
            return
        changed = (entry.integrate_observation(data['camera'], data['points_3d'], data['source'],
                                              data['pose'], data['odom_pose']) if self.graph_reprojection
                   else entry.integrate(data['camera'][:2], data['points'], data['source']))
        if changed:
            if self.graph_reprojection:
                points = entry.historical_supported_points
            else:
                points = np.unique(np.round(np.vstack((previous_points,
                    entry.last_supported_points))/.05), axis=0)*.05
            with self.lock:
                if self.entry_map is not entry:
                    return  # A completed old-entry job cannot replace a new map.
                self.entry_observations += 1
                self.entry_points = points
                self.evidence.write('entry_map_update', phase=self.phase,
                    source_stamp_s=data['source'], generation=self.entry_map.generation,
                    observed_area_m2=self.entry_map.statistics()['observed_area_m2'],
                    map_confirmation=copy.deepcopy(self.entry_map.confirmation_audit))

    def schedule_plan(self, now):
        if self.phase in ('ENTRY_MAPPING', 'ENTRANCE_GEOMETRY_REFINEMENT'):
            return  # Geometry owns this stage; no old approach-route jobs.
        super().schedule_plan(now)

    def planning_job(self, job):
        if job['kind'] != 'path' or job['leg'] != 'predock':
            return super().planning_job(job)
        began = time.monotonic()
        plan = plan_local(job['start'], job['goal'], job['snapshot'], self.pc,
                          self.mc, job['planner_cfg'])
        accepted = False
        with self.lock:
            self.replan_completions += 1
            if (plan is not None and job['request'] > self.last_plan_committed
                    and job['epoch'] == self.goal_epoch
                    and (not self.reverse_completed or plan['reverse_distance_m'] <= 1e-9)
                    and job['target']['berth_id'] == self.landmarks.locked_id
                    and not self.done and self.phase in ('COARSE_PRE_DOCK_PLANNING', 'PRE_DOCK_ALIGNMENT')):
                self.path_generation += 1
                self.last_plan_committed = job['request']
                self.path = plan
                self.path_goal_epoch = job['epoch']
                self.path_index = self.segment_index = 0
                self.accepted_plans += 1
                self.direction_sequences.append(plan['direction_sequence'])
                accepted = True
        self.evidence.write('replan', phase=self.phase, requested_phase=job['phase'],
            route_leg=job['leg'], request=job['request'], goal_epoch=job['epoch'],
            source_stamp_s=job['pose_stamp'], map_generation=job['snapshot']['generation'],
            accepted=accepted, plan=plan, duration_s=time.monotonic()-began,
            reason=None if plan else 'existing_full_hull_kinematic_planner_found_no_feasible_candidate',
            planning_scope='current_pose_to_predock_only; entry awaits close-range refinement')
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

    def imu(self, msg):
        with self.lock:
            self.update_imu(msg)

    def update_imu(self, msg):
        before = self.imu_stamp
        super().imu(msg)
        if self.imu_stamp <= before:
            return
        q, w = msg.orientation, msg.angular_velocity
        ccw_rate = imu_planar_yaw_rate([q.x, q.y, q.z, q.w], [w.x, w.y, w.z])
        # Existing tracker expects native NED rate and negates it once.
        self.yaw_rate = -ccw_rate
        self.progress_drive.observe_imu(ccw_rate, self.imu_stamp)

    def localisation(self, msg):
        with self.lock:
            super().localisation(msg)
            q, v = msg.pose.pose.orientation, msg.twist.twist.linear
            # Odometry twist is body FLU; map velocity is gravity-horizontal.
            world_velocity = Rotation.from_quat([q.x, q.y, q.z, q.w]).apply([v.x, v.y, v.z])
            self.slam_motion.update(world_velocity[:2], stamp(msg), 'slam:'+msg.header.frame_id)

    def gps(self, msg):
        with self.lock:
            super().gps(msg)

    def stop(self, request, response):
        with self.lock:
            return super().stop(request, response)

    def gps_car_like(self):
        now = self.now()
        if self.start_stamp is not None and now-self.start_stamp < self.cfg.get('departure_settle_s', 0.):
            self.publish([1500.]*4)
            return
        fresh = 0 <= now-self.gps_stamp < .5 and 0 <= now-self.imu_stamp < .5
        if self.halted or not fresh or self.position is None or self.velocity is None:
            self.publish([1500.]*4)
            return
        # Site coordinates are N/E-like (clockwise heading); swap to CCW E/N.
        position = np.asarray(self.position)[::-1]
        goal = np.asarray(self.goal)[::-1]
        velocity = np.asarray(self.velocity)[::-1]
        yaw = math.pi/2 - (self.yaw-self.heading)
        if self.gps_line_start is None:
            self.gps_line_start = position.copy()
        self.gps_motion.update(velocity, self.gps_stamp, 'gps_site_enu')
        look = line_lookahead(self.gps_line_start, goal, position, yaw, self.wave_cfg['gps_lookahead_m'])
        self.progress_drive.guidance(self.gps_motion.body(yaw), look, 'gps')
        speed = float(velocity @ [math.cos(yaw), math.sin(yaw)])
        demand, limit = progress_speed(math.dist(self.position, self.cfg['coarse_region_site_xy']),
                                      1, self.cfg, self.ac, self.rc, gps=True)
        pwm, self.command_speed_mps, self.command_yaw_rate = self.progress_drive.step(
            demand, speed, 0., -self.yaw_rate, now, limit)
        self.command_speed_estimate = speed
        self.publish(pwm)

    def track(self, now):
        with self.lock:
            if self.phase in ('ENTRY_MAPPING', 'ENTRANCE_GEOMETRY_REFINEMENT', 'INTERNAL_ENTRY_PLANNING'):
                self.publish([1500.]*4)
                return
            if self.phase == 'PRE_DOCK_ALIGNMENT' and self.pose is not None:
                target = self.landmarks.target()
                if outside_distance(self.pose, target['coarse_gap']) <= self.cfg['predock_standoff_m']:
                    # Preserve the inherited moving-waypoint arrival rule;
                    # do not invent tighter position/heading acceptance gates.
                    self.predock_arrival = dict(stamp_s=now, pose=copy.deepcopy(self.pose),
                        metrics=goal_metrics(self.pose, target['predock_pose']), neutral_hold_s=0.,
                        transition_rule='existing standoff-plane crossing; pause for entry mapping')
                    self.evidence.write('predock_arrival', **self.predock_arrival)
                    self.transition('ENTRY_MAPPING', now)
                    self.publish([1500.]*4)
                    return
            if self.pose is not None and self.path is not None:
                segment = self.path['segments'][self.segment_index]
                values = signed_pursuit(self.path['path'], np.array([*self.pose['position'][:2], self.pose['yaw']]),
                    self.path_index, segment, self.ac['lookahead_m'], self.pc['path_step_m'],
                    self.cfg['controller_curvature_per_m'])
                self.progress_drive.guidance(self.slam_motion.body(self.pose['yaw']),
                                             values['lookahead_local'], 'slam')
            # Keep guidance and inherited tracking on the same path/pose
            # snapshot; the planner commits under this same reentrant lock.
            # Reuse existing reverse gear stops, entry and HOLD logic.
            super().track(now)

    def tick(self):
        super().tick()
        now = self.now()
        if now-self.last_wave_log >= .2:
            self.last_wave_log = now
            self.evidence.write('wave_control', stamp_s=now, phase=self.phase,
                                **self.progress_drive.telemetry)

    def command_tick(self):
        began = time.monotonic()
        gap = None if self.last_callback_mono is None else began-self.last_callback_mono
        self.last_callback_mono = began
        with self.lock:
            acquired = time.monotonic()
            now = self.now()
            ran = not self.closing and self.clock_gate.ready(now)
            if ran:
                self.tick()  # Recompute from the latest state; never resend saved PWM.
        self.timing.record('command_callback', source_ros_s=now, computed=ran,
            callback_gap_s=gap,
            interval_overrun_s=None if gap is None else max(0., gap-self.command_period_s),
            lock_wait_s=acquired-began, computation_s=time.monotonic()-acquired,
            duration_s=time.monotonic()-began)

    def publish(self, pwm):
        began = time.monotonic()
        super().publish(pwm)  # Existing finite bounds, neutral and stop behavior.
        if hasattr(self, 'timing'):
            done = time.monotonic()
            self.command_sequence += 1
            self.timing.record('command_publish', sequence=self.command_sequence,
                source_ros_s=self.now(), publish_duration_s=done-began,
                wall_gap_s=None if self.last_command_mono is None else done-self.last_command_mono,
                pose_stamp_s=self.pose['stamp_s'] if self.pose else None,
                imu_stamp_s=self.imu_stamp, gps_stamp_s=self.gps_stamp,
                path_generation=self.path_generation, phase=self.phase, pwm=list(pwm))
            self.last_command_mono = done

    def guard_status(self, msg):
        value = json.loads(msg.data)
        # Guard status carries its own monotonic stamp: callback latency and
        # guard receive age can be separated from controller emit timestamps.
        self.timing.record('guard_status', status=value,
            callback_delay_s=time.monotonic()-value['wall'])

    def save_progress(self, now):
        if not hasattr(self, 'report_process'):
            return super().save_progress(now)
        if self.closing:
            return self.report_job(now)
        self.report_worker.submit(now)

    def report_job(self, now):
        began = time.monotonic()
        payload = report_snapshot(self, now)
        self.evidence.write('map_growth', stamp_s=now, **payload['full']['accumulated_map'])
        if payload['full']['entry_map']:
            self.evidence.write('entry_map_growth', phase=payload['full']['phase'], stamp_s=now,
                **payload['full']['entry_map'])
        if 'bow_gap_m' in payload:
            self.evidence.write('bow_wall_measurement', stamp_s=now, phase=payload['full']['phase'],
                bow_gap_m=payload['bow_gap_m'], desired_gap_m=self.cfg['desired_final_bow_gap_m'],
                source='SLAM pose and observed rear-wall map geometry')
        snapshot_ready = time.monotonic()
        self.report_process.send(payload)
        self.timing.record('report_handoff', duration_s=time.monotonic()-began,
            snapshot_s=snapshot_ready-began, ipc_wait_s=time.monotonic()-snapshot_ready,
            reporter_pid=self.report_process.process.pid,
            locks=self.lock.drain(), trace_rows_dropped=self.timing.dropped)
        self.timing.flush()

    def close(self):
        self.command_timer.cancel()
        with self.lock:
            self.closing = self.done = True
            self.publish([1500.]*4)
        self.report_worker.close()
        try:
            super().close()
        finally:
            if self.graph_reprojection:
                self.local_map.close()
                if self.entry_map is not None:
                    self.entry_map.close()
            self.report_process.close()
            self.timing.record('shutdown', locks=self.lock.drain(), trace_rows_dropped=self.timing.dropped)
            self.timing.flush()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--evaluator', action='store_true')
    args = parser.parse_args()
    if args.evaluator:
        return calm.main()  # Unchanged separate, publisher-free truth evaluator.
    import torch
    from post_pair_docking import PostDetector
    torch.set_num_threads(2)
    cv2.setNumThreads(1)
    cfg = json.loads((args.output/'docking.json').read_text())
    model = PostDetector(cfg['detector_weights'])
    model.predict(np.zeros((480,640,3), np.uint8), imgsz=640, device='cpu', verbose=False)
    rclpy.init(args=['--ros-args', '-r', '/map:=/selene/navigation/observed_map',
        '-r', '/selene/mock_slam/activate:=/selene/navigation/activate',
        '-r', '/selene/mock_slam/landmarks:=/selene/navigation/landmarks',
        '-r', '/selene/mock_slam/path:=/selene/navigation/path',
        '-r', '/selene/mock_slam/entry_submap:=/selene/navigation/entry_submap'],
        signal_handler_options=SignalHandlerOptions.NO)
    evidence = Evidence(args.output)
    node = WaveDocking(args.output, model, cfg, evidence)
    (args.output/'CONTROLLER_READY').write_text('Post detector warm; wave-only GPS/SLAM control ready\n')
    executor = MultiThreadedExecutor(num_threads=3)
    executor.add_node(node)
    def interrupt(*_):
        raise KeyboardInterrupt()
    signal.signal(signal.SIGINT, interrupt)
    signal.signal(signal.SIGTERM, interrupt)
    try:
        while rclpy.ok() and not node.done:
            executor.spin_once(timeout_sec=.05)
    except KeyboardInterrupt:
        node.reason = node.reason or 'MANUAL_OR_RUNNER_SHUTDOWN'
    finally:
        node.close()
        executor.shutdown()
        node.destroy_node()
        evidence.file.close()
        rclpy.try_shutdown()


if __name__ == '__main__':
    main()
