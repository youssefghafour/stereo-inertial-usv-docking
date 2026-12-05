#!/usr/bin/env python3
"""Explicit ideal-localisation adapter; the ONLY new reader of Stonefish pose.

Replace this node with localization publishing /localization/odometry, /map and
map -> base_link. The controller does not depend on the source of that interface.
This is NOT a SLAM implementation or a SLAM accuracy test.
"""
import json
import math
import os

import numpy as np
from scipy.spatial.transform import Rotation
from geometry_msgs.msg import TransformStamped
from nav_msgs.msg import Odometry, OccupancyGrid
from rclpy.node import Node
from rclpy.parameter import Parameter
from rclpy.qos import QoSProfile, DurabilityPolicy, ReliabilityPolicy, qos_profile_sensor_data
from std_msgs.msg import Float64MultiArray
from tf2_ros import TransformBroadcaster
from visualization_msgs.msg import Marker

from mapped_berth_geometry import ROOT, LABEL, load_map, CollisionMap
from vessel_dataset import atomic_json


NED_TO_ENU = np.array([[0, 1, 0], [1, 0, 0], [0, 0, -1]])
FRD_TO_FLU = np.diag([1, -1, -1])


class MockSlamProvider(Node):
    def __init__(self, output, cfg, pc):
        super().__init__('mock_slam_provider', parameter_overrides=[Parameter('use_sim_time', value=True)])
        self.output, self.cfg = output, cfg
        self.publisher = self.create_publisher(Odometry, cfg['localization_topic'], 20)
        self.map_pub = self.create_publisher(OccupancyGrid, cfg['map_topic'],
            QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL, reliability=ReliabilityPolicy.RELIABLE))
        self.tf = TransformBroadcaster(self)
        meta, grid = load_map()
        self.collision_map = CollisionMap(meta, grid, cfg, pc)
        self.map = OccupancyGrid()
        self.map.header.frame_id = cfg['map_frame']
        self.map.info.resolution = meta['resolution']
        self.map.info.height, self.map.info.width = grid.shape
        self.map.info.origin.position.x, self.map.info.origin.position.y = meta['origin'][:2]
        self.map.info.origin.orientation.w = 1.0
        self.map.data = grid.reshape(-1).tolist()
        self.map_pub.publish(self.map)
        # Transient-local durability supplies this static map to late joiners.
        # Repeated 1.4-million-cell publications would needlessly load stereo.
        self.create_subscription(Odometry, '/sensors/odometry', self.receive_truth, qos_profile_sensor_data)
        self.create_subscription(Marker, '/selene/inspection/pier_contact', self.contact, 10)
        self.create_subscription(Float64MultiArray, '/thruster_setpoints', self.pwm_received, 10)
        self.file = open(output/'mock_provider_samples.jsonl', 'x', buffering=1)
        self.previous = self.last = None
        self.path = []
        self.travel = self.powered_travel = 0.0
        self.contacts = self.overlaps = self.samples = 0
        self.actual_pwm = [1500.]*4
        self.last_record = self.last_summary = self.neutral_since = None
        self.first_non_neutral = None
        self.get_logger().warning(LABEL+' Covariance is configured ideal uncertainty, not measured accuracy.')

    def publish_map(self):
        self.map.header.stamp = self.get_clock().now().to_msg()
        self.map_pub.publish(self.map)

    def pwm_received(self, msg):
        self.actual_pwm = list(msg.data)
        now = self.get_clock().now().nanoseconds*1e-9
        if now <= 0:
            # PWM can arrive before the first /clock. Do not start an interval
            # at zero and later subtract it from epoch-based simulation time.
            self.neutral_since = None
            return
        if self.neutral_since is not None and now < self.neutral_since:
            self.neutral_since = None
        if self.actual_pwm == [1500.]*4:
            if self.neutral_since is None:
                self.neutral_since = now
        else:
            self.neutral_since = None
            if self.first_non_neutral is None:
                self.first_non_neutral = dict(stamp_s=now, pwm=self.actual_pwm)
        self.file.write(json.dumps(dict(kind='guarded_pwm', stamp_s=now, pwm=self.actual_pwm))+'\n')

    def contact(self, msg):
        self.contacts += 1
        self.file.write(json.dumps(dict(kind='contact', count=self.contacts))+'\n')
        self.persist()

    def receive_truth(self, msg):
        if msg.header.frame_id != 'world_ned':
            raise ValueError('Unexpected Stonefish pose frame')
        p, q = msg.pose.pose.position, msg.pose.pose.orientation
        values = [p.x, p.y, p.z, q.x, q.y, q.z, q.w]
        if not all(math.isfinite(v) for v in values) or abs(np.linalg.norm(values[3:])-1) > .01:
            return  # Never publish fabricated/freshened localization.
        position = NED_TO_ENU@values[:3]
        matrix = NED_TO_ENU@Rotation.from_quat(values[3:]).as_matrix()@FRD_TO_FLU
        quaternion = Rotation.from_matrix(matrix).as_quat()
        angle = math.atan2(matrix[1, 0], matrix[0, 0])
        result = Odometry()
        result.header.stamp = msg.header.stamp
        result.header.frame_id, result.child_frame_id = self.cfg['map_frame'], self.cfg['base_frame']
        result.pose.pose.position.x, result.pose.pose.position.y, result.pose.pose.position.z = map(float, position)
        result.pose.pose.orientation.x, result.pose.pose.orientation.y, result.pose.pose.orientation.z, result.pose.pose.orientation.w = map(float, quaternion)
        # Verified in Stonefish Odometry::InternalUpdate: twist is sensor/body FRD.
        for source, target in ((msg.twist.twist.linear, result.twist.twist.linear),
                               (msg.twist.twist.angular, result.twist.twist.angular)):
            target.x, target.y, target.z = source.x, -source.y, -source.z
        for i in (0, 7, 14):
            result.pose.covariance[i] = self.cfg['ideal_position_variance_m2']
            result.twist.covariance[i] = self.cfg['ideal_position_variance_m2']
        for i in (21, 28, 35):
            result.pose.covariance[i] = self.cfg['ideal_angle_variance_rad2']
            result.twist.covariance[i] = self.cfg['ideal_angle_variance_rad2']
        self.publisher.publish(result)
        transform = TransformStamped()
        transform.header, transform.child_frame_id = result.header, result.child_frame_id
        transform.transform.translation.x, transform.transform.translation.y, transform.transform.translation.z = map(float, position)
        transform.transform.rotation = result.pose.pose.orientation
        self.tf.sendTransform(transform)
        t = msg.header.stamp.sec+msg.header.stamp.nanosec*1e-9
        pose = [float(position[0]), float(position[1]), angle]
        if self.previous is not None and t > self.previous[0]:
            distance = math.dist(pose[:2], self.previous[1][:2])
            self.travel += distance
            if any(v != 1500 for v in self.actual_pwm):
                self.powered_travel += distance
        self.previous = (t, pose)
        speed = math.hypot(result.twist.twist.linear.x, result.twist.twist.linear.y)
        self.last = dict(stamp_s=t, pose=pose, speed_mps=speed)
        if self.last_record is None or t-self.last_record >= .1:
            self.last_record = t
            self.samples += 1
            # Contact monitor plus conservative full hull/map overlap evidence.
            clearance = self.collision_map.clearance(np.array([pose]), np.empty((0, 2)))
            self.overlaps += int(clearance <= 0)
            self.path.append(pose)
            self.file.write(json.dumps(dict(kind='ideal_localization', **self.last,
                static_clearance_m=clearance, powered=any(v != 1500 for v in self.actual_pwm)))+'\n')
        if self.last_summary is None or t-self.last_summary >= 1:
            self.last_summary = t
            self.persist()

    def persist(self):
        self.file.flush()
        os.fsync(self.file.fileno())
        now = self.get_clock().now().nanoseconds*1e-9
        atomic_json(self.output/'mock_provider_summary.json', dict(label=LABEL,
            total_travel_m=self.travel, powered_travel_m=self.powered_travel,
            contacts=self.contacts, conservative_overlap_samples=self.overlaps,
            collision=bool(self.contacts or self.overlaps) if self.samples else None,
            samples=self.samples, final_pose=self.last, first_non_neutral=self.first_non_neutral,
            final_pwm=self.actual_pwm, neutral_duration_s=max(0, now-self.neutral_since) if self.neutral_since is not None else 0,
            covariance_note='Small configured ideal covariance; not a SLAM accuracy measurement'))
