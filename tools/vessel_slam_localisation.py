#!/usr/bin/env python3
"""Generic navigation pose from RTAB-Map correction and stereo/IMU odometry.

No truth/GPS/map-file input and no TF publication. map->odom belongs to RTAB-Map;
odom->base belongs to robot_localization. The covariance is the EKF covariance
rotated into map, conditional on the current graph correction.
"""

import copy

import numpy as np
import rclpy
from rclpy.node import Node
from rclpy.time import Time
from nav_msgs.msg import Odometry
from scipy.spatial.transform import Rotation
from tf2_ros import Buffer, TransformException, TransformListener


def corrected_pose(message, transform):
    result = copy.deepcopy(message)
    p, q = transform.transform.translation, transform.transform.rotation
    rotation = Rotation.from_quat([q.x, q.y, q.z, q.w])
    p0, q0 = message.pose.pose.position, message.pose.pose.orientation
    xyz = rotation.apply([p0.x, p0.y, p0.z]) + [p.x, p.y, p.z]
    xyzw = (rotation * Rotation.from_quat([q0.x, q0.y, q0.z, q0.w])).as_quat()
    result.header.frame_id = transform.header.frame_id
    result.pose.pose.position.x, result.pose.pose.position.y, result.pose.pose.position.z = map(float, xyz)
    result.pose.pose.orientation.x, result.pose.pose.orientation.y, result.pose.pose.orientation.z, result.pose.pose.orientation.w = map(float, xyzw)
    jacobian = np.zeros((6, 6))
    jacobian[:3, :3] = rotation.as_matrix()
    jacobian[3:, 3:] = rotation.as_matrix()
    result.pose.covariance = (jacobian @ np.array(message.pose.covariance).reshape(6, 6) @ jacobian.T).ravel().tolist()
    # Odometry twist remains expressed in child_frame_id (base_link).
    return result


class Localisation(Node):
    def __init__(self):
        super().__init__('selene_slam_localisation')
        self.buffer = Buffer()
        self.listener = TransformListener(self.buffer, self)
        self.publisher = self.create_publisher(Odometry, '/localization/odometry', 20)
        self.pending = None
        self.last_stamp = -1
        self.last_transform = None
        self.correction_held = False
        self.continue_with_last_map_correction = bool(self.declare_parameter(
            'continue_with_last_map_correction', False).value)
        self.create_subscription(Odometry, '/selene/slam/odom', self.receive, 20)
        self.create_timer(0.01, self.publish)

    def receive(self, message):
        self.pending = message

    def publish(self):
        message = self.pending
        if message is None:
            return
        stamp = Time.from_msg(message.header.stamp)
        if stamp.nanoseconds <= self.last_stamp:
            return
        try:
            transform = self.buffer.lookup_transform('map', message.header.frame_id, stamp)
        except TransformException:
            # Continue only from a previously established map/odom relationship
            # and a NEW EKF sample. Never repeat an old pose with a fresh stamp.
            transform = self.last_transform
            if (not self.continue_with_last_map_correction or transform is None or
                    transform.child_frame_id != message.header.frame_id):
                return
            held = True
        else:
            self.last_transform = copy.deepcopy(transform)
            held = False
        if held != self.correction_held:
            self.get_logger().info(
                'Map correction held; advancing with EKF pose' if held else
                'Timestamped map correction available again')
        self.correction_held = held
        result = corrected_pose(message, transform)
        self.publisher.publish(result)
        self.last_stamp = stamp.nanoseconds


def main():
    rclpy.init()
    node = Localisation()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.try_shutdown()


if __name__ == '__main__':
    main()
