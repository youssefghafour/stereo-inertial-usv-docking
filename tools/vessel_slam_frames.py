#!/usr/bin/env python3
"""Expose existing FRD sensors beneath a FLU base; convert IMU world NED to ENU."""

import copy
import math

from geometry_msgs.msg import TransformStamped
import rclpy
from rclpy.executors import ExternalShutdownException
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from sensor_msgs.msg import Imu
from tf2_ros.static_transform_broadcaster import StaticTransformBroadcaster


def multiply(a, b):
    x, y, z, w = a
    X, Y, Z, W = b
    return (
        w * X + x * W + y * Z - z * Y,
        w * Y - x * Z + y * W + z * X,
        w * Z + x * Y - y * X + z * W,
        w * W - x * X - y * Y - z * Z,
    )


def rpy_quaternion(roll, pitch, yaw):
    q = (0.0, 0.0, math.sin(yaw / 2), math.cos(yaw / 2))
    q = multiply(q, (0.0, math.sin(pitch / 2), 0.0, math.cos(pitch / 2)))
    return multiply(q, (math.sin(roll / 2), 0.0, 0.0, math.cos(roll / 2)))


class SensorFrames(Node):
    def __init__(self):
        super().__init__('vessel_slam_frames')
        baseline = self.declare_parameter('baseline', 0.12).value
        xyz = self.declare_parameter('camera_xyz', [0.596, 0.0, -0.23]).value
        rpy = self.declare_parameter('camera_rpy', [math.pi / 2, 0.0, math.pi / 2]).value
        imu_xyz = self.declare_parameter('imu_xyz', [0.0, 0.0, 0.0]).value
        imu_rpy = self.declare_parameter('imu_rpy', [0.0, 0.0, 0.0]).value
        self.base = self.declare_parameter('base_frame', 'selene/base_link').value
        self.imu_frame = self.declare_parameter('imu_frame', 'selene/imu').value
        left = self.declare_parameter('left_frame', 'selene/StereoLeft').value
        right = self.declare_parameter('right_frame', 'selene/StereoRight').value
        self.broadcaster = StaticTransformBroadcaster(self)
        self.broadcaster.sendTransform(
            [
                self.transform(self.imu_frame, imu_xyz, imu_rpy),
                self.transform(left, [xyz[0], xyz[1] - baseline / 2, xyz[2]], rpy),
                self.transform(right, [xyz[0], xyz[1] + baseline / 2, xyz[2]], rpy),
            ]
        )
        self.pub = self.create_publisher(Imu, '/selene/slam/imu', 100)
        self.create_subscription(Imu, '/sensors/imu', self.imu, qos_profile_sensor_data)

    def transform(self, child, xyz_frd, rpy):
        t = TransformStamped()
        t.header.frame_id = self.base
        t.child_frame_id = child
        # Rx(pi) converts existing forward/right/down coordinates to FLU.
        t.transform.translation.x = float(xyz_frd[0])
        t.transform.translation.y = -float(xyz_frd[1])
        t.transform.translation.z = -float(xyz_frd[2])
        q = multiply((1.0, 0.0, 0.0, 0.0), rpy_quaternion(*rpy))
        t.transform.rotation.x, t.transform.rotation.y = q[:2]
        t.transform.rotation.z, t.transform.rotation.w = q[2:]
        return t

    def imu(self, msg):
        if msg.header.frame_id != self.imu_frame:
            self.get_logger().error(
                'Unexpected IMU frame; refusing conversion', throttle_duration_sec=5.0
            )
            return
        result = copy.deepcopy(msg)
        # World basis [N,E,D] -> [E,N,-D]. Body gyro/accel components and their
        # covariance remain in the original sensor frame, whose TF is explicit.
        q = msg.orientation
        values = multiply((math.sqrt(0.5), math.sqrt(0.5), 0.0, 0.0), (q.x, q.y, q.z, q.w))
        result.orientation.x, result.orientation.y = values[:2]
        result.orientation.z, result.orientation.w = values[2:]
        self.pub.publish(result)


def main():
    rclpy.init()
    node = SensorFrames()
    try:
        rclpy.spin(node)
    except (KeyboardInterrupt, ExternalShutdownException):
        pass
    finally:
        node.destroy_node()
        rclpy.try_shutdown()


if __name__ == '__main__':
    main()
