#!/usr/bin/env python3
"""One biased initialization and bounded IMU-controlled turn; no truth/GPS.

Start in the previously validated shore-facing view. Publish /initialpose ONCE
after AMCL is active and VO exists. A small turn toward the quay retains the
buildings in view and exposes the perpendicular quay surface to the scan.
Never reseed using evaluation results.
"""

from collections import deque
import math
import time

from geometry_msgs.msg import PoseWithCovarianceStamped
from lifecycle_msgs.msg import State
from lifecycle_msgs.srv import GetState
from nav_msgs.msg import Odometry
import rclpy
from rclpy.clock import Clock, ClockType
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from sensor_msgs.msg import Imu, JointState
from std_msgs.msg import Float64MultiArray, String
from std_srvs.srv import Empty


def yaw(q):
    return math.atan2(2 * (q.w*q.z + q.x*q.y), 1 - 2 * (q.y*q.y + q.z*q.z))


def wrap(value):
    return math.atan2(math.sin(value), math.cos(value))


class Trial(Node):
    def __init__(self):
        super().__init__('vessel_known_map_trial')
        self.initialization_only = self.declare_parameter('initialization_only', False).value
        self.initial = self.declare_parameter('initial_pose', [8.5, 8.0, math.radians(95)]).value
        self.tp = self.create_publisher(Float64MultiArray, '/selene/manual/thruster_setpoints', 10)
        self.sp = self.create_publisher(JointState, '/selene/manual/servo_setpoints', 10)
        self.phase_pub = self.create_publisher(String, '/selene/localization/trial_phase', 10)
        self.initial_pub = self.create_publisher(PoseWithCovarianceStamped, '/initialpose', 10)
        self.update = self.create_client(Empty, '/request_nomotion_update')
        self.amcl_state = self.create_client(GetState, '/amcl/get_state')
        self.amcl_active = False
        self.state_future = None
        self.last_state_check = 0.0
        self.create_subscription(Imu, '/sensors/imu', self.imu, qos_profile_sensor_data)
        self.create_subscription(Odometry, '/selene/slam/odom', self.odom, 10)
        self.start = self.last_sim = self.start_imu = self.imu_yaw = None
        self.imu_rate, self.imu_wall = 0.0, 0.0
        self.imus = deque(maxlen=2000)
        self.last_advance = time.monotonic()
        self.seeded = self.done = False
        self.phase = ''
        self.last_update = 0.0
        self.update_future = None
        self.create_timer(0.05, self.tick, clock=Clock(clock_type=ClockType.STEADY_TIME))

    def imu(self, msg):
        self.imu_yaw, self.imu_rate = yaw(msg.orientation), msg.angular_velocity.z
        self.imu_wall = time.monotonic()
        self.imus.append((msg.header.stamp.sec + msg.header.stamp.nanosec*1e-9, self.imu_yaw))
        if self.start_imu is None:
            self.start_imu = self.imu_yaw

    def odom(self, msg):
        q = msg.pose.pose.orientation
        if (self.seeded or not self.amcl_active or not self.imus or
                self.initial_pub.get_subscription_count() == 0 or
                max(msg.pose.covariance) >= 9999 or q.x*q.x+q.y*q.y+q.z*q.z+q.w*q.w < 0.5):
            return
        stamp = msg.header.stamp.sec + msg.header.stamp.nanosec*1e-9
        imu_stamp, imu_yaw = min(self.imus, key=lambda entry: abs(entry[0]-stamp))
        if abs(imu_stamp-stamp) > 0.05:
            return
        initial = PoseWithCovarianceStamped()
        initial.header.stamp = msg.header.stamp
        initial.header.frame_id = 'map'
        initial.pose.pose.position.x, initial.pose.pose.position.y = self.initial[:2]
        # NED yaw increases clockwise; ENU yaw increases counter-clockwise.
        angle = self.initial[2] - wrap(imu_yaw-self.start_imu)
        initial.pose.pose.orientation.z = math.sin(angle / 2)
        initial.pose.pose.orientation.w = math.cos(angle / 2)
        initial.pose.covariance[0] = initial.pose.covariance[7] = 0.5**2
        initial.pose.covariance[35] = math.radians(10)**2
        self.initial_pub.publish(initial)
        self.seeded = True
        self.get_logger().info(
            f'ONE initial estimate: x={self.initial[0]:.3f}, y={self.initial[1]:.3f}, '
            f'yaw={math.degrees(angle):.3f} deg; start bias=0.5 m/+5 deg; '
            'AMCL active and visual odometry valid; relative IMU heading only')

    def command(self, force=0.0):
        def pwm(f):
            return 1500.0 if abs(f) < 0.001 else (1520.0 + 9*f if f > 0 else 1480.0 + 9*f)
        self.tp.publish(Float64MultiArray(data=[pwm(force)]*2 + [pwm(-force)]*2))
        msg = JointState(name=[f'selene/Joint{i}' for i in range(1, 5)], position=[math.pi]*4)
        msg.header.stamp = self.get_clock().now().to_msg()
        self.sp.publish(msg)

    def tick(self):
        wall = time.monotonic()
        if (wall-self.last_state_check >= 0.5 and self.amcl_state.service_is_ready() and
                (self.state_future is None or self.state_future.done())):
            self.last_state_check = wall
            self.state_future = self.amcl_state.call_async(GetState.Request())
            self.state_future.add_done_callback(self.state_received)
        now = self.get_clock().now().nanoseconds * 1e-9
        if now <= 0:
            return
        if self.start is None:
            self.start = now
        if now != self.last_sim:
            self.last_advance = time.monotonic()
        self.last_sim = now
        elapsed = now - self.start
        if self.initialization_only:
            # Docking owns the actuator topics. Keep exactly the existing biased
            # seed and stationary-observation service, without moving or exiting.
            if (self.seeded and now-self.last_update > 0.5 and self.update.service_is_ready()
                    and (self.update_future is None or self.update_future.done())):
                self.update_future = self.update.call_async(Empty.Request())
                self.last_update = now
            return
        safe = (time.monotonic()-self.last_advance < 3.0 and
                time.monotonic()-self.imu_wall < 3.0)
        force, label = 0.0, 'settle'
        if elapsed >= 10 and self.imu_yaw is not None and safe:
            relative = wrap(self.imu_yaw - self.start_imu)
            error = wrap(math.radians(25) - relative)
            if elapsed < 40:
                desired_rate = max(-0.06, min(0.06, 0.7*error))
                torque = max(-1.5, min(1.5, 30*(desired_rate-self.imu_rate) +
                                      105*desired_rate*abs(desired_rate)))
                # Existing differential geometry: torque = 4*0.29*force.
                force, label = torque / 1.16, 'slow_turn'
            else:
                label = 'neutral_observation'
        if not safe:
            force, label = 0.0, 'sensor_or_clock_stall'
        self.command(force)
        if label != self.phase:
            self.get_logger().info(f'Phase: {label}')
            self.phase = label
        self.phase_pub.publish(String(data=label))
        # Standard AMCL service permits observations at rest, without adding
        # a pose or a motion measurement or changing the initial estimate.
        if (self.seeded and now-self.last_update > 0.5 and self.update.service_is_ready()
                and (self.update_future is None or self.update_future.done())):
            self.update_future = self.update.call_async(Empty.Request())
            self.last_update = now
        if elapsed >= 85:
            self.command()
            self.done = True

    def state_received(self, future):
        response = future.result()
        active = response.current_state.id == State.PRIMARY_STATE_ACTIVE
        if active and not self.amcl_active:
            self.get_logger().info('AMCL lifecycle active; biased initialization is now permitted')
        self.amcl_active = active


def main():
    rclpy.init()
    node = Trial()
    try:
        while rclpy.ok() and not node.done:
            rclpy.spin_once(node, timeout_sec=0.1)
    except KeyboardInterrupt:
        pass
    finally:
        if rclpy.ok() and not node.initialization_only:
            node.command()
        node.destroy_node()
        rclpy.try_shutdown()


if __name__ == '__main__':
    main()
