#!/usr/bin/env python3
"""Slow GPS/IMU-only approach to the outer end of Youssef's MainPier."""
from collections import deque
import json
import math
from pathlib import Path
import signal
import time
import xml.etree.ElementTree as ET

from ament_index_python.packages import get_package_share_directory
import rclpy
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from rclpy.signals import SignalHandlerOptions
from sensor_msgs.msg import Imu, JointState, NavSatFix
from std_msgs.msg import Float64MultiArray, String
from std_srvs.srv import Trigger


def clamp(value, limit):
    return max(-limit, min(limit, value))


def local_ne(latitude, longitude):
    """WGS84 local tangent approximation; sub-mm error over this 20 m site."""
    lat0 = math.radians(62.469368)
    eccentricity2 = 6.69437999014e-3
    den = 1.0 - eccentricity2 * math.sin(lat0)**2
    north_radius = 6378137.0 * (1.0 - eccentricity2) / den**1.5
    east_radius = 6378137.0 / math.sqrt(den)
    return (math.radians(latitude - 62.469368) * north_radius,
            math.radians(longitude - 6.237122) * east_radius * math.cos(lat0))


def force_pwm(force):
    # Invert the existing small-force T200 curve, including its neutral band.
    force = clamp(force, 5.0)
    if abs(force) < 0.03:
        return 1500.0
    return 1520.0 + 9.0 * force if force > 0 else 1480.0 + 9.0 * force


class Approach(Node):
    def __init__(self):
        super().__init__('gps_imu_quay_approach')
        share = Path(get_package_share_directory('docking_sim'))
        self.declare_parameter('site_config', str(share / 'config/site_environment.json'))
        site = json.loads(Path(self.get_parameter('site_config').value).read_text())
        if (site['latitude'], site['longitude']) != (62.469368, 6.237122):
            raise ValueError('This approach requires the specified GPS reference')
        self.heading = math.radians(site['heading_deg'])
        self.length, self.width = site['pier_length'], site['pier_width']
        # The site generator places MainPier at (length/2, 0), fingers on +Y.
        self.waypoint = (self.length + 2.0, self.width / 2 + site['finger_length'] + 1.25)
        self.goal = (self.length + 0.85, 0.0)
        robot = ET.parse(share / 'data/vehicle_assets/drones/selene.scn').getroot().find('robot')
        self.gps_offset = tuple(map(float, robot.find("sensor[@type='gps']/origin").get('xyz').split()))
        self.tp = self.create_publisher(Float64MultiArray, '/selene/manual/thruster_setpoints', 10)
        self.sp = self.create_publisher(JointState, '/selene/manual/servo_setpoints', 10)
        self.status = self.create_publisher(String, '/selene/approach/status', 10)
        self.create_subscription(Imu, '/sensors/imu', self.imu, qos_profile_sensor_data)
        self.create_subscription(NavSatFix, '/sensors/gps', self.gps, qos_profile_sensor_data)
        self.create_service(Trigger, '/selene/approach/stop', self.stop)
        self.samples = deque()
        self.imu_wall = self.gps_wall = 0.0
        self.imu_stamp = self.gps_stamp = -1.0
        self.yaw = self.yaw_rate = 0.0
        self.offset_ne = (0.0, 0.0)
        self.position = self.velocity = None
        self.stage = 'WAYPOINT'
        self.halted = False
        self.settled_since = None
        self.last_status = 0.0
        self.create_timer(0.05, self.tick)  # 20 Hz, well inside the guard's 0.5 s.
        self.get_logger().info(f'Site-frame waypoint={self.waypoint}, goal={self.goal}; GPS/IMU only')

    def imu(self, msg):
        q = msg.orientation
        values = (q.x, q.y, q.z, q.w, msg.angular_velocity.z)
        norm = math.sqrt(sum(v*v for v in values[:4]))
        if (not all(math.isfinite(v) for v in values) or norm < 0.5
                or msg.orientation_covariance[0] < 0):
            self.imu_wall = 0.0
            return
        stamp = msg.header.stamp.sec + msg.header.stamp.nanosec * 1e-9
        if stamp <= self.imu_stamp:
            return
        self.imu_stamp, self.imu_wall = stamp, time.monotonic()
        x, y, z, w = (v / norm for v in values[:4])
        self.yaw = math.atan2(2*(w*z+x*y), 1-2*(y*y+z*z))
        self.yaw_rate = msg.angular_velocity.z
        # Full quaternion rotation includes the antenna's height during roll/pitch.
        a, b, c = self.gps_offset
        self.offset_ne = ((1-2*(y*y+z*z))*a + 2*(x*y-w*z)*b + 2*(x*z+w*y)*c,
                          2*(x*y+w*z)*a + (1-2*(x*x+z*z))*b + 2*(y*z-w*x)*c)

    def gps(self, msg):
        if (msg.status.status < 0 or not math.isfinite(msg.latitude)
                or not math.isfinite(msg.longitude) or abs(msg.latitude) > 90
                or abs(msg.longitude) > 180):
            self.gps_wall = 0.0
            self.samples.clear()
            return
        stamp = msg.header.stamp.sec + msg.header.stamp.nanosec * 1e-9
        if stamp <= self.gps_stamp or time.monotonic() - self.imu_wall > 0.5:
            return
        self.gps_stamp, self.gps_wall = stamp, time.monotonic()
        north, east = local_ne(msg.latitude, msg.longitude)
        north, east = north - self.offset_ne[0], east - self.offset_ne[1]
        co, si = math.cos(self.heading), math.sin(self.heading)
        # IMU sample time is simulation time; GPS header is publication wall time.
        self.samples.append((self.imu_stamp, co*north+si*east, -si*north+co*east))
        while self.samples and self.imu_stamp - self.samples[0][0] > 1.5:
            self.samples.popleft()
        if len(self.samples) < 5 or self.samples[-1][0] - self.samples[0][0] < 0.6:
            self.position = None
            return
        # Fit GPS velocity and position together instead of differentiating noisy fixes.
        times = [s[0] - self.imu_stamp for s in self.samples]
        mean_t = sum(times) / len(times)
        variance = sum((t-mean_t)**2 for t in times)
        position, velocity = [], []
        for axis in (1, 2):
            mean = sum(s[axis] for s in self.samples) / len(times)
            speed = sum((t-mean_t)*(s[axis]-mean) for t, s in zip(times, self.samples)) / variance
            position.append(mean - speed * mean_t)
            velocity.append(speed)
        self.position, self.velocity = position, velocity

    def publish(self, pwm):
        self.tp.publish(Float64MultiArray(data=pwm))
        msg = JointState(name=[f'selene/Joint{i}' for i in range(1, 5)],
                         position=[math.pi]*4)
        msg.header.stamp = self.get_clock().now().to_msg()
        self.sp.publish(msg)

    def stop(self, request, response):
        self.halted, self.stage = True, 'STOPPED'
        self.publish([1500.0]*4)
        response.success, response.message = True, 'Stopped; PWM 1500 latched until restart'
        return response

    def tick(self):
        now = time.monotonic()
        pwm = [1500.0]*4
        fresh = now-self.gps_wall < 0.5 and now-self.imu_wall < 0.5
        state = self.stage
        if not fresh:
            self.samples.clear()
            self.position = None
            self.settled_since = None
        if not self.halted and (not fresh or self.position is None):
            state = 'WAIT_SENSORS'
        elif not self.halted:
            x, y = self.position
            vx, vy = self.velocity
            speed = math.hypot(vx, vy)
            target = self.waypoint if self.stage == 'WAYPOINT' else self.goal
            distance = math.hypot(target[0]-x, target[1]-y)
            if self.stage == 'WAYPOINT' and distance < 0.4 and speed < 0.13:
                self.stage = 'APPROACH'
                self.get_logger().info('Outer waypoint reached; approaching MainPier tip')
                target = self.goal
                distance = math.hypot(target[0]-x, target[1]-y)
            clearance = math.hypot(max(-x, 0, x-self.length), max(abs(y)-self.width/2, 0))
            if self.stage == 'APPROACH' and distance < 0.16 and clearance <= 0.95 and speed < 0.07:
                self.settled_since = self.settled_since or now
                if now - self.settled_since >= 1.0:
                    self.halted, self.stage = True, 'ARRIVED'
                    self.get_logger().info(f'ARRIVED: centre-to-MainPier={clearance:.3f} m; PWM 1500')
            else:
                self.settled_since = None
            if not self.halted:
                yaw = self.yaw - self.heading
                desired_yaw = math.atan2(target[1]-y, target[0]-x)
                error = math.atan2(math.sin(desired_yaw-yaw), math.cos(desired_yaw-yaw))
                desired_speed = min(0.25, 0.30*distance) * max(0.0, math.cos(error))**2
                if abs(error) > 0.65:
                    desired_speed = 0.0
                forward_speed = vx*math.cos(yaw) + vy*math.sin(yaw)
                surge = clamp(10.0*(desired_speed-forward_speed), 3.0)
                torque = clamp(3.0*error - 8.0*self.yaw_rate, 2.0)
                differential = torque / (4*0.29)
                # [left-front, left-rear, right-front, right-rear], azimuth pi = +X.
                pwm = [force_pwm(surge+differential)]*2 + [force_pwm(surge-differential)]*2
            state = self.stage
        self.publish(pwm)
        if now - self.last_status >= 0.5:
            self.last_status = now
            self.status.publish(String(data=json.dumps(dict(
                state=state, position=self.position, velocity=self.velocity, pwm=pwm))))


def main():
    rclpy.init(signal_handler_options=SignalHandlerOptions.NO)
    node = Approach()

    def interrupted(_signum, _frame):
        # A terminal signal and launch's forwarded signal may arrive together.
        signal.signal(signal.SIGINT, signal.SIG_IGN)
        signal.signal(signal.SIGTERM, signal.SIG_IGN)
        raise KeyboardInterrupt

    signal.signal(signal.SIGINT, interrupted)
    signal.signal(signal.SIGTERM, interrupted)
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        for _ in range(5):
            node.publish([1500.0]*4)
            time.sleep(0.04)
        node.destroy_node()
        rclpy.shutdown()


if __name__ == '__main__':
    main()
