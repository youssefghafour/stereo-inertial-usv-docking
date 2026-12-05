#!/usr/bin/env python3
"""Fixed west-side MainPier approach. AMCL/VO feedback only; no GPS or truth.

Reuse the GPS controller's publisher, neutral stop latch, force/PWM curve and
surge/differential control law. Only its sensor interface and terminal phases
are replaced. ENU yaw reverses the sign of the original NED yaw mixer.
"""
from collections import deque
import json
import math
from pathlib import Path
import signal
import time

from ament_index_python.packages import get_package_share_directory
from geometry_msgs.msg import PoseWithCovarianceStamped
from nav_msgs.msg import Odometry
import rclpy
from rclpy.clock import Clock, ClockType
from rclpy.node import Node
from rclpy.signals import SignalHandlerOptions
from rclpy.time import Time
from sensor_msgs.msg import JointState
from std_msgs.msg import Float64MultiArray, String
from std_srvs.srv import Trigger
from tf2_ros import Buffer, TransformException, TransformListener

from gps_imu_quay_approach import Approach, clamp, force_pwm
from vessel_known_map_trial import yaw, wrap


def rectangle(x0, y0, x1, y1):
    return [(x0, y0), (x1, y0), (x1, y1), (x0, y1)]


def footprint(x, y, angle, cfg):
    co, si = math.cos(angle), math.sin(angle)
    a, b = cfg['hull_half_length_m'], cfg['hull_half_width_m']
    return [(x+co*u-si*v, y+si*u+co*v) for u, v in rectangle(-a, -b, a, b)]


def polygon_distance(a, b):
    """Conservative planar hull-envelope clearance, zero for overlap."""
    separate = False
    for poly in (a, b):
        for p, q in zip(poly, poly[1:]+poly[:1]):
            nx, ny = -(q[1]-p[1]), q[0]-p[0]
            pa = [nx*x+ny*y for x, y in a]
            pb = [nx*x+ny*y for x, y in b]
            separate |= max(pa) < min(pb) or max(pb) < min(pa)
    if not separate:
        return 0.0
    distances = []
    for vertices, edges in ((a, b), (b, a)):
        for x, y in vertices:
            for p, q in zip(edges, edges[1:]+edges[:1]):
                dx, dy = q[0]-p[0], q[1]-p[1]
                t = max(0.0, min(1.0, ((x-p[0])*dx+(y-p[1])*dy)/(dx*dx+dy*dy)))
                distances.append(math.hypot(x-p[0]-t*dx, y-p[1]-t*dy))
    return min(distances)


def quay_geometry(site):
    if site['heading_deg'] != 0:
        raise ValueError('This single fixed docking pose requires the existing heading-zero site')
    half = site['pier_width']/2
    pier = rectangle(-half, 0, half, site['pier_length'])
    fingers = [rectangle(half, c-site['finger_width']/2,
                         half+site['finger_length'], c+site['finger_width']/2)
               for c in [site['finger_first_center']+i*site['finger_spacing']
                         for i in range(site['finger_count'])]]
    return pier, fingers


class TerminalDocking(Approach):
    def __init__(self):
        # Deliberately bypass Approach.__init__: it subscribes to GPS.
        Node.__init__(self, 'vessel_terminal_docking')
        share = Path(get_package_share_directory('docking_sim'))
        self.cfg = json.loads(Path(self.declare_parameter(
            'config', str(share/'config/vessel_terminal_docking.json')).value).read_text())
        c = self.cfg
        self.pier, self.fingers = quay_geometry(json.loads((share/'config/site_environment.json').read_text()))
        self.goal = c['target_pose_enu']
        expected = -(0.5 + c['hull_half_width_m'] + c['safe_clearance_m'])
        if abs(self.goal[0]-expected) > 1e-6:
            raise ValueError('West-side target must include hull half-width and configured clearance')
        self.tp = self.create_publisher(Float64MultiArray, '/selene/manual/thruster_setpoints', 10)
        self.sp = self.create_publisher(JointState, '/selene/manual/servo_setpoints', 10)
        self.status = self.create_publisher(String, '/selene/docking/status', 10)
        self.create_service(Trigger, '/selene/approach/stop', self.stop)
        self.create_subscription(PoseWithCovarianceStamped, c['amcl_topic'], self.amcl, 10)
        self.create_subscription(Odometry, c['odom_topic'], self.odometry, 10)
        self.buffer = Buffer()
        self.listener = TransformListener(self.buffer, self)
        self.samples = deque()
        self.amcl_stamp = self.amcl_wall = self.odom_stamp = self.odom_wall = 0.0
        self.covariance = None
        self.invalid = ''
        self.position = self.velocity = None
        self.forward_speed = self.speed = self.yaw_rate = 0.0
        self.stage, self.reason = 'APPROACH', 'Neutral while localization starts'
        self.halted = self.done = self.armed = False
        self.waypoint_index = 0
        self.start = self.hold_start = self.terminal_wall = None
        self.started_wall = self.last_advance = time.monotonic()
        self.last_clock = self.last_status = 0.0
        self.clearance = self.obstacle_clearance = None
        self.create_timer(0.05, self.tick, clock=Clock(clock_type=ClockType.STEADY_TIME))

    def amcl(self, msg):
        p, q = msg.pose.pose.position, msg.pose.pose.orientation
        cov = msg.pose.covariance
        if (msg.header.frame_id != self.cfg['map_frame'] or
                not all(math.isfinite(v) for v in [p.x, p.y, q.x, q.y, q.z, q.w, *cov]) or
                abs(q.x*q.x+q.y*q.y+q.z*q.z+q.w*q.w-1) > 0.05):
            self.invalid = 'Invalid AMCL pose/frame/covariance'
            return
        # Largest XY covariance eigenvalue, including cross-correlation.
        xy = 0.5*(cov[1]+cov[6])
        eig = 0.5*(cov[0]+cov[7]+math.sqrt((cov[0]-cov[7])**2+4*xy*xy))
        self.covariance = (eig, cov[35])
        self.amcl_stamp = msg.header.stamp.sec+msg.header.stamp.nanosec*1e-9
        self.amcl_wall = time.monotonic()

    def odometry(self, msg):
        p, q = msg.pose.pose.position, msg.pose.pose.orientation
        values = [p.x, p.y, q.x, q.y, q.z, q.w, *msg.pose.covariance]
        if (msg.header.frame_id != 'odom' or msg.child_frame_id != self.cfg['base_frame'] or
                not all(math.isfinite(v) for v in values) or
                max(msg.pose.covariance) >= 9999 or q.x*q.x+q.y*q.y+q.z*q.z+q.w*q.w < 0.5):
            if self.armed:
                self.invalid = 'Stereo odometry tracking invalid'
            return
        t = msg.header.stamp.sec+msg.header.stamp.nanosec*1e-9
        if t <= self.odom_stamp:
            return
        self.odom_stamp, self.odom_wall = t, time.monotonic()
        angle = yaw(q)
        if self.samples:
            angle = self.samples[-1][3]+wrap(angle-self.samples[-1][3])
        self.samples.append((t, p.x, p.y, angle))
        while self.samples and t-self.samples[0][0] > 1.5:
            self.samples.popleft()
        if len(self.samples) < 5 or t-self.samples[0][0] < 0.6:
            return
        # Same least-squares velocity method as the GPS approach, on VO poses.
        ts = [s[0]-t for s in self.samples]
        mean = sum(ts)/len(ts)
        den = sum((v-mean)**2 for v in ts)
        rates = [sum((v-mean)*s[axis] for v, s in zip(ts, self.samples))/den
                 for axis in (1, 2, 3)]
        self.velocity = rates[:2]
        self.speed = math.hypot(*self.velocity)
        self.forward_speed = rates[0]*math.cos(angle)+rates[1]*math.sin(angle)
        self.yaw_rate = rates[2]

    def abort(self, reason):
        if self.stage != 'ABORT':
            self.stage, self.reason, self.halted = 'ABORT', reason, True
            self.terminal_wall = time.monotonic()
            self.get_logger().error(f'ABORT: {reason}')
        self.publish([1500.0]*4)

    def stop(self, request, response):
        response = super().stop(request, response)
        self.abort('Emergency stop service; neutral latched until restart')
        return response

    def tick(self):
        c, wall = self.cfg, time.monotonic()
        now = self.get_clock().now().nanoseconds*1e-9
        if now > 0 and self.start is None:
            self.start = now
        if now != self.last_clock:
            self.last_advance = wall
        self.last_clock = now
        elapsed = now-self.start if self.start is not None else 0.0
        pwm = [1500.0]*4
        if wall-self.started_wall > c['wall_timeout_s'] or elapsed > c['runtime_timeout_s']:
            self.abort('Runtime timeout')
        if self.armed and wall-self.last_advance > c['sensor_wall_timeout_s']:
            self.abort('Simulation clock stopped')
        if self.stage != 'ABORT' and elapsed >= c['startup_settle_s']:
            ready = self.covariance is not None and self.velocity is not None
            if not ready:
                if self.armed or elapsed > c['startup_grace_s']:
                    self.abort('Localization unavailable: missing AMCL pose or valid VO velocity')
            else:
                reason = self.invalid
                if (now-self.amcl_stamp > c['localization_max_age_s'] or
                        now-self.odom_stamp > c['localization_max_age_s'] or
                        wall-self.amcl_wall > c['sensor_wall_timeout_s'] or
                        wall-self.odom_wall > c['sensor_wall_timeout_s']):
                    reason = f'Localization stale: AMCL age={now-self.amcl_stamp:.3f}s, VO age={now-self.odom_stamp:.3f}s'
                if (self.covariance[0] < 0 or self.covariance[1] < 0 or
                        self.covariance[0] > c['max_position_std_m']**2 or
                        self.covariance[1] > math.radians(c['max_yaw_std_deg'])**2):
                    reason = f'AMCL covariance exceeded: XY variance={self.covariance[0]:.6f}, yaw variance={self.covariance[1]:.6f}'
                try:
                    tf = self.buffer.lookup_transform(c['map_frame'], c['base_frame'], Time())
                    t = tf.header.stamp.sec+tf.header.stamp.nanosec*1e-9
                    if now-t > c['localization_max_age_s']:
                        reason = f'map-to-base TF stale: {now-t:.3f}s'
                    self.position = (tf.transform.translation.x, tf.transform.translation.y)
                    self.yaw = yaw(tf.transform.rotation)
                    hull = footprint(*self.position, self.yaw, c)
                    self.clearance = polygon_distance(hull, self.pier)
                    self.obstacle_clearance = min(polygon_distance(hull, p) for p in [self.pier, *self.fingers])
                    if self.obstacle_clearance < c['abort_clearance_m']:
                        reason = f'Hull too close to quay/finger: {self.obstacle_clearance:.3f}m'
                except TransformException as exc:
                    reason = f'map-to-base TF unavailable: {exc}'
                if reason:
                    self.abort(reason)
                else:
                    self.armed = True
                    self.reason = ''
                    pwm = self.control(now)
        self.publish(pwm)
        if wall-self.last_status >= 0.2:
            self.last_status = wall
            self.status.publish(String(data=json.dumps({
                'stamp_s': now, 'elapsed_s': elapsed, 'state': self.stage, 'reason': self.reason,
                'position_enu': self.position, 'clearance_m': self.clearance,
                'obstacle_clearance_m': self.obstacle_clearance, 'speed_mps': self.speed,
                'amcl_covariance': self.covariance, 'pwm': pwm,
                'hold_duration_s': now-self.hold_start if self.hold_start is not None else 0.0})))
        if self.terminal_wall is not None and wall-self.terminal_wall > 2.0:
            self.done = True

    def control(self, now):
        c = self.cfg
        x, y = self.position
        yaw_error = wrap(self.goal[2]-self.yaw)
        if self.stage == 'HOLD':
            if (abs(self.clearance-c['safe_clearance_m']) > c['hold_clearance_tolerance_m'] or
                    abs(yaw_error) > math.radians(10) or self.speed >= 0.05):
                self.abort('HOLD drift exceeded clearance, yaw or speed tolerance')
            elif now-self.hold_start >= c['hold_duration_s'] and self.terminal_wall is None:
                self.reason = 'Completed 10 seconds of neutral HOLD'
                self.terminal_wall = time.monotonic()
            return [1500.0]*4
        if self.stage == 'APPROACH':
            target = c['approach_waypoints_enu'][self.waypoint_index]
            distance = math.hypot(target[0]-x, target[1]-y)
            if distance < c['waypoint_tolerance_m'] and self.speed < 0.06:
                self.waypoint_index += 1
                if self.waypoint_index == len(c['approach_waypoints_enu']):
                    self.stage = 'ALIGN'
                return [1500.0]*4
            travel_yaw = math.atan2(target[1]-y, target[0]-x)
            reverse = abs(wrap(travel_yaw-self.yaw)) > math.pi/2
            desired_yaw = wrap(travel_yaw+(math.pi if reverse else 0))
            sign = -1 if reverse else 1
            limit = c['approach_speed_mps']
        elif self.stage == 'ALIGN':
            distance, desired_yaw, sign, limit = 0.0, self.goal[2], 1, 0.0
            if abs(yaw_error) < math.radians(c['yaw_tolerance_deg']) and self.speed < 0.05:
                self.stage = 'FINAL_APPROACH'
        else:
            distance = math.hypot(self.goal[0]-x, self.goal[1]-y)
            desired_yaw = math.atan2(self.goal[1]-y, self.goal[0]-x)
            sign, limit = 1, c['final_speed_mps']
            if distance < c['position_tolerance_m']:
                desired_yaw, limit = self.goal[2], 0.0
                if abs(yaw_error) < math.radians(c['yaw_tolerance_deg']) and self.speed < c['hold_speed_mps']:
                    self.stage, self.hold_start = 'HOLD', now
                    return [1500.0]*4
        error = wrap(desired_yaw-self.yaw)
        desired_speed = sign*min(limit, 0.30*distance)*max(0.0, math.cos(error))**2
        if abs(error) > 0.65:
            desired_speed = 0.0
        surge = clamp(10.0*(desired_speed-self.forward_speed), 3.0)
        torque_ned = clamp(-3.0*error+8.0*self.yaw_rate, 2.0)
        differential = torque_ned/(4*0.29)
        return [force_pwm(surge+differential)]*2+[force_pwm(surge-differential)]*2


def main():
    rclpy.init(signal_handler_options=SignalHandlerOptions.NO)
    node = TerminalDocking()

    def interrupted(_signum, _frame):
        signal.signal(signal.SIGINT, signal.SIG_IGN)
        signal.signal(signal.SIGTERM, signal.SIG_IGN)
        raise KeyboardInterrupt

    signal.signal(signal.SIGINT, interrupted)
    signal.signal(signal.SIGTERM, interrupted)
    try:
        while rclpy.ok() and not node.done:
            rclpy.spin_once(node, timeout_sec=0.05)
    except KeyboardInterrupt:
        pass
    finally:
        for _ in range(5):
            node.publish([1500.0]*4)
            time.sleep(0.04)
        node.destroy_node()
        rclpy.try_shutdown()


if __name__ == '__main__':
    main()
