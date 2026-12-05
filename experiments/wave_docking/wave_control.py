"""Wave-only course compensation and cascaded PI control; no ROS/truth input."""
import math
import threading

import numpy as np

from post_pair_progress import ProfiledSurge


def wrap(angle):
    return math.atan2(math.sin(angle), math.cos(angle))


def imu_planar_yaw_rate(quaternion_xyzw, angular_velocity_frd):
    """Euler heading derivative, not body-z angular rate during roll/pitch.

    Native sensor is FRD/NED. Positive returned rate is FLU/map CCW.
    """
    q = np.asarray(quaternion_xyzw, dtype=float)
    gyro = np.asarray(angular_velocity_frd, dtype=float)
    if not np.isfinite(q).all() or not np.isfinite(gyro).all() or np.linalg.norm(q) < .5:
        raise ValueError('Invalid IMU rotation')
    x, y, z, w = q / np.linalg.norm(q)
    roll = math.atan2(2 * (w*x + y*z), 1 - 2 * (x*x + y*y))
    pitch = math.asin(float(np.clip(2 * (w*y - z*x), -1, 1)))
    if abs(math.cos(pitch)) < 1e-6:
        raise ValueError('Euler yaw numerical singularity')
    return -float((gyro[1]*math.sin(roll) + gyro[2]*math.cos(roll)) / math.cos(pitch))


class StampedLowPass:
    """Filter source samples once, using ROS stamp differences only."""
    def __init__(self, tau):
        if tau <= 0:
            raise ValueError('Nonpositive filter time constant')
        self.tau, self.stamp, self.value = tau, None, None

    def update(self, value, stamp):
        value = np.asarray(value, dtype=float)
        if not np.isfinite(value).all() or not math.isfinite(stamp):
            raise ValueError('Nonfinite filter sample')
        if self.stamp is not None and stamp <= self.stamp:
            return False  # Out-of-order samples cannot overwrite newer state.
        if self.stamp is None:
            self.value = value.copy()
        else:
            alpha = -math.expm1(-(stamp - self.stamp) / self.tau)
            self.value += alpha * (value - self.value)
        self.stamp = stamp
        return True


class PlanarMotion:
    """Smooth horizontal velocity in its fixed GPS/site or SLAM map frame."""
    def __init__(self, tau):
        self.filter = StampedLowPass(tau)
        self.frame = None
        self.raw = None

    def update(self, velocity_xy, stamp, frame):
        if self.frame != frame:
            self.filter = StampedLowPass(self.filter.tau)
            self.frame = frame
        if self.filter.update(velocity_xy, stamp):
            self.raw = np.asarray(velocity_xy, dtype=float).copy()

    def body(self, yaw):
        if self.filter.value is None:
            return None
        c, s = math.cos(yaw), math.sin(yaw)
        matrix = np.array([[c, s], [-s, c]])
        return dict(forward=float((matrix @ self.filter.value)[0]),
                    lateral=float((matrix @ self.filter.value)[1]),
                    raw_body=(matrix @ self.raw).tolist(), stamp_s=self.filter.stamp,
                    frame=self.frame)


def line_lookahead(start, goal, position, yaw, distance):
    """Fixed GPS-leg line of sight; restores course instead of chasing a bearing."""
    start, goal, position = map(lambda v: np.asarray(v, dtype=float), (start, goal, position))
    delta = goal - start
    length = float(np.linalg.norm(delta))
    if length < 1e-9:
        aim = goal
    else:
        tangent = delta / length
        progress = float((position - start) @ tangent)
        aim = start + np.clip(progress + distance, 0, length) * tangent
    d = aim - position
    c, s = math.cos(yaw), math.sin(yaw)
    return [float(c*d[0] + s*d[1]), float(-s*d[0] + c*d[1])]


def compensate_leeway(lookahead, forward, lateral, direction, cfg):
    """Pure pursuit in the measured ground-course frame; reverse uses signed v."""
    x, y = map(float, lookahead)
    beta = math.atan2(direction*lateral, max(direction*forward, cfg['leeway_speed_floor_mps']))
    bound = math.radians(cfg['maximum_leeway_compensation_deg'])
    beta = float(np.clip(beta, -bound, bound))
    # Ground course = body motion heading + beta. Aim the bow into leeway.
    corrected_y = -math.sin(beta)*x + math.cos(beta)*y
    raw = 2*corrected_y / max(.01, x*x + y*y)
    hard = cfg['controller_curvature_per_m']
    return float(np.clip(raw, -hard, hard)), beta, raw


class WaveDrive(ProfiledSurge):
    """Existing thrust calibration/speed PI plus course compensation and yaw PI.

    Yaw allocation has priority over common thrust, inside the SAME force/PWM
    bounds. Motors retain one surge direction; a zero demand is always neutral.
    """
    def __init__(self, robot_file, cfg, wave_cfg):
        super().__init__(robot_file, cfg)
        self.cfg = wave_cfg
        if wave_cfg['controller_curvature_per_m'] != .5:
            raise ValueError('Hard curvature limit must remain 0.5')
        self.mutex = threading.RLock()
        self.yaw_filter = StampedLowPass(wave_cfg['yaw_rate_filter_tau_s'])
        self.yaw_integral = 0.
        self.context = None
        self.mode = None
        self.telemetry = {}

    def observe_imu(self, rate, stamp):
        with self.mutex:
            self.yaw_filter.update(rate, stamp)

    def guidance(self, body_velocity, lookahead, mode):
        with self.mutex:
            if mode != self.mode:
                self.integral = self.yaw_integral = 0.
                self.last = None
                self.mode = mode
            self.context = dict(body_velocity) if body_velocity else None
            if self.context is not None:
                self.context['lookahead'] = list(lookahead)

    def step(self, demand, speed, curvature, yaw_rate, now, force_limit=None):
        with self.mutex:
            return self._step(demand, speed, curvature, yaw_rate, now, force_limit)

    def _step(self, demand, speed, curvature, yaw_rate, now, force_limit):
        if not all(math.isfinite(v) for v in (demand, speed, curvature, yaw_rate, now)):
            raise ValueError('Nonfinite wave propulsion input')
        if abs(demand) <= .001:
            self.integral = self.yaw_integral = 0.
            self.last = now
            self.telemetry = dict(neutral=True, pwm=[1500.]*4)
            return [1500.]*4, 0., 0.
        sign = 1 if demand > 0 else -1
        if sign != self.direction or (self.last is not None and now < self.last):
            self.integral = self.yaw_integral = 0.
            self.last = None
            self.direction = sign
        dt = 0. if self.last is None else max(0., now - self.last)
        self.last = now
        maximum = float(self.force[-1] if sign > 0 else -self.force[0])
        if force_limit is not None:
            if not math.isfinite(force_limit) or force_limit <= 0:
                raise ValueError('Invalid force limit')
            maximum = min(maximum, force_limit)
        body = self.context
        forward = body['forward'] if body else speed
        beta = 0.
        if body:
            curvature, beta, raw_curve = compensate_leeway(body['lookahead'], forward,
                body['lateral'], sign, self.cfg)
        else:
            raw_curve = curvature
            curvature = float(np.clip(curvature, -.5, .5))
        rate_measured = float(self.yaw_filter.value) if self.yaw_filter.value is not None else yaw_rate
        target = abs(demand)
        speed_error = target - sign*forward
        feed = self.drag*target*target
        raw_surge = feed + self.kp*speed_error + self.integral
        magnitude = float(np.clip(raw_surge, 0, maximum))
        rate = yaw_effort = yaw_error = 0.
        # Do not deliberately yaw at standstill, or while moving in the wrong gear.
        if sign*forward >= .03 and abs(speed) > 1e-6:
            rate = sign*min(target, abs(forward))*curvature
            yaw_error = rate - rate_measured
            yaw_effort = (self.cfg['yaw_rate_kp_nm_per_rad_s']*yaw_error + self.yaw_integral
                          + self.cfg['yaw_drag_nm_per_rad_s2']*rate*abs(rate))
        else:
            self.yaw_integral = 0.
        arm = self.cfg['yaw_mixer_arm_m']
        differential = float(np.clip(-yaw_effort/arm, -maximum/2, maximum/2))
        # Same-direction allocation: retain steering when surge PI alone would
        # switch both motors off, and avoid halving yaw authority at saturation.
        allocated = float(np.clip(magnitude, abs(differential), maximum-abs(differential)))
        force = sign*allocated
        port, star = force+differential, force-differential
        delivered_effort = -arm*differential
        if (abs(yaw_effort-delivered_effort) < 1e-9 or
                yaw_error*(yaw_effort-delivered_effort) < 0):
            self.yaw_integral = float(np.clip(self.yaw_integral + self.cfg['yaw_rate_ki_nm_per_rad']*yaw_error*dt,
                                              -arm*maximum/2, arm*maximum/2))
        if (abs(raw_surge-allocated) < 1e-9 or speed_error*(raw_surge-allocated) < 0):
            self.integral = float(np.clip(self.integral+self.ki*speed_error*dt, -maximum, maximum))
        pwm = [self.inverse(port)]*2 + [self.inverse(star)]*2
        self.telemetry = dict(neutral=False, mode=self.mode, velocity=body,
            speed_raw_mps=speed, speed_filtered_mps=forward, yaw_rate_raw=yaw_rate,
            yaw_rate_filtered=rate_measured, leeway_compensation_deg=math.degrees(beta),
            raw_curvature_per_m=raw_curve, commanded_curvature_per_m=curvature,
            commanded_yaw_rate=rate, yaw_rate_error=yaw_error, yaw_integral_nm=self.yaw_integral,
            surge_integral_n=self.integral, force_limit_n=maximum,
            force_port_n=port, force_starboard_n=star, pwm=pwm)
        return pwm, demand, rate
