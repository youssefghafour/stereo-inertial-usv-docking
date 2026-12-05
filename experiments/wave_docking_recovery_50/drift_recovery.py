"""Path-relative prediction and a bounded mean corrective-force memory."""
import math
import numpy as np
from path_progress import limit_translation


def motion_limits(cfg, recovery):
    """Use the faster sideways cap only while following a Recovery route."""
    if not recovery:
        return cfg
    return dict(cfg, maximum_sway_speed_mps=cfg['drift'].get(
        'recovery_sway_mps', cfg['maximum_sway_speed_mps']))


def rotation(yaw):
    c, s = math.cos(yaw), math.sin(yaw)
    return np.array([[c, -s], [s, c]])


def project(path, xy):
    """Closest segment, signed leftward error, and a point slightly ahead."""
    path = np.asarray(path, float)
    delta = np.diff(path[:, :2], axis=0)
    lengths = np.linalg.norm(delta, axis=1)
    valid = np.flatnonzero(lengths > 1e-8)
    if not len(valid):
        tangent = np.array([math.cos(path[-1, 2]), math.sin(path[-1, 2])])
        point, heading = path[-1, :2], path[-1, 2]
        ahead = point.copy()
    else:
        a, d = path[valid, :2], delta[valid]
        u = np.clip(np.sum((np.asarray(xy)-a)*d, axis=1)/lengths[valid]**2, 0, 1)
        points = a+u[:, None]*d
        k = int(np.argmin(np.linalg.norm(points-xy, axis=1)))
        index = valid[k]
        tangent, point, heading = delta[index]/lengths[index], points[k], path[index, 2]
        # Follow the reference itself, including bends, instead of extrapolating it.
        remaining, ahead = .4, point.copy()
        for j in range(index, len(delta)):
            endpoint = path[j+1, :2]
            distance = np.linalg.norm(endpoint-ahead)
            if distance > remaining:
                ahead += (endpoint-ahead)*remaining/distance
                break
            remaining -= distance
            ahead = endpoint.copy()
    normal = np.array([-tangent[1], tangent[0]])
    return dict(point=point, ahead=ahead, heading=float(heading), tangent=tangent,
                normal=normal, error=float((np.asarray(xy)-point)@normal))


def recovery_decision(path, pose, cross_velocity, active, cfg):
    p = project(path, pose[:2])
    predicted = p['error']+cfg['prediction_s']*cross_velocity
    was_active = bool(active)
    current_exit_ok = abs(p['error']) <= cfg['recovery_exit_m']
    predicted_exit_ok = abs(predicted) <= cfg['recovery_exit_m']
    if active:
        active = not (abs(p['error']) <= cfg['recovery_exit_m'] and
                      abs(predicted) <= cfg['recovery_exit_m'])
    elif max(abs(p['error']), abs(predicted)) >= cfg['recovery_enter_m']:
        active = True
    # Diagnostics only: retain the original comparisons and decision above.
    blockers = []
    if not current_exit_ok:
        blockers.append('current_cross_track_above_exit')
    if not predicted_exit_ok:
        blockers.append('predicted_cross_track_above_exit')
    return active, [*p['ahead'], p['heading']], dict(
        reference_cross_track_m=p['error'], predicted_reference_cross_track_m=predicted,
        cross_velocity_mps=float(cross_velocity), active_before=was_active,
        active_after=bool(active), decision=('stay' if was_active else 'enter') if active else ('exit' if was_active else 'inactive'),
        entry_triggers=[name for name, value in [('current_cross_track', p['error']), ('predicted_cross_track', predicted)]
                        if abs(value) >= cfg['recovery_enter_m']],
        exit_blockers=blockers, current_exit_ok=bool(current_exit_ok), predicted_exit_ok=bool(predicted_exit_ok),
        enter_threshold_m=cfg['recovery_enter_m'], exit_threshold_m=cfg['recovery_exit_m'],
        recovery_surge_limit_mps=cfg['recovery_surge_mps'],
        heading_error_deg=math.degrees(math.atan2(math.sin(p['heading']-pose[2]), math.cos(p['heading']-pose[2]))),
        stability_dwell_s=0., covariance_gate_used=False, tracking_status_gate_used=False, heading_gate_used=False)


class DriftCompensator:
    def __init__(self, cfg):
        self.cfg = cfg
        self.frame = self.stamp = self.velocity = None
        # This vector uses IMU heading in site ENU, independent of SLAM's origin.
        self.correction_enu = np.zeros(2)
        self.force_stamp = None
        self.force_observations = {'gps': 0, 'path': 0}

    def velocity_update(self, body_velocity, yaw, stamp, frame):
        world = rotation(yaw)@np.asarray(body_velocity)[:2]
        if self.frame != frame or self.stamp is None or stamp < self.stamp:
            self.velocity, self.stamp, self.frame = world, stamp, frame
        elif stamp > self.stamp:
            alpha = -math.expm1(-(stamp-self.stamp)/self.cfg['velocity_tau_s'])
            self.velocity += alpha*(world-self.velocity)
            self.stamp = stamp
        return rotation(yaw).T@self.velocity

    def feedforward(self, imu_enu_yaw):
        return np.r_[rotation(imu_enu_yaw).T@self.correction_enu, 0.]

    def observe_correction(self, force_body, imu_enu_yaw, stamp, mode, steady):
        if self.force_stamp is not None and stamp <= self.force_stamp:
            return
        dt = 0. if self.force_stamp is None else stamp-self.force_stamp
        self.force_stamp = stamp
        if not steady or dt <= 0:
            return
        # Estimate the sustained transverse correction only, not forward drag.
        current = rotation(imu_enu_yaw).T@self.correction_enu
        alpha = -math.expm1(-dt/self.cfg['force_tau_s'])
        current[1] += alpha*(force_body[1]-current[1])
        self.correction_enu = rotation(imu_enu_yaw)@current
        norm = np.linalg.norm(self.correction_enu)
        self.correction_enu *= min(1., self.cfg['maximum_correction_force_n']/max(norm, 1e-9))
        self.force_observations[mode] += 1

    def correct(self, desired, pose, path, reference, recovery, motion_cfg, path_index=0):
        motion_cfg = motion_limits(motion_cfg, recovery)
        p = project(path[path_index:], pose[:2])
        velocity = self.velocity if self.velocity is not None else np.zeros(2)
        cross_velocity = float(velocity@p['normal'])
        predicted = p['error']+self.cfg['prediction_s']*cross_velocity
        world = rotation(pose[2])@np.asarray(desired)[:2]
        # Keep route progress; replace transverse demand by predictive feedback.
        world = p['tangent']*(world@p['tangent'])-p['normal']*self.cfg['cross_track_kp']*predicted
        body = rotation(pose[2]).T@world
        forward, reverse = max(0., desired[0]), motion_cfg['maximum_reverse_speed_mps']
        if recovery:
            forward, reverse = min(forward, self.cfg['recovery_surge_mps']), min(reverse, self.cfg['recovery_surge_mps'])
        body = limit_translation(body, forward, reverse, motion_cfg['maximum_sway_speed_mps'])
        r = project(reference, pose[:2])
        ref_velocity = float(velocity@r['normal'])
        audit = dict(cross_track_m=p['error'], cross_velocity_mps=cross_velocity,
            predicted_cross_track_m=predicted, reference_cross_track_m=r['error'],
            reference_cross_velocity_mps=ref_velocity,
            predicted_reference_cross_track_m=r['error']+self.cfg['prediction_s']*ref_velocity,
            filtered_world_velocity=velocity.tolist(), recovery_active=bool(recovery))
        return np.r_[body, desired[2]], audit
