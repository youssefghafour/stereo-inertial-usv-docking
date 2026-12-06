"""Small receding-horizon cross-track controller; no map/SLAM changes.

The model is the inner velocity loop's first-order response, not a wave model.
An online residual-acceleration estimate covers disturbances/model mismatch.
Only the first bounded velocity request is applied, then prediction is repeated.
"""
import math

import numpy as np

from drift_recovery import DriftCompensator, motion_limits, project, rotation
from path_progress import limit_translation


DEFAULTS = dict(horizon_s=2.0, steps=10, response_s=1.03,
                measurement_tau_s=.15, disturbance_tau_s=.6,
                disturbance_decay_s=.6, maximum_residual_acceleration_mps2=.5,
                velocity_weight_s2=1., effort_weight_s2=.1,
                change_weight_s2=.2)


class PredictiveDrift(DriftCompensator):
    def __init__(self, cfg, settings=None):
        super().__init__(cfg)
        self.settings = dict(DEFAULTS, **(settings or {}))
        if not all(math.isfinite(float(v)) and v > 0 for v in self.settings.values()):
            raise ValueError('Invalid predictive tracking parameters')
        self.disturbance = np.zeros(2)
        self.previous_request = None

    def velocity_update(self, body_velocity, yaw, stamp, frame):
        if frame == 'gps_enu':
            return super().velocity_update(body_velocity, yaw, stamp, frame)
        world = rotation(yaw) @ np.asarray(body_velocity)[:2]
        if not np.isfinite(np.r_[world, yaw, stamp]).all():
            raise ValueError('Nonfinite predictive velocity input')
        if self.frame != frame or self.stamp is None or stamp < self.stamp:
            self.velocity, self.stamp, self.frame = world, stamp, frame
            self.disturbance[:] = 0.
            self.previous_request = None
        elif stamp > self.stamp:
            dt = stamp-self.stamp
            # Long gaps do not supply a meaningful acceleration measurement.
            if dt > self.settings['horizon_s']:
                self.velocity = world
                self.disturbance[:] = 0.
                self.previous_request = None
            else:
                alpha = -math.expm1(-dt/self.settings['measurement_tau_s'])
                updated = self.velocity + alpha*(world-self.velocity)
                if self.previous_request is not None:
                    residual = ((updated-self.velocity)/dt -
                        (self.previous_request-self.velocity)/self.settings['response_s'])
                    bound = self.settings['maximum_residual_acceleration_mps2']
                    residual = np.clip(residual, -bound, bound)
                    gain = -math.expm1(-dt/self.settings['disturbance_tau_s'])
                    self.disturbance += gain*(residual-self.disturbance)
                self.velocity = updated
            self.stamp = stamp
        return rotation(yaw).T @ self.velocity

    def correct(self, desired, pose, path, reference, recovery, motion_cfg, path_index=0):
        cfg = motion_limits(motion_cfg, recovery)
        p = project(path[path_index:], pose[:2])
        r = project(reference, pose[:2])
        velocity = self.velocity if self.velocity is not None else np.zeros(2)
        v = float(velocity @ p['normal'])
        d = float(self.disturbance @ p['normal'])
        settings = self.settings
        t = np.linspace(settings['horizon_s']/settings['steps'],
                        settings['horizon_s'], int(settings['steps']))
        tau, decay = settings['response_s'], settings['disturbance_decay_s']
        exp = np.exp(-t/tau)
        # Response to a decaying disturbance, integrated analytically.
        if abs(tau-decay) < 1e-6:
            dv = d*t*exp
            de = d*tau*(tau*(1-exp)-t*exp)
        else:
            factor = 1/tau-1/decay
            dv = d*(np.exp(-t/decay)-exp)/factor
            de = d*(decay*(1-np.exp(-t/decay))-tau*(1-exp))/factor
        ev = p['error'] + tau*(1-exp)*v + de
        vv = exp*v + dv
        ec, vc = t-tau*(1-exp), 1-exp
        old = 0. if self.previous_request is None else float(self.previous_request @ p['normal'])
        qv, qu, qdu = (settings['velocity_weight_s2'], settings['effort_weight_s2'],
                       settings['change_weight_s2'])
        # One-move constrained quadratic MPC: exact unconstrained minimizer.
        numerator = np.mean(ec*ev + qv*vc*vv)-qdu*old
        denominator = np.mean(ec*ec + qv*vc*vc)+qu+qdu
        raw = -numerator/denominator
        world = rotation(pose[2]) @ np.asarray(desired)[:2]
        along = float(world @ p['tangent'])
        body = rotation(pose[2]).T @ (p['tangent']*along + p['normal']*raw)
        forward, reverse = max(0., desired[0]), cfg['maximum_reverse_speed_mps']
        if recovery:
            forward = min(forward, self.cfg['recovery_surge_mps'])
            reverse = min(reverse, self.cfg['recovery_surge_mps'])
        body = limit_translation(body, forward, reverse, cfg['maximum_sway_speed_mps'])
        # Log the feasible prediction, not the unachievable raw solution.
        self.previous_request = rotation(pose[2]) @ body
        applied = float(self.previous_request @ p['normal'])
        predicted_e, predicted_v = ev+ec*applied, vv+vc*applied
        audit = dict(controller='predictive_cross_track', cross_track_m=p['error'],
            reference_cross_track_m=r['error'], cross_velocity_mps=v,
            reference_cross_velocity_mps=float(velocity @ r['normal']),
            predicted_cross_track_m=float(predicted_e[-1]),
            predicted_reference_cross_track_m=float(r['error']+predicted_e[-1]-p['error']),
            prediction_times_s=t.tolist(), predicted_errors_m=predicted_e.tolist(),
            predicted_cross_velocities_mps=predicted_v.tolist(),
            residual_acceleration_mps2=d, raw_cross_request_mps=float(raw),
            applied_cross_request_mps=applied, prediction_limited=bool(abs(raw-applied)>1e-6),
            filtered_world_velocity=velocity.tolist(), recovery_active=bool(recovery),
            source_stamp_s=self.stamp)
        return np.r_[body, desired[2]], audit


def make_drift(motion_cfg):
    settings = motion_cfg.get('predictive_tracking')
    return (PredictiveDrift(motion_cfg['drift'], settings) if settings else
            DriftCompensator(motion_cfg['drift']))
