"""Regularized super-twisting path control for the fully actuated wave profile.

Not a reproduction of Jiang et al. (1955.pdf): that paper uses adaptive
first-order SMC, time-varying surfaces and an underactuated transformation.
Three independent loops use a fixed berth-aligned frame: X inward, Y left,
and yaw. s = measured_velocity - bounded(v_reference - lambda * pose_error),
tau = -k1 * sqrt(abs(s)) * sat(s/epsilon) + z,
z_dot = -k2 * sat(s/epsilon). Units are N, N, Nm for tau and z.
Regularization, saturation and uncertain hydrodynamics preclude a claimed
predefined-time or centimetre-accuracy guarantee. No ground truth is used.
"""
import math

import numpy as np

from near_quay import tracking_lookahead
from path_progress import route_target, wrap


def planar_rotation(yaw):
    c, s = math.cos(yaw), math.sin(yaw)
    return np.array([[c, -s, 0.], [s, c, 0.], [0., 0., 1.]])


class SuperTwisting:
    def __init__(self, config):
        self.cfg = dict(config)
        for name in ('lambda_cruise_per_s', 'lambda_final_per_s', 'k1', 'k2', 'boundary_layer'):
            value = np.asarray(config[name], float)
            if value.shape != (3,) or not np.isfinite(value).all() or np.any(value <= 0):
                raise ValueError(f'Invalid STSMC {name}')
            self.cfg[name] = value.copy()
        for name in ('final_distance_m', 'final_speed_mps', 'mode_blend_s',
                     'maximum_integrator_step_s', 'allocation_tolerance'):
            if not math.isfinite(config[name]) or config[name] <= 0:
                raise ValueError(f'Invalid STSMC {name}')
        self.final_mode = False
        self.locked_heading = None
        self.blend = 0.
        self.reset()

    def reset(self):
        """Clear force memory on neutral; retain the latched approach mode."""
        self.z = np.zeros(3)
        self.last = None

    def dt(self, now):
        if not math.isfinite(now):
            raise ValueError('Nonfinite controller timestamp')
        if self.last is not None and now < self.last:
            self.reset()
        return (0. if self.last is None else
                min(max(now-self.last, 0.), self.cfg['maximum_integrator_step_s']))

    def active_for(self, pose, entrance):
        """Latch on entering 4 m; keep the berth heading through wave excursions."""
        if self.final_mode:
            return True
        if entrance is None:
            return False
        inward = np.asarray(entrance['inward_centreline'], float)
        norm = np.linalg.norm(inward)
        if not np.isfinite(norm) or norm < 1e-9:
            raise ValueError('Invalid locked entrance direction')
        distance = float((np.asarray(entrance['entrance_centre'])-np.asarray(pose)[:2]) @ inward/norm)
        if not math.isfinite(distance):
            raise ValueError('Invalid entrance distance')
        if distance <= self.cfg['final_distance_m']:
            self.locked_heading = math.atan2(inward[1], inward[0])
            self.final_mode = True
        return self.final_mode

    def reference(self, path, pose, index, speed, motion, entrance, now):
        pose = np.asarray(pose, float)
        dt = self.dt(now)
        distance = None
        if entrance is not None:
            inward = np.asarray(entrance['inward_centreline'], float)
            norm = np.linalg.norm(inward)
            if not np.isfinite(norm) or norm < 1e-9:
                raise ValueError('Invalid locked entrance direction')
            distance = float((np.asarray(entrance['entrance_centre'])-pose[:2]) @ inward/norm)
            if not math.isfinite(distance):
                raise ValueError('Invalid entrance distance')
            self.active_for(pose, entrance)
        if self.final_mode:
            self.blend = min(1., self.blend+dt/self.cfg['mode_blend_s'])
        lam = ((1.-self.blend)*self.cfg['lambda_cruise_per_s'] +
               self.blend*self.cfg['lambda_final_per_s'])
        speed = (1.-self.blend)*speed + self.blend*min(speed, self.cfg['final_speed_mps'])
        lookahead = tracking_lookahead(speed, motion)
        p = route_target(path, pose, index, lookahead=lookahead)
        reference = p['projection'].copy()
        velocity = np.zeros(3)
        if p['mode'] == 'translation':
            delta = p['target'][:2]-reference[:2]
            length = np.linalg.norm(delta)
            if length > 1e-9:
                # Slow naturally at a corner/endpoint, without cutting the next segment.
                velocity[:2] = delta*min(.8, speed/length)
            i = p['index']
            if i < len(path)-1:
                segment_length = np.linalg.norm(path[i+1, :2]-path[i, :2])
                if segment_length > 1e-9:
                    velocity[2] = float(wrap(path[i+1, 2]-path[i, 2])) * np.linalg.norm(velocity[:2])/segment_length
        else:
            reference = p['target'].copy()
        if self.final_mode:
            reference[2] = self.locked_heading
            velocity[2] = 0.  # Sway corrections must not steer the bow away from the berth.
        error = pose-reference
        error[2] = wrap(error[2])
        rot = planar_rotation(pose[2])
        axes = planar_rotation(self.locked_heading if self.locked_heading is not None else 0.)
        loop_error = axes.T @ error
        desired = rot.T @ axes @ (axes.T @ velocity-lam*loop_error)
        # Independent axis limits: lateral correction does not scale down surge.
        desired[0] = np.clip(desired[0], -motion['maximum_reverse_speed_mps'], speed)
        desired[1] = np.clip(desired[1], -motion['maximum_sway_speed_mps'], motion['maximum_sway_speed_mps'])
        desired[2] = np.clip(desired[2], -motion['maximum_yaw_rate_rad_s'], motion['maximum_yaw_rate_rad_s'])
        if not np.isfinite(desired).all():
            raise ValueError('Nonfinite STSMC reference')
        return desired, p['index'], dict(controller='regularized_stsmc',
            final_docking_mode=bool(self.final_mode), final_mode_blend=self.blend,
            lambda_per_s=lam.tolist(), entrance_plane_distance_m=distance,
            forward_speed_limit_mps=speed, pose_error_map=error.tolist(),
            pose_error_berth=loop_error.tolist(), locked_heading_rad=self.locked_heading,
            controller_axes=['berth_longitudinal', 'berth_lateral', 'heading'],
            heading_error_deg=math.degrees(-error[2]), path_distance_m=float(np.linalg.norm(error[:2])),
            path_index=p['index'], path_target_index=p['target_index'],
            path_target_map=p['target'].tolist(), path_projection_map=p['projection'].tolist(),
            path_progress_mode=p['mode'], lookahead_m=lookahead)

    def step(self, drive, desired, measured, yaw, angles, now, limit, feedforward):
        desired, measured, bias = (np.asarray(x, float) for x in (desired, measured, feedforward))
        if any(x.shape != (3,) for x in (desired, measured, bias)) or not np.isfinite(
                np.r_[desired, measured, bias, yaw, now, limit]).all():
            raise ValueError('Invalid STSMC state')
        dt = self.dt(now)
        self.last = now
        rot = planar_rotation(yaw)
        axes = planar_rotation(self.locked_heading if self.locked_heading is not None else 0.)
        body_to_loops = axes.T @ rot
        # Each loop has its own sliding surface, gains, integral and anti-windup.
        # Fixed berth axes prevent yaw motion from rotating the force memory.
        sliding = body_to_loops @ (measured-desired)
        sign = np.clip(sliding/self.cfg['boundary_layer'], -1., 1.)
        used_z = self.z.copy()
        requested_loops = -self.cfg['k1']*np.sqrt(np.abs(sliding))*sign + used_z
        wanted = body_to_loops.T @ requested_loops + bias
        pwm, servos, delivered, forces = drive.allocate(wanted, angles, limit)
        residual = body_to_loops @ (wanted-delivered)
        dz = -self.cfg['k2']*sign
        permit = (np.abs(residual) < self.cfg['allocation_tolerance']) | (dz*residual < 0)
        # Physical wrench bounds, with the unchanged measured-azimuth allocation.
        z_bound = np.array([4.*limit, 4.*limit, np.linalg.norm(drive.xy, axis=1).sum()*limit])
        self.z = np.clip(self.z+permit*dz*dt, -z_bound, z_bound)
        return pwm, servos, dict(neutral=False, controller='regularized_stsmc',
            requested_velocity=desired.tolist(), measured_velocity=measured.tolist(),
            requested_wrench=wanted.tolist(), delivered_wrench=delivered.tolist(),
            forces=forces.tolist(), feedforward_wrench=bias.tolist(),
            sliding_surface=sliding.tolist(), stsmc_axes='locked_berth_X_Y_yaw',
            requested_wrench_berth=requested_loops.tolist(),
            stsmc_z_berth_used=used_z.tolist(), stsmc_z_berth_next=self.z.tolist(),
            stsmc_z_map_used=(axes@used_z).tolist(),
            stsmc_z_map_next=(axes@self.z).tolist(), stsmc_integration_dt_s=dt,
            stsmc_integrator_enabled=permit.tolist(), allocation_residual_map=(axes@residual).tolist(),
            allocation_residual_berth=residual.tolist(),
            allocation_mode='fixed_diagonal' if drive.fixed_azimuth_active else 'steer_to_wrench',
            steering_error_deg=np.degrees(wrap(np.asarray(servos)-angles)).tolist())
