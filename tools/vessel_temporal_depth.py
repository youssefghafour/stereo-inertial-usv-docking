"""Short-lived, motion-compensated boundary depth; no ROS or actuator inputs."""
from collections import deque
import math

import numpy as np

from berth_path_demo import estimate_target


def compensate_point(point, start, end, imu_history, speed_history, cfg, speed_limit):
    """Integrate measured forward speed and IMU yaw, then express p in frame end.

    A visual-speed segment covers the two depth measurements that generated it.
    Extrapolation beyond the latest segment is explicitly bounded; neutral PWM
    is never treated as evidence that the vessel has stopped.
    """
    if end == start:
        return np.asarray(point, float), dict(translation_old_frame_m=[0.0, 0.0], yaw_change_rad=0.0,
                                             motion_uncertainty_m=0.0, intervals=[])
    imu = np.asarray(imu_history, float)
    if end < start or len(imu) < 2 or imu[0, 0] > start or imu[-1, 0] < end:
        return None, dict(excluded='IMU history does not bracket observation interval')
    lo = max(0, np.searchsorted(imu[:, 0], start, side='right')-1)
    hi = min(len(imu), np.searchsorted(imu[:, 0], end, side='left')+1)
    if np.any(np.diff(imu[lo:hi, 0]) > 0.2):
        return None, dict(excluded='IMU integration gap exceeds existing 0.2 s bound')
    cuts = sorted({start, end, *imu[(imu[:, 0] > start) & (imu[:, 0] < end), 0],
                   *(v for s in speed_history for v in (s['start_s'], s['end_s']) if start < v < end)})
    yaw0, yaw1 = np.interp([start, end], imu[:, 0], imu[:, 1])
    translation, intervals = np.zeros(2), []
    for a, b in zip(cuts, cuts[1:]):
        mid = (a+b)/2
        covering = [s for s in speed_history if s['start_s'] <= mid <= s['end_s']]
        preceding = [s for s in speed_history if s['end_s'] < mid]
        segment = covering[-1] if covering else preceding[-1] if preceding else None
        if segment is None or max(0, b-segment['end_s']) > cfg['motion_max_extrapolation_s']:
            return None, dict(excluded='No sufficiently recent measured visual-speed segment')
        speed = segment['speed_mps']
        if not math.isfinite(speed) or abs(speed) > speed_limit:
            return None, dict(excluded='Visual motion estimate outside existing speed safety bound')
        yaw = float(np.interp(mid, imu[:, 0], imu[:, 1])-yaw0)
        translation += speed*(b-a)*np.array([math.cos(yaw), math.sin(yaw)])
        # Merge equal-speed IMU integration steps for compact audit evidence.
        if intervals and intervals[-1]['speed_source_s'] == segment['end_s']:
            intervals[-1]['end_s'] = b
        else:
            intervals.append(dict(start_s=a, end_s=b, speed_mps=speed, speed_source_s=segment['end_s']))
    delta = float(yaw1-yaw0)
    co, si = math.cos(delta), math.sin(delta)
    result = np.asarray(point, float).copy()
    result[:2] = np.array([[co, si], [-si, co]])@(result[:2]-translation)
    uncertainty = (end-start)*(cfg['motion_uncertainty_mps']+
                               np.linalg.norm(result[:2])*cfg['yaw_uncertainty_radps'])
    return result, dict(translation_old_frame_m=translation.tolist(), yaw_change_rad=delta,
                        motion_uncertainty_m=float(uncertainty), intervals=intervals)


class TemporalTargetDepth:
    def __init__(self, cfg, geometry, camera):
        self.cfg, self.geometry, self.camera = cfg, geometry, np.asarray(camera)
        self.clear()

    def clear(self):
        self.box = None
        self.samples = {side: deque(maxlen=32) for side in ('left', 'right')}

    def observe(self, detection, data, locked):
        raw = np.asarray(detection['xyxy'], float)
        centre_size = np.r_[(raw[:2]+raw[2:])/2, raw[2:]-raw[:2]]
        if self.box is None or not locked:
            self.box = centre_size
        else:
            alpha = self.cfg['bbox_ema_alpha']
            self.box = alpha*centre_size+(1-alpha)*self.box
        smooth = np.r_[self.box[:2]-self.box[2:]/2, self.box[:2]+self.box[2:]/2]
        target, masks = estimate_target(dict(detection, xyxy=smooth.tolist()), data['depth'], data['good'],
                                         data['k'], self.camera, self.geometry)
        # Smoothing positions sampling bands only; bearing is always the raw RGB centre ray.
        u, v = (raw[:2]+raw[2:])/2
        bearing = math.atan2(data['k'][0, 2]-u, data['k'][0, 0])
        target.update(bearing_rad=bearing, bearing_deg=math.degrees(bearing), centre_pixel=[float(u), float(v)])
        if target['range_m'] is not None:
            self.set_geometry(target, target['axial_depth_m'])
        observations = []
        for side, mask, stats in zip(('left', 'right'), masks, target['boundary_statistics']):
            vv, uu = np.nonzero(mask & data['good'])
            axial = data['depth'][vv, uu]
            if len(axial):
                median = float(np.median(axial))
                mad = float(np.median(abs(axial-median)))
                keep = abs(axial-median) <= max(0.15, 3*1.4826*mad)
                vv, uu, axial = vv[keep], uu[keep], axial[keep]
            point, sigma, robust_range = None, None, None
            if len(axial):
                points = np.column_stack((self.camera[0]+axial,
                                          self.camera[1]-(uu-data['k'][0, 2])*axial/data['k'][0, 0],
                                          self.camera[2]-(vv-data['k'][1, 2])*axial/data['k'][1, 1]))
                point = np.median(points, axis=0).tolist()
                ranges = np.linalg.norm(points[:, :2]-self.camera[:2], axis=1)
                robust_range = float(np.median(ranges))
                sigma = max(0.02, float(1.4826*np.median(abs(ranges-robust_range))))
            supported = (len(axial) >= self.geometry['minimum_boundary_pixels'] and
                         target['valid_depth_percentage'] >= self.geometry['minimum_valid_depth_percentage'])
            observation = dict(side=side, source_stamp_s=data['stamp'], point_boat_m=point,
                               used_pixels=int(len(axial)), band_pixels=stats['band_pixels'],
                               valid_percentage=stats['valid_percentage'], robust_range_m=robust_range,
                               axial_median_m=float(np.median(axial)) if len(axial) else None,
                               uncertainty_m=sigma, supported=bool(supported))
            observations.append(observation)
            if supported and (not self.samples[side] or self.samples[side][-1]['source_stamp_s'] < data['stamp']):
                self.samples[side].append(observation)
        return target, masks, dict(raw_bbox=raw.tolist(), smoothed_bbox=smooth.tolist(),
                                   source_stamp_s=data['stamp'], raw_observations=observations)

    def set_geometry(self, target, axial):
        target.pop('reason', None)
        distance = axial/math.cos(target['bearing_rad'])
        point = np.array([self.camera[0]+axial, self.camera[1]+distance*math.sin(target['bearing_rad'])])
        goal = point-self.geometry['stand_off_m']*point/np.linalg.norm(point)
        target.update(status='estimated', range_m=float(distance), axial_depth_m=float(axial),
                      target_local_m=point.tolist(), goal_local_m=goal.tolist())

    def fuse(self, raw_target, current_stamp, now, compensate):
        record = dict(fused={}, motion_compensation={}, buffer_counts={}, current_contributes=False,
                      newest_depth_stamp_s=None, newest_depth_age_s=None, maximum_used_age_s=0.0)
        target = dict(raw_target, range_m=None, target_local_m=None, goal_local_m=None,
                      status='target depth unavailable', reason='Collecting three supported observations per boundary')
        for side, queue in self.samples.items():
            while queue and now-queue[0]['source_stamp_s'] > self.cfg['window_s']:
                queue.popleft()
            record['buffer_counts'][side] = len(queue)
            transformed, records = [], []
            for observation in queue:
                t = observation['source_stamp_s']
                if not 0 <= now-t <= self.cfg['window_s'] or t > current_stamp:
                    continue
                point, motion = compensate(observation['point_boat_m'], t, current_stamp)
                item = dict(source_stamp_s=t, age_s=now-t, **motion)
                records.append(item)
                if point is None:
                    continue
                item['compensated_point_boat_m'] = point.tolist()
                item['uncertainty_m'] = observation['uncertainty_m']+motion['motion_uncertainty_m']+self.cfg['age_uncertainty_mps']*(now-t)
                transformed.append((point, item))
            record['motion_compensation'][side] = records
            if len(transformed) < self.cfg['minimum_observations']:
                record['fused'][side] = None
                continue
            points = np.array([p for p, _ in transformed])
            residual = np.linalg.norm(points[:, :2]-np.median(points[:, :2], axis=0), axis=1)
            median, mad = float(np.median(residual)), float(np.median(abs(residual-np.median(residual))))
            kept = []
            for (point, item), error in zip(transformed, residual):
                item['used'] = bool(error <= max(0.15, median+3*1.4826*mad))
                if item['used']:
                    kept.append((point, item))
            if len(kept) < self.cfg['minimum_observations']:
                record['fused'][side] = None
                continue
            fused = np.median([p for p, _ in kept], axis=0)
            uncertainty = float(np.median([r['uncertainty_m'] for _, r in kept])+1.4826*mad)
            stamps = [r['source_stamp_s'] for _, r in kept]
            record['maximum_used_age_s'] = max(record['maximum_used_age_s'], now-min(stamps))
            axial = float(fused[0]-self.camera[0])
            valid = (uncertainty <= self.cfg['maximum_fused_uncertainty_m'] and
                     self.geometry['minimum_depth_m'] <= axial <= self.geometry['maximum_depth_m'])
            record['fused'][side] = dict(point_boat_m=fused.tolist(), axial_median_m=axial,
                                         uncertainty_m=uncertainty, sample_count=len(kept),
                                         source_stamps_s=stamps, newest_source_stamp_s=max(stamps), valid=bool(valid))
        boundaries = list(record['fused'].values())
        if len(boundaries) != 2 or any(b is None or not b['valid'] for b in boundaries):
            return target, record
        medians = [b['axial_median_m'] for b in boundaries]
        stamps = [t for b in boundaries for t in b['source_stamps_s']]
        newest = max(stamps)
        record.update(current_contributes=current_stamp in stamps, newest_depth_stamp_s=newest,
                      newest_depth_age_s=now-newest, maximum_used_age_s=now-min(stamps))
        if not record['current_contributes']:
            target['reason'] = 'Current cycle contributes no supported depth to fused boundaries'
        elif not 0 <= record['newest_depth_age_s'] <= self.cfg['movement_max_age_s']:
            target['reason'] = 'Newest contributing target depth exceeds movement age limit'
        elif abs(medians[0]-medians[1]) > max(1.0, 0.25*sum(medians)/2):
            target['reason'] = 'Left/right boundary ranges disagree; no reliable entrance depth'
        else:
            self.set_geometry(target, sum(medians)/2)
            target.update(boundary_axial_medians_m=medians, newest_depth_stamp_s=newest,
                          method='Motion-compensated per-boundary temporal median/MAD')
        return target, record
