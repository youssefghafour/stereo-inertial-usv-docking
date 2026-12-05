"""Short-lived recovery of previously static stereo feature locations.

No pose/map/GPS/truth input and no estimator output. IMU camera orientation
initialises optical flow; independent left/right tracks must pass photometric,
round-trip, epipolar and common-translation checks before a mask patch is opened.
RTAB-Map still detects, triangulates and verifies every resulting feature.
"""
import time

import cv2
import numpy as np


class StaticFeatureRetention:
    def __init__(self, config, max_disparity=640., min_depth=0., min_support=15):
        self.cfg = dict(config)
        self.max_disparity, self.min_depth = max_disparity, min_depth
        self.min_support = max(15, min_support)
        self.state = None

    @staticmethod
    def pixels(points, k):
        q = points @ k.T
        return (q[:, :2]/q[:, 2:]).astype(np.float32)

    @staticmethod
    def sample(probabilities, uv, channel):
        h, w = probabilities.shape[1:]
        q = np.rint(uv).astype(int)
        return probabilities[channel, np.clip(q[:, 1], 0, h-1), np.clip(q[:, 0], 0, w-1)]

    @staticmethod
    def correlate(a, b, ua, ub):
        values = []
        for pa, pb in zip(ua, ub):
            x = cv2.getRectSubPix(a, (9, 9), tuple(map(float, pa))).astype(float).ravel()
            y = cv2.getRectSubPix(b, (9, 9), tuple(map(float, pb))).astype(float).ravel()
            x -= x.mean(); y -= y.mean()
            denom = np.linalg.norm(x)*np.linalg.norm(y)
            values.append(float(x@y/denom) if denom > 1e-6 else -1.)
        return np.asarray(values)

    def flow(self, old, new, uv, guess):
        options = dict(winSize=(21, 21), maxLevel=3,
                       criteria=(cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 30, .01))
        current, status, _ = cv2.calcOpticalFlowPyrLK(old, new, uv[:, None], guess[:, None].copy(),
                                                   flags=cv2.OPTFLOW_USE_INITIAL_FLOW, **options)
        previous, back_status, _ = cv2.calcOpticalFlowPyrLK(new, old, current, None, **options)
        current, previous = current[:, 0], previous[:, 0]
        valid = (status[:, 0] != 0) & (back_status[:, 0] != 0)
        valid &= np.linalg.norm(previous-uv, axis=1) <= self.cfg['forward_backward_px']
        valid &= np.isfinite(current).all(axis=1)
        return current, valid

    def prepare(self, left, right, probabilities, masks, k, baseline, rotation, stamp_ns):
        began = time.monotonic()
        result = [m.copy() for m in masks]
        audit = dict(previous_tracks=0, consistent_tracks=0, restored_tracks=0,
                     restored_pixels=[0, 0], maximum_semantic_age_s=0., reset_reason=None)
        gray = [cv2.cvtColor(x, cv2.COLOR_BGR2GRAY) for x in (left, right)]
        current = dict(gray=gray, k=np.asarray(k).copy(), baseline=float(baseline),
                       rotation=None if rotation is None else np.asarray(rotation).copy(), stamp=int(stamp_ns), tracks=None)
        old, self.state = self.state, current
        if rotation is None or not np.isfinite(rotation).all():
            audit['reset_reason'] = 'missing_capture_time_IMU_orientation'
            self.state = None
            return result, audit
        if old is None or old['tracks'] is None or not len(old['tracks']['xyz']):
            audit['reset_reason'] = 'no_supported_history'
            return result, audit
        dt = (stamp_ns-old['stamp'])*1e-9
        if (dt <= 0 or dt > self.cfg['maximum_gap_s'] or gray[0].shape != old['gray'][0].shape or
                not np.allclose(k, old['k']) or baseline != old['baseline']):
            audit['reset_reason'] = 'clock_gap_reset_or_calibration_change'
            return result, audit
        tr = old['tracks']; audit['previous_tracks'] = len(tr['xyz'])
        relative = np.asarray(rotation).T @ old['rotation']
        guess_left = self.pixels(tr['xyz'] @ relative.T, k)
        right_xyz = tr['xyz']-np.array([baseline, 0., 0.])
        guess_right = self.pixels(right_xyz @ relative.T, k)
        uv, ok_l = self.flow(old['gray'][0], gray[0], tr['left'], guess_left)
        ur, ok_r = self.flow(old['gray'][1], gray[1], tr['right'], guess_right)
        h, w = gray[0].shape
        valid = ok_l & ok_r
        for q in (uv, ur):
            valid &= (q[:, 0] >= 5) & (q[:, 0] < w-5) & (q[:, 1] >= 5) & (q[:, 1] < h-5)
        disparity = uv[:, 0]-ur[:, 0]
        valid &= (disparity > 0) & (disparity <= self.max_disparity)
        valid &= abs(uv[:, 1]-ur[:, 1]) <= self.cfg['epipolar_px']
        valid &= (stamp_ns-tr['trusted_stamp'])*1e-9 <= self.cfg['maximum_semantic_age_s']
        # Confident sky is never reopened; water can be overridden only by the
        # independent tests below and an earlier confident static observation.
        valid &= self.sample(probabilities[0], uv, 2) < .7
        valid &= self.sample(probabilities[1], ur, 2) < .7
        z = k[0, 0]*baseline/np.maximum(disparity, 1e-6)
        xyz = np.column_stack(((uv[:, 0]-k[0, 2])*z/k[0, 0], (uv[:, 1]-k[1, 2])*z/k[1, 1], z))
        valid &= (z > self.min_depth) & (z <= self.cfg['maximum_depth_m'])
        ids = np.flatnonzero(valid)
        if len(ids):
            valid[ids] &= self.correlate(gray[0], gray[1], uv[ids], ur[ids]) >= self.cfg['minimum_patch_correlation']
            valid[ids] &= self.correlate(old['gray'][0], gray[0], tr['left'][ids], uv[ids]) >= self.cfg['minimum_patch_correlation']
        delta = xyz-tr['xyz'] @ relative.T
        if np.count_nonzero(valid) >= self.min_support:
            offset = np.median(delta[valid], axis=0)
            valid &= np.linalg.norm(delta-offset, axis=1) <= self.cfg['rigid_residual_m']
            audit['common_translation_check_m'] = offset.tolist()
        else:
            valid[:] = False
        if np.count_nonzero(valid) < self.min_support:
            valid[:] = False
        ids = np.flatnonzero(valid)
        audit['consistent_tracks'] = len(ids)
        hits = tr['hits'][ids]+1
        trusted = tr['trusted_stamp'][ids].copy()
        confident = (self.sample(probabilities[0], uv[ids], 0) >= .7) & (self.sample(probabilities[1], ur[ids], 0) >= .7)
        trusted[confident] = stamp_ns
        current['tracks'] = dict(xyz=xyz[ids], left=uv[ids], right=ur[ids], hits=hits, trusted_stamp=trusted)
        eligible = hits >= self.cfg['minimum_track_observations']
        for a, b in zip(uv[ids][eligible], ur[ids][eligible]):
            for image, point in zip(result, (a, b)):
                cv2.circle(image, tuple(np.rint(point).astype(int)), self.cfg['restore_radius_px'], 255, -1)
        # Keep confident sky excluded even at the edge of a restored patch.
        for mask, p in zip(result, probabilities):
            mask[p[2] >= .7] = 0
        audit['restored_tracks'] = int(eligible.sum())
        audit['restored_pixels'] = [int(np.count_nonzero((a != 0) & (b == 0))) for a, b in zip(result, masks)]
        if eligible.any():
            audit['maximum_semantic_age_s'] = float(np.max((stamp_ns-trusted[eligible])*1e-9))
        audit['processing_s'] = time.monotonic()-began
        return result, audit

    def remember(self, features, probabilities):
        """Seed only measured stereo points confidently static in BOTH images."""
        if self.state is None:
            return
        s = self.state; k, baseline = s['k'], s['baseline']
        mount = features['base_camera']
        xyz = (features['points']-mount[:3, 3]) @ mount[:3, :3]
        uv = features['keypoints'][:, :2].astype(np.float32)
        ur = uv.copy()
        if len(xyz):
            ur[:, 0] -= k[0, 0]*baseline/xyz[:, 2]
        h, w = s['gray'][0].shape
        valid = np.isfinite(xyz).all(axis=1) & (xyz[:, 2] > self.min_depth) & (xyz[:, 2] <= self.cfg['maximum_depth_m'])
        valid &= (ur[:, 0] >= 5) & (uv[:, 0] < w-5) & (uv[:, 1] >= 5) & (uv[:, 1] < h-5)
        valid &= self.sample(probabilities[0], uv, 0) >= .7
        valid &= self.sample(probabilities[1], ur, 0) >= .7
        ids = np.flatnonzero(valid)
        fresh = dict(xyz=xyz[ids], left=uv[ids], right=ur[ids], hits=np.ones(len(ids),int),
                     trusted_stamp=np.full(len(ids),s['stamp'],np.int64))
        old = s['tracks']
        both = fresh if old is None else {key:np.concatenate((old[key],fresh[key])) for key in fresh}
        # Retain continuity first; bound cost and avoid many tracks on one corner.
        _, index = np.unique(np.floor(both['left']/8).astype(int), axis=0, return_index=True)
        index = np.sort(index)[:self.cfg['maximum_tracks']]
        s['tracks'] = {key:value[index] for key,value in both.items()}
