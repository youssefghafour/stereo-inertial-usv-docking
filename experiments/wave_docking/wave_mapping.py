"""Wave-only confirmation of measured endpoints before persistent mapping.

Inputs already passed semantic/stereo/height filtering and capture-time SE(3)
registration. Vote in that fixed map frame, never across raw camera frames.
An unconfirmed endpoint casts no free ray. Confirmed history behind the boat
is retained by ObservedMap; old votes cannot confirm a new observation.
"""
from collections import deque
import math

import numpy as np
from scipy.spatial import cKDTree

from incremental_mock_mapping import ObservedMap


class ConfirmedObservedMap(ObservedMap):
    def __init__(self, cfg, confirmation):
        super().__init__(cfg)
        self.required = int(confirmation.get('map_confirmation_observations', 3))
        self.window_s = float(confirmation.get('map_confirmation_window_s', 1.5))
        self.radius_m = float(confirmation.get('map_confirmation_radius_m', .10))
        if self.required < 2 or not (0 < self.window_s < math.inf and
                                      0 < self.radius_m < math.inf):
            raise ValueError('Invalid map observation confirmation settings')
        self.history = deque()
        self.last_input_source = -math.inf
        self.confirmation_audit = {}
        self.last_supported_points = np.empty((0, 2))

    def integrate(self, camera_xy, endpoints_xy, source_stamp):
        points = np.asarray(endpoints_xy, dtype=float)
        self.last_supported_points = np.empty((0, 2))
        self.confirmation_audit = dict(source_stamp_s=float(source_stamp),
            input_points=len(points), supported_points=0, past_observations=0,
            required_observations=self.required, window_s=self.window_s,
            radius_m=self.radius_m, reason='inactive_or_repeated_source')
        if (self.activation_stamp is None or not math.isfinite(source_stamp) or
                source_stamp <= max(self.activation_stamp, self.last_input_source)):
            return False
        if (points.ndim != 2 or points.shape[1] != 2 or
                not np.isfinite(points).all() or not np.isfinite(camera_xy).all()):
            raise ValueError('Invalid map-frame stereo endpoints')
        self.last_input_source = source_stamp
        while self.history and source_stamp-self.history[0][0] > self.window_s:
            self.history.popleft()
        # Hundreds of pixels in one exposure still count as ONE observation.
        votes = np.ones(len(points), dtype=np.int32)
        for _, tree in self.history:
            distances = tree.query(points, distance_upper_bound=self.radius_m)[0]
            votes += np.isfinite(distances)
        supported = votes >= self.required
        self.last_supported_points = points[supported].copy()
        self.confirmation_audit.update(supported_points=int(supported.sum()),
            past_observations=len(self.history),
            maximum_vote_count=int(votes.max()) if len(votes) else 0,
            reason='confirmed' if supported.any() else 'awaiting_independent_observations')
        if len(points):
            # Deduplicate only the search index. Integrate original current
            # endpoints, not averaged, snapped or old obstacle positions.
            self.history.append((source_stamp, cKDTree(np.unique(points, axis=0))))
        return super().integrate(camera_xy, self.last_supported_points, source_stamp)
