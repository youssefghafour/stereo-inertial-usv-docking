"""Small simulation-time counters for the single autonomous sensor preflight."""
import math
import copy

import numpy as np


class RateWindow:
    def __init__(self):
        self.reset(None, None)

    def reset(self, ros_now, mono_now):
        self.start_ros, self.start_mono = ros_now, mono_now
        self.streams = {}

    def receive(self, name, source, ros_now, mono_now):
        if ros_now <= 0:
            return
        if self.start_ros is None:
            self.reset(ros_now, mono_now)
        if source <= self.start_ros:
            return
        d = self.streams.setdefault(name, dict(count=0, advancing=0, nonadvancing=0,
            first_stamp_s=source, last_stamp_s=None, maximum_stamp_gap_s=0.0,
            minimum_source_age_s=ros_now-source, maximum_source_age_s=ros_now-source))
        old = d['last_stamp_s']
        d['count'] += 1
        d['advancing' if old is None or source > old else 'nonadvancing'] += 1
        if old is not None:
            d['maximum_stamp_gap_s'] = max(d['maximum_stamp_gap_s'], source-old)
        d['last_stamp_s'] = source
        d['minimum_source_age_s'] = min(d['minimum_source_age_s'], ros_now-source)
        d['maximum_source_age_s'] = max(d['maximum_source_age_s'], ros_now-source)

    def snapshot(self, ros_now, mono_now):
        seconds = max(0, ros_now-self.start_ros) if self.start_ros is not None else 0
        wall = max(0, mono_now-self.start_mono) if self.start_mono is not None else 0
        streams = {}
        for name, d in self.streams.items():
            span = d['last_stamp_s']-d['first_stamp_s']
            streams[name] = dict(d, rate_per_sim_s=d['count']/seconds if seconds else 0,
                advancing_rate_per_sim_s=d['advancing']/seconds if seconds else 0,
                header_cadence_hz=(d['advancing']-1)/span if span > 0 else None)
        return dict(start_ros_s=self.start_ros, end_ros_s=ros_now, simulation_duration_s=seconds,
                    monotonic_duration_s=wall, real_time_factor=seconds/wall if wall else None,
                    streams=streams)


def valid_camera_info(info, frame):
    if (info.width, info.height) != (640, 480) or info.header.frame_id != frame:
        return False
    k, p = np.array(info.k).reshape(3, 3), np.array(info.p).reshape(3, 4)
    return bool(np.isfinite(k).all() and np.isfinite(p).all() and min(k[0, 0], k[1, 1]) > 0 and
                np.allclose(p[:, :3], k) and np.allclose(info.d, 0) and
                np.allclose(np.array(info.r).reshape(3, 3), np.eye(3)) and np.allclose(p[1:, 3], 0))


def native_camera_info(info, side, baseline):
    """Preserve the adapter's projection correction for the known parallel rig.

    Stonefish's per-camera prototype has Tx=0 on both sides. The existing scene
    builder uses equal CAMERA_RPY and +/- baseline/2 for the two ideal pinholes.
    This is intrinsic/extrinsic calibration, never vessel/world pose metadata.
    """
    if not math.isfinite(baseline) or abs(baseline-0.12) > 1e-5:
        return None
    if not valid_camera_info(info, 'selene/Stereo'+side.capitalize()):
        return None
    tx = -info.p[0]*baseline if side == 'right' else 0.0
    if not (abs(info.p[3]) <= 1e-9 or abs(info.p[3]-tx) <= 1e-9):
        return None
    result = copy.deepcopy(info)
    result.p[3] = tx  # Same metadata correction as stereo_adapter.calibrated_info.
    return result


def valid_stereo_calibration(messages):
    """Check fresh image dimensions/frames against independently cached info."""
    left, right, li, ri = messages
    for image, info, frame in ((left, li, 'selene/StereoLeft'), (right, ri, 'selene/StereoRight')):
        if (image.width, image.height) != (640, 480) or image.header.frame_id != frame:
            return False
        if not valid_camera_info(info, frame):
            return False
    baseline = -ri.p[3]/ri.p[0]
    return bool(np.allclose(li.k, ri.k) and math.isfinite(baseline) and
                abs(baseline-0.12) <= 1e-5 and abs(li.p[3]) <= 1e-9)


def preflight_passes(snapshot, calibration_valid, maximum_image_age=1.5):
    pairs = snapshot['streams'].get('fresh_validated_pairs', {})
    return bool(snapshot['simulation_duration_s'] >= 3.0 and calibration_valid and
                pairs.get('advancing_rate_per_sim_s', 0) >= 5.0 and
                pairs.get('nonadvancing', 0) == 0 and
                0 <= snapshot['end_ros_s']-pairs.get('last_stamp_s', 0) < maximum_image_age)
