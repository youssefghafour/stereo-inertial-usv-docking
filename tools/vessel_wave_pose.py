"""Capture-time registration helpers; no ROS, truth, GPS or controller input."""
import bisect
import copy
import math

import numpy as np
from scipy.spatial.transform import Rotation, Slerp


def capture_pose(history, source, maximum_gap_s):
    """Interpolate a measured SE(3) bracket; never extrapolate startup poses."""
    audit = dict(source_stamp_s=float(source), method='SE3_capture_interpolation')
    if not history or not math.isfinite(source):
        return None, dict(audit, reason='capture_pose_history_unavailable')
    stamps = [float(p['stamp_s']) for p in history]
    if any(b <= a for a, b in zip(stamps, stamps[1:])):
        return None, dict(audit, reason='capture_pose_history_not_advancing')
    i = bisect.bisect_left(stamps, source)
    if i < len(stamps) and stamps[i] == source:
        lo = hi = i
    elif i == 0 or i == len(stamps):
        return None, dict(audit, reason='capture_pose_not_bracketed',
                          first_pose_stamp_s=stamps[0], last_pose_stamp_s=stamps[-1])
    else:
        lo, hi = i-1, i
    gap = stamps[hi]-stamps[lo]
    audit.update(pose_bracket_stamps_s=[stamps[lo], stamps[hi]], bracket_gap_s=gap)
    if not 0 <= gap <= maximum_gap_s:
        return None, dict(audit, reason='capture_pose_bracket_too_wide')
    a, b = history[lo], history[hi]
    xyz = np.asarray([a['position'], b['position']], float)
    quat = np.asarray([a['quaternion'], b['quaternion']], float)
    if (not np.isfinite(xyz).all() or not np.isfinite(quat).all() or
            np.any(np.abs(np.linalg.norm(quat, axis=1)-1) > .01)):
        return None, dict(audit, reason='capture_pose_invalid')
    fraction = (source-stamps[lo])/gap if gap else 0.
    r = (Slerp([0., gap], Rotation.from_quat(quat))([source-stamps[lo]])[0]
         if gap else Rotation.from_quat(quat[0]))
    result = copy.deepcopy(a)
    result.update(stamp_s=float(source), position=((1-fraction)*xyz[0]+fraction*xyz[1]).tolist(),
                  quaternion=r.as_quat().tolist(), yaw=float(r.as_euler('xyz')[2]))
    for key in ('speed_mps', 'forward_speed_mps'):
        if key in a and key in b:
            result[key] = (1-fraction)*a[key]+fraction*b[key]
    audit.update(reason='accepted', interpolation_fraction=fraction)
    result['capture_interpolation'] = copy.deepcopy(audit)
    return result, audit


def height_audit(depth, intrinsic, camera, pose, good, config):
    """Describe the existing band in its actual map frame; change no filters."""
    v, u = np.indices(depth.shape)
    k = np.asarray(intrinsic)
    r = Rotation.from_quat(pose['quaternion']).as_matrix()
    x = camera[0]+depth
    y = camera[1]-(u-k[0, 2])*depth/k[0, 0]
    z = camera[2]-(v-k[1, 2])*depth/k[1, 1]
    h = r[2, 0]*x+r[2, 1]*y+r[2, 2]*z+pose['position'][2]
    valid = np.isfinite(depth) & (depth > 0)
    low, high = config['minimum_height_m'], config['maximum_height_m']
    return dict(height_reference='map_z', height_band_m=[low, high],
                input_valid_depth_pixels=int(valid.sum()),
                below_height_band=int(np.sum(valid & (h < low))),
                above_height_band=int(np.sum(valid & (h > high))),
                inside_height_band=int(np.sum(valid & (h >= low) & (h <= high))),
                retained_after_all_filters=int(np.sum(good)),
                pose_stamp_s=float(pose['stamp_s']),
                pose_z_m=float(pose['position'][2]),
                pose_roll_pitch_deg=Rotation.from_matrix(r).as_euler('xyz', degrees=True)[:2].tolist())
