"""Optional run-local close-range speed profile; geometry is stereo/SLAM only."""
import math


def approach_speed(cruise, xy, entrance, cfg, stop_pose=None):
    """Signed boat-centre distance to the locked entrance plane, in map metres.

    Once inside the plane the slow speed remains active. This is a requested
    velocity profile, not a stop condition or an estimate of actual boat speed.
    """
    if entrance is None or 'near_quay_speed_mps' not in cfg:
        return cruise, None
    centre, inward = entrance['entrance_centre'], entrance['inward_centreline']
    norm = math.hypot(*inward)
    if not math.isfinite(norm) or norm < 1e-9:
        raise ValueError('Invalid observed entrance normal')
    distance = sum((centre[i]-xy[i])*inward[i] for i in (0, 1))/norm
    if not math.isfinite(distance):
        raise ValueError('Non-finite entrance distance')
    close = distance <= cfg['near_quay_distance_m']
    speed = min(cruise, cfg['near_quay_speed_mps']) if close else cruise
    stop_distance = None if stop_pose is None else math.dist(xy[:2], stop_pose[:2])
    final_slow = (stop_distance is not None and 'final_stop_distance_m' in cfg and
                  stop_distance <= cfg['final_stop_distance_m'])
    if final_slow:
        speed = min(speed, cfg['final_stop_speed_mps'])
    return speed, dict(entrance_plane_distance_m=distance, close_range=close,
                      forward_speed_limit_mps=speed, distance_source='locked_stereo_gap_and_SLAM_pose',
                      final_stop_distance_m=stop_distance, final_stop_slow=final_slow)


def tracking_lookahead(speed, cfg):
    if 'tracking_lookahead_time_s' not in cfg:
        return .55
    return max(cfg['tracking_lookahead_min_m'], min(cfg['tracking_lookahead_max_m'],
               abs(speed)*cfg['tracking_lookahead_time_s']))
