"""One observed-map route through pre-dock, the locked gap and final stop."""
import numpy as np

from free_motion import free_plan
from post_pair_docking import refine_post_pair


def plan_complete_route(job, pc, mc, cfg):
    snapshot = job['snapshot']
    # There is no close-range entry submap yet. Retain accumulated-map support;
    # do not label earlier observations as new entry observations.
    empty_entry = dict(snapshot, grid=np.full_like(snapshot['grid'], -1))
    geometry, reason, diagnostics = refine_post_pair(
        snapshot, empty_entry, job['target'], cfg, mc)
    if geometry is None:
        return None, None, dict(reason=reason, boundary_diagnostics=diagnostics)
    poses = [job['start'], job['target']['predock_pose'],
             geometry['gate_crossing_pose'], geometry['internal_dock_pose']]
    legs = []
    for index, (start, goal) in enumerate(zip(poses, poses[1:])):
        leg = free_plan(start, goal, snapshot, pc, mc, job['planner_cfg'])
        if leg is None:
            return None, geometry, dict(reason='complete_route_leg_infeasible', leg=index,
                                       start=list(start), goal=list(goal))
        legs.append(leg)
    path = np.vstack([p['path'] if i == 0 else p['path'][1:] for i, p in enumerate(legs)])
    segments, direction_sequence, indices = [], [], [0]
    offset = 0
    for leg in legs:
        segments.extend(dict(segment, start_index=segment['start_index']+offset,
                             end_index=segment['end_index']+offset) for segment in leg['segments'])
        offset += len(leg['path'])-1
        indices.append(offset)
        for direction in leg['direction_sequence']:
            if not direction_sequence or direction != direction_sequence[-1]:
                direction_sequence.append(direction)
    plan = dict(path=path, segments=segments, direction_sequence=direction_sequence,
        length_m=sum(p['length_m'] for p in legs), clearance_m=min(p['clearance_m'] for p in legs),
        reverse_distance_m=sum(p['reverse_distance_m'] for p in legs),
        cost=sum(p['cost'] for p in legs), curvature_per_m=None, gear_changes=0,
        map_generation=snapshot['generation'], planner='single_staged_holonomic_route',
        recovery_active=False, stage_indices=indices, stage_poses=[list(p) for p in poses])
    return plan, geometry, dict(reason=None, boundary_diagnostics=diagnostics,
        geometry_source='accumulated_stereo_map_before_local_control',
        stage_clearances_m=[p['clearance_m'] for p in legs])
