"""Finite Reeds-Shepp-style F/R primitive search, not a complete RS solver.

Forward CSC candidates are preferred. Optional F prefix + one bounded R arc
or straight + forward CSC + forward final leg. No reverse at the entrance.
Rear free space is assumed from the static map, never from front stereo.
"""
import json
import math

import numpy as np
from stage_timing import measured, stage

from mapped_berth_geometry import ROOT, csc_paths, certify_path, plan as forward_plan, wrap


def configuration():
    c = json.loads((ROOT/'config/mapped_reverse_alignment.json').read_text())
    if (not c['known_static_reverse_region_assumed'] or not c['no_dynamic_or_unknown_rear_obstacles_assumed'] or
            c['minimum_reverse_map_clearance_m'] < .25 or c['maximum_reverse_distance_m'] > 2. or
            c['maximum_reverse_speed_mps'] > .10 or c['maximum_gear_changes'] > 2):
        raise ValueError('Reverse is restricted to the explicit ideal static-map simulation assumptions')
    return c


def primitive(start, direction, curvature, distance, step):
    """Integrate dx=v*cos(yaw), dy=v*sin(yaw), dyaw=v*curvature."""
    count = max(1,math.ceil(distance/step))
    signed = direction*distance/count
    pose = np.asarray(start,float).copy()
    rows = [pose.copy()]
    for _ in range(count):
        yaw = pose[2]
        if abs(curvature)>1e-12:
            target = yaw+curvature*signed
            pose += [(math.sin(target)-math.sin(yaw))/curvature,
                     (math.cos(yaw)-math.cos(target))/curvature,curvature*signed]
        else:
            pose += [signed*math.cos(yaw),signed*math.sin(yaw),0]
        rows.append(pose.copy())
    return np.array(rows)


def assemble(parts, name):
    path = parts[0][1].copy()
    segments = [dict(start_index=0,end_index=len(path)-1,direction=parts[0][0],label=parts[0][2])]
    for direction,points,label in parts[1:]:
        assert np.linalg.norm(points[0,:2]-path[-1,:2])<1e-8 and abs(wrap(points[0,2]-path[-1,2]))<1e-8
        start = len(path)-1
        path = np.vstack((path,points[1:]))
        if segments[-1]['direction']==direction:
            segments[-1]['end_index']=len(path)-1
            segments[-1]['label']+='+'+label
        else:
            segments.append(dict(start_index=start,end_index=len(path)-1,direction=direction,label=label))
    return dict(word=name,path=path,segments=segments,direction_sequence=[s['direction'] for s in segments],
                gear_changes=len(segments)-1,kind='bounded_signed_primitives')


def self_intersects(path):
    a,b = path[:-1,:2],path[1:,:2]
    keep = np.linalg.norm(b-a,axis=1)>1e-9
    a,b = a[keep],b[keep]
    for i in range(len(a)-2):
        # Non-adjacent segment crossings or collinear retracing are rejected.
        c,d = a[i+2:],b[i+2:]
        u,v = b[i]-a[i],d-c
        cross = lambda x,y:x[...,0]*y[...,1]-x[...,1]*y[...,0]
        t1,t2 = cross(u,c-a[i]),cross(u,d-a[i])
        t3,t4 = cross(v,a[i]-c),cross(v,b[i]-c)
        overlap = np.all(np.maximum(np.minimum(a[i],b[i]),np.minimum(c,d)) <=
                         np.minimum(np.maximum(a[i],b[i]),np.maximum(c,d))+1e-10,axis=1)
        if np.any(overlap & (t1*t2<=1e-20) & (t3*t4<=1e-20)):
            return True
    return False


def segment_stats(points):
    angle = np.abs(np.arctan2(np.sin(np.diff(points[:,2])),np.cos(np.diff(points[:,2]))))
    arc = np.linalg.norm(np.diff(points[:,:2],axis=0),axis=1)
    curved = angle>1e-8
    arc[curved]*=angle[curved]/(2*np.sin(angle[curved]/2))
    curvature = np.divide(angle,arc,out=np.zeros_like(angle),where=arc>1e-10)
    return float(arc.sum()),float(curvature.max()) if len(curvature) else 0.,float(angle.sum())


@measured('candidate_selection')
def assess(candidate, collision, obstacles, pc, cfg, planner_limit=.45):
    distances = {1:0.,-1:0.}
    maximum_curvature = heading_travel = 0.
    for segment in candidate['segments']:
        points = candidate['path'][segment['start_index']:segment['end_index']+1]
        length,curvature,heading = segment_stats(points)
        distances[segment['direction']]+=length
        maximum_curvature=max(maximum_curvature,curvature)
        heading_travel+=heading
    candidate.update(forward_distance_m=distances[1],reverse_distance_m=distances[-1],
        length_m=sum(distances.values()),maximum_curvature_per_m=maximum_curvature,
        total_heading_change_rad=heading_travel,minimum_forward_clearance_m=None,
        minimum_reverse_map_clearance_m=None,minimum_clearance_m=None,total_cost=None,
        valid=False,rejection_reason=None,collision_checked=False)
    reject = None
    if candidate['length_m']>cfg['maximum_path_length_m']:
        reject='excessive_path_length'
    elif heading_travel>cfg['maximum_total_heading_change_rad']:
        reject='looping_heading_travel'
    elif distances[-1]>cfg['maximum_reverse_distance_m']+1e-9:
        reject='reverse_distance_limit'
    elif candidate['gear_changes']>cfg['maximum_gear_changes'] or candidate['direction_sequence'].count(-1)>1:
        reject='gear_or_reverse_segment_limit'
    elif candidate['segments'][-1]['direction']!=1:
        reject='final_approach_not_forward'
    elif maximum_curvature>planner_limit+1e-9:
        reject='planner_curvature_limit'
    elif self_intersects(candidate['path']):
        reject='self_intersection_or_retracing'
    if reject:
        candidate['rejection_reason']=reject
        return candidate
    clearances=[]; reverse=[]; forward=[]; certificates=[]
    for segment in candidate['segments']:
        points=candidate['path'][segment['start_index']:segment['end_index']+1].copy()
        # A rectangular full hull is invariant under pi. Virtual forward yaw
        # validates reverse kinematics without changing the physical footprint.
        if segment['direction']<0:
            points[:,2]+=math.pi
            map_check=certify_path(points,collision,np.empty((0,2)),pc,0.,planner_limit,cfg['minimum_reverse_map_clearance_m'])
            reverse.append(map_check['minimum_clearance_m'])
            certificates.append(dict(direction=-1,source='known_map_only',**map_check))
        checked=certify_path(points,collision,obstacles,pc,.01,planner_limit,.20)
        certificates.append(dict(direction=segment['direction'],source='map_and_observed_front_points',**checked))
        clearances.append(checked['minimum_clearance_m'])
        if segment['direction']>0:
            forward.append(checked['minimum_clearance_m'])
    candidate.update(collision_checked=True,minimum_clearance_m=min(clearances),
        minimum_forward_clearance_m=min(forward),minimum_reverse_map_clearance_m=min(reverse) if reverse else None,
        certificates=certificates)
    candidate['total_cost']=(distances[1]+cfg['reverse_distance_cost']*distances[-1]+
        cfg['gear_change_cost']*candidate['gear_changes']+
        cfg['clearance_cost']/max(.01,min(clearances))+
        cfg['heading_error_cost']*float(np.mean(np.abs(np.arctan2(np.sin(candidate['path'][:,2]-math.pi),np.cos(candidate['path'][:,2]-math.pi))))))
    candidate['valid']=all(c['valid'] for c in certificates)
    candidate['rejection_reason']=None if candidate['valid'] else 'full_hull_map_or_observed_obstacle_clearance'
    return candidate


@measured('candidate_generation')
def plan_signed(start, berth, collision, obstacles, pc, audit=False, allow_reverse=True):
    cfg=configuration()
    radius=1/.45  # Unchanged reserved planner curvature; hard controller is .50.
    _,old=forward_plan(start,berth,collision,obstacles,pc)
    candidates=[]
    for item in old:
        candidate=assemble([(1,item['path'],'forward_to_pre_dock_and_final')],item['word'])
        candidate['pre_dock_pose']=berth['pre_dock_pose']
        candidates.append(assess(candidate,collision,obstacles,pc,cfg))
    forwards=[c for c in candidates if c['valid']]
    if (forwards and not audit) or not allow_reverse:
        with stage('candidate_selection'):
            return (min(forwards,key=lambda c:c['total_cost']) if forwards else None),candidates
    pre,goal=berth['pre_dock_pose'],berth['final_standoff_pose']
    final=np.linspace(pre,goal,max(2,math.ceil(math.dist(pre[:2],goal[:2])/pc['path_step_m'])+1))
    for length in cfg['forward_prefix_distances_m']:
        for curvature in ([0.] if length==0 else [-.45,0.,.45]):
            prefix=primitive(start,1,curvature,length,pc['path_step_m']) if length else np.array([start],float)
            for reverse_length in cfg['reverse_distances_m']:
                for reverse_curvature in [-.45,0.,.45]:
                    back=primitive(prefix[-1],-1,reverse_curvature,reverse_length,pc['path_step_m'])
                    for word,connector,_ in csc_paths(back[-1],pre,radius,pc['path_step_m']):
                        parts=([(1,prefix,'initial_forward_alignment')] if length else [])
                        parts += [(-1,back,'bounded_reverse_alignment'),(1,connector,'forward_pre_dock'),(1,final,'forward_final')]
                        candidate=assemble(parts,f'F{length:g}:{curvature:g}/R{reverse_length:g}:{reverse_curvature:g}/{word}/S')
                        candidate['pre_dock_pose']=pre
                        candidates.append(assess(candidate,collision,obstacles,pc,cfg))
    with stage('candidate_selection'):
        valid=forwards or [c for c in candidates if c['valid']]
        return (min(valid,key=lambda c:c['total_cost']) if valid else None),candidates


def remaining_clearance(candidate, index, collision, obstacles, pc, epsilon):
    """Fresh runtime check, with stricter map-only clearance on every R part."""
    raw=math.inf; reverse_map=None; safe=True
    for segment in candidate['segments']:
        if segment['end_index']<index:
            continue
        points=candidate['path'][max(index,segment['start_index']):segment['end_index']+1]
        clearance=collision.clearance(points,obstacles)
        raw=min(raw,clearance)
        safe &= clearance+epsilon>=pc['safety_margin_m']
        if segment['direction']<0:
            value=collision.clearance(points,np.empty((0,2)))
            reverse_map=value if reverse_map is None else min(reverse_map,value)
            safe &= value+epsilon>=configuration()['minimum_reverse_map_clearance_m']
    return dict(raw_clearance_m=raw,reverse_map_clearance_m=reverse_map,safe=bool(safe))
