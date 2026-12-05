"""Coherent visual landmarks and close-range entry geometry, without a site map.

Initial metric target is a robust ROI depth on the detection centre bearing.
It is a visual quay candidate, not a verified entrance. Only entry-submap stereo
geometry may later identify boundaries and refine that same persistent ID.
"""
import copy
import math
import numpy as np
from scipy.spatial.transform import Rotation
from berth_path_demo import select_detection
from incremental_mock_mapping import ObservedMap, observed_entrances, project_point
from mapped_berth_geometry import wrap

PHASES = ('GPS_APPROACH', 'MOCK_SLAM_OVERLAP', 'VISUAL_BERTH_SELECTION',
          'COARSE_PRE_DOCK_PLANNING', 'PRE_DOCK_ALIGNMENT', 'ENTRY_MAPPING',
          'ENTRANCE_GEOMETRY_REFINEMENT', 'INTERNAL_ENTRY_PLANNING',
          'INTERNAL_DOCKING', 'GOAL_HOLD')
CAMERA = np.array([.596, .06, .23])


def coherence(job, last_source, now):
    """Validate source coherence, not the age of static map-frame information."""
    rgb, depth, pose = job['rgb_stamp'], job['depth_stamp'], job['pose']['stamp_s']
    details = dict(rgb_stamp_s=rgb, depth_stamp_s=depth, pose_stamp_s=pose,
                   result_age_s=now-rgb, depth_age_s=now-depth,
                   pose_capture_offset_s=pose-rgb, rgb_depth_offset_s=rgb-depth,
                   map_generation=job['map_generation'])
    if not all(math.isfinite(v) for v in (rgb, depth, pose, now)):
        return 'nonfinite_timestamp', details
    if abs(rgb-depth) > .001:
        return 'rgb_depth_source_mismatch', details
    if abs(pose-rgb) > .10:
        return 'capture_pose_timestamp_mismatch', details
    if rgb <= job['activation_stamp']:
        return 'captured_before_mapping_activation', details
    if rgb <= last_source:
        return 'out_of_order_or_duplicate_result', details
    k = np.asarray(job['k'])
    if k.shape != (3, 3) or not np.isfinite(k).all() or min(k[0, 0], k[1, 1]) <= 0:
        return 'invalid_camera_calibration', details
    return None, details


def coarse_target(detection, job, pc, standoff):
    depth, k = job['depth'], job['k']
    x1, y1, x2, y2 = detection['xyxy']
    h, w = depth.shape
    lo_x, hi_x = max(0, int(x1)), min(w, math.ceil(x2))
    lo_y, hi_y = max(0, int(y1)), min(h, math.ceil(y2))
    if hi_x <= lo_x or hi_y <= lo_y:
        return None, 'empty_detection_roi'
    values = depth[lo_y:hi_y, lo_x:hi_x]
    valid = job['good'][lo_y:hi_y, lo_x:hi_x] & np.isfinite(values)
    valid &= (values >= pc['minimum_depth_m']) & (values <= pc['maximum_depth_m'])
    values = values[valid]
    if not len(values):
        return None, 'target_depth_unavailable'
    median = float(np.median(values)); mad = float(np.median(abs(values-median)))
    values = values[abs(values-median) <= max(.15, 3*1.4826*mad)]
    percent = 100*len(values)/((hi_x-lo_x)*(hi_y-lo_y))
    if len(values) < pc['minimum_boundary_pixels'] or percent < pc['minimum_valid_depth_percentage']:
        return None, 'insufficient_supported_roi_depth'
    z = float(np.median(values))
    u, v = (x1+x2)/2, (y1+y2)/2
    optical_ray_body = np.array([1., -(u-k[0, 2])/k[0, 0], -(v-k[1, 2])/k[1, 1]])
    body = CAMERA+z*optical_ray_body
    rotation = Rotation.from_quat(job['pose']['quaternion']).as_matrix()
    position = rotation@body+job['pose']['position']
    camera_map = rotation@CAMERA+job['pose']['position']
    inward = position[:2]-camera_map[:2]
    length = np.linalg.norm(inward)
    if length < .1:
        return None, 'degenerate_coarse_direction'
    inward /= length
    heading = math.atan2(inward[1], inward[0])
    predock = None  # RGB/depth selects a search region, never a physical gap centre.
    return dict(position=position.tolist(), coarse_position=position.tolist(),
        # Kept separate: entrance_centre is UNKNOWN until entry refinement.
        entrance_centre=None, heading=heading, predock_pose=predock,
        confidence=detection['confidence'], selected_detection=copy.deepcopy(detection),
        bearing_rad=math.atan2(-(u-k[0, 2]), k[0, 0]), centre_pixel=[u, v],
        stereo_optical_z_m=z, stereo_euclidean_range_m=float(np.linalg.norm(z*optical_ray_body)),
        valid_depth_pixels=len(values), valid_depth_percent=percent,
        range_mad_m=mad, capture_pose=copy.deepcopy(dict(job['pose'])),
        capture_stamp_s=job['rgb_stamp'], calibration_k=np.asarray(k).tolist(),
        semantics='unverified visual quay candidate; no entrance boundaries inferred from box'), None


def box_iou(a, b):
    x1, y1 = max(a[0], b[0]), max(a[1], b[1])
    x2, y2 = min(a[2], b[2]), min(a[3], b[3])
    overlap = max(0, x2-x1)*max(0, y2-y1)
    area = lambda q:max(0, q[2]-q[0])*max(0, q[3]-q[1])
    return overlap/max(1e-9, area(a)+area(b)-overlap)


class VisualLandmark:
    """One stable ID; an offscreen target is never deleted or reselected."""
    def __init__(self, cfg, pc):
        self.cfg, self.pc = cfg, pc
        self.items = {}; self.locked_id = None; self.last_source = -math.inf

    def target(self):
        return copy.deepcopy(self.items.get(self.locked_id))

    def observe(self, detections, job, now):
        failure, info = coherence(job, self.last_source, now)
        if failure:
            return dict(discard_reason=failure, **info)
        self.last_source = job['rgb_stamp']
        if self.locked_id is None:
            candidates, rejected = [], []
            for detection in detections:
                if detection['confidence'] < self.pc['confidence_threshold']:
                    continue
                target, reason = coarse_target(detection, job, self.pc, self.cfg['predock_standoff_m'])
                if target:
                    candidates.append(target)
                else:
                    rejected.append(dict(detection_index=detection['index'], reason=reason))
            selected, tied = select_detection(candidates, self.pc['tie_tolerance'], self.pc['random_seed'])
            if selected is None:
                return dict(discard_reason='no_supported_visual_target', rejected=rejected, **info)
            target = candidates[selected]
            self.locked_id = 'visual_berth_001'
            target.update(berth_id=self.locked_id, first_observation_stamp=job['rgb_stamp'],
                last_observation_stamp=job['rgb_stamp'], observation_count=1,
                raw_box=target['selected_detection']['xyxy'], locked=True,
                tie_seed=self.pc['random_seed'] if len(tied)>1 else None,
                geometry_refined=False)
            self.items[self.locked_id] = target
            return dict(discard_reason=None, newly_locked=True, matched=True, in_image=True,
                        selected_id=self.locked_id, **info)
        target = self.items[self.locked_id]
        pixel = project_point(target['coarse_position'][:2], job['pose'], job['k'], CAMERA,
                              height=target['coarse_position'][2])
        in_image = pixel is not None and 0 <= pixel[0] < 640 and 0 <= pixel[1] < 480
        matched = []
        if in_image:
            predicted_bearing = math.atan2(-(pixel[0]-job['k'][0, 2]), job['k'][0, 0])
            for d in detections:
                x1, y1, x2, y2 = d['xyxy']
                bearing = math.atan2(-((x1+x2)/2-job['k'][0, 2]), job['k'][0, 0])
                overlap = box_iou(d['xyxy'], target['raw_box'])
                projected_inside = x1 <= pixel[0] <= x2 and y1-12 <= pixel[1] <= y2+12
                if abs(wrap(bearing-predicted_bearing)) <= math.radians(8) and (overlap >= .25 or projected_inside):
                    matched.append((overlap, d))
        if matched:
            d = max(matched, key=lambda pair:pair[0])[1]
            measurement,_=coarse_target(d,job,self.pc,self.cfg['predock_standoff_m'])
            target['latest_camera_coarse_position']=measurement['coarse_position'] if measurement else None
            target.update(last_observation_stamp=job['rgb_stamp'], observation_count=target['observation_count']+1,
                          raw_box=d['xyxy'], latest_confidence=d['confidence'])
        return dict(discard_reason=None, newly_locked=False, matched=bool(matched), in_image=bool(in_image),
                    selected_id=self.locked_id, stored_target_available=True, **info)

    def set_gap(self, gap):
        target=self.items[self.locked_id]
        if target.get('coarse_gap') is not None:
            return False  # A later detection/planner result cannot replace this map lock.
        stored=copy.deepcopy(gap)
        target.update(coarse_gap=stored,predock_pose=copy.deepcopy(stored['predock_pose']),
            position=[*stored['entrance_centre'],target['coarse_position'][2]],
            entrance_centre=copy.deepcopy(stored['entrance_centre']),heading=stored['inward_heading_rad'])
        return True

    def refine(self, geometry):
        target = self.items[self.locked_id]
        target.update(geometry=copy.deepcopy(geometry), entrance_centre=copy.deepcopy(target.get('coarse_gap',geometry)['entrance_centre']),
                      estimated_width_m=geometry['entrance_width_m'], geometry_refined=True)


def start_entry_submap(cfg, stamp):
    submap = ObservedMap(cfg)
    submap.activate(stamp)
    return submap


def fused_observed_maps(accumulated, entry):
    """Known occupancy union, with unknown preserved; no obstacle removal."""
    result = dict(accumulated, grid=accumulated['grid'].copy())
    if entry is not None:
        assert result['grid'].shape == entry['grid'].shape and result['meta'] == entry['meta']
        grid = result['grid']; other = entry['grid']
        grid[(grid < 0) & (other == 0)] = 0
        grid[other > 0] = 100
        result['entry_generation'] = entry['generation']
    return result


def refine_entry(points, snapshot, target, boat_xy, cfg, pc, mc):
    """Use entry-era observations only; tie a geometric gap to the locked ray."""
    candidates, line = observed_entrances(points, np.asarray(boat_xy), cfg)
    if line is None or not candidates:
        return None, 'two_supported_lateral_boundaries_not_observed'
    selected = []
    coarse = np.asarray(target['coarse_position'][:2])
    for c in candidates:
        centre = np.array(c['entrance_centre'])
        inward = np.array([math.cos(c['heading']), math.sin(c['heading'])])
        lateral = np.array([-inward[1], inward[0]])
        lateral_error = abs(np.dot(coarse-centre, lateral))
        # Coarse depth may be a return behind the empty entrance; that is allowed.
        axial = np.dot(coarse-centre, inward)
        if lateral_error <= c['estimated_width_m']/2 and -.75 <= axial <= 4.:
            selected.append((lateral_error, c))
    if not selected:
        return None, 'observed_gap_does_not_match_locked_target_bearing'
    _, c = min(selected, key=lambda pair:pair[0])
    centre = np.array(c['entrance_centre']); heading = c['heading']
    inward = np.array([math.cos(heading), math.sin(heading)])
    lateral = np.array([-inward[1], inward[0]])
    width = c['estimated_width_m']
    p = np.asarray(points)
    relative = p-centre
    x, y = relative@inward, relative@lateral
    # A visible rear surface must have actual points across the opening, not
    # merely a rear line extrapolated from neighbouring bays.
    rear_plane = float(np.dot(line['centre']-centre, inward))
    mask = (abs(x-rear_plane) <= cfg['line_inlier_distance_m']) & (abs(y) <= width*.35)
    rear_visible = bool(mask.sum() >= 8 and np.ptp(y[mask]) >= min(.4, width*.4)) if mask.any() else False
    rear_depth = float(np.median(x[mask])) if rear_visible else None
    if rear_visible:
        internal_depth = rear_depth-mc['hull_half_length_m']-cfg['desired_final_bow_gap_m']
        method = 'observed_rear_boundary'
    else:
        internal_depth = cfg['internal_entry_depth_m']
        method = 'configured_internal_entry_depth_m'
    if internal_depth <= cfg['gate_crossing_depth_m']:
        return None, 'observed_space_too_shallow_for_staged_internal_goal'
    goal = centre+internal_depth*inward
    gate = centre+cfg['gate_crossing_depth_m']*inward
    # Describe the observed internal corridor without labelling unknown as free.
    grid = snapshot['grid']; r = snapshot['meta']['resolution']; origin = np.array(snapshot['meta']['origin'][:2])
    xx, yy = np.meshgrid(np.arange(0, internal_depth+r/2, r), np.arange(-width/2, width/2+r/2, r))
    samples = centre+xx.ravel()[:, None]*inward+yy.ravel()[:, None]*lateral
    cells = np.floor((samples-origin)/r).astype(int)
    inside = np.all((cells >= 0) & (cells < grid.shape[::-1]), axis=1)
    values = np.full(len(cells), -1); indices = cells[inside]; values[inside]=grid[indices[:, 1], indices[:, 0]]
    corridor = {name:int(np.sum(mask)) for name,mask in [('free',values==0),('occupied',values>0),('unknown',values<0)]}
    return dict(berth_id=target['berth_id'], entrance_centre=centre.tolist(), entrance_width_m=width,
        left_entrance_boundary=(centre+width/2*lateral).tolist(), right_entrance_boundary=(centre-width/2*lateral).tolist(),
        inward_heading_rad=heading, inward_centreline=inward.tolist(),
        rear_boundary_visible=rear_visible, rear_boundary_depth_m=rear_depth,
        rear_boundary_points=int(mask.sum()), internal_goal_method=method,
        internal_entry_depth_m=internal_depth, desired_final_bow_gap_m=cfg['desired_final_bow_gap_m'],
        predock_pose=target['predock_pose'], gate_crossing_pose=[*gate,heading], internal_dock_pose=[*goal,heading],
        observed_internal_corridor=corridor, boundary_support=c['boundary_support'], surface_fit=c['surface_fit'],
        entry_map_generation=snapshot['generation'], entry_source_stamp=snapshot['source_stamp']), None


def occupied_points(snapshot):
    y, x = np.nonzero(snapshot['grid'] > 0)
    return np.column_stack((x+.5, y+.5))*snapshot['meta']['resolution']+np.array(snapshot['meta']['origin'][:2])


def boundary_fit(points, outward, toward_gap, resolution, cfg, expected=None):
    """Fit the free-facing edge, not the centre of a thick occupied component."""
    points = np.asarray(points)
    record = dict(occupied_support_cells=len(points), fitted_length_m=0., orientation_deg=None,
                  distance_from_expected_m=None, parallelism_difference_deg=None, rejection=None)
    if len(points) < 10:
        record['rejection']='support_cells_below_10'; return None, record
    lateral=np.array([-outward[1],outward[0]])
    a,b=points@outward,points@lateral
    bins=np.floor(a/resolution).astype(int)
    edge=np.array([points[np.flatnonzero(bins==i)[np.argmax(toward_gap*b[bins==i])]] for i in np.unique(bins)])
    if len(edge)<3:
        record['rejection']='fewer_than_three_longitudinal_bins'; return None,record
    centre=edge.mean(axis=0)
    for _ in range(2):
        _,_,v=np.linalg.svd(edge-centre,full_matrices=False);axis=v[0]
        if axis@outward<0:axis=-axis
        normal=np.array([-axis[1],axis[0]])
        residual=(edge-centre)@normal
        med=np.median(residual);mad=np.median(abs(residual-med))
        keep=abs(residual-med)<=max(cfg['line_inlier_distance_m'],3*1.4826*mad)
        edge=edge[keep];centre=edge.mean(axis=0)
    length=float(np.ptp(edge@axis));angle=math.degrees(math.acos(np.clip(axis@outward,-1,1)))
    tip=centre+(np.percentile(edge@axis,95)-centre@axis)*axis
    record.update(fitted_length_m=length,orientation_deg=math.degrees(math.atan2(axis[1],axis[0])),
                  parallelism_difference_deg=angle,residual_m=float(np.sqrt(np.mean(((edge-centre)@normal)**2))))
    if expected is not None:
        record['distance_from_expected_m']=float(abs((centre-np.array(expected['centre']))@np.array(expected['normal'])))
    if record['residual_m']>cfg['line_inlier_distance_m']:record['rejection']='residual_exceeds_existing_line_tolerance'
    elif length<.6:record['rejection']='fitted_length_below_0.6_m'
    elif angle>cfg['gap_parallelism_deg']:record['rejection']='boundary_orientation_inconsistent'
    if record['rejection']:return None,record
    result=dict(centre=centre.tolist(),outward=axis.tolist(),normal=normal.tolist(),tip=tip.tolist(),
                length_m=length,support=record,source='accumulated_observed_cells')
    return result,record


def gap_geometry(left,right,target,snapshot,cfg):
    outward=np.array(left['outward'])+right['outward'];outward/=np.linalg.norm(outward)
    inward=-outward;lateral=np.array([-outward[1],outward[0]])
    tips=np.array([left['tip'],right['tip']]);centre=tips.mean(axis=0)
    heading=math.atan2(inward[1],inward[0]);width=float(abs((tips[1]-tips[0])@lateral))
    return dict(berth_id=target['berth_id'],entrance_centre=centre.tolist(),entrance_width_m=width,
        left_entrance_boundary=left['tip'],right_entrance_boundary=right['tip'],boundaries=[left,right],
        inward_heading_rad=heading,inward_centreline=inward.tolist(),
        predock_pose=[*(centre-cfg['predock_standoff_m']*inward),heading],
        map_generation=snapshot['generation'],source_stamp=snapshot['source_stamp'])


def find_coarse_gap(snapshot,target,cfg,_front_cut=.5,_line=None):
    """Split observed protrusions, fit their inner edges, pair adjacent structures."""
    from scipy.ndimage import label
    from incremental_mock_mapping import robust_quay
    points=occupied_points(snapshot);raw=np.asarray(target['coarse_position'][:2])
    camera=np.array(target['capture_pose']['position'][:2])
    local=points[np.linalg.norm(points-raw,axis=1)<=cfg['gap_search_radius_m']]
    line=robust_quay(local,camera,cfg) if _line is None else _line
    audit=dict(region_occupied_cells=len(local),front_cut_m=_front_cut,components=[],pairs=[],back_line=None)
    if line is None:return None,dict(audit,rejection='no_accumulated_back_line')
    audit['back_line']={k:np.asarray(v).tolist() if isinstance(v,np.ndarray) else v for k,v in line.items()}
    # The existing .5 m rear-line exclusion separates fingers joined at the quay.
    front=local[((local-line['centre'])@line['normal']>_front_cut)&((local-line['centre'])@line['normal']<4.)]
    grid=snapshot['grid'];res=snapshot['meta']['resolution'];origin=np.array(snapshot['meta']['origin'][:2])
    mask=np.zeros(grid.shape,bool);indices=np.floor((front-origin)/res).astype(int)
    mask[indices[:,1],indices[:,0]]=True
    labels,count=label(mask,np.ones((3,3)))
    structures=[]
    for i in range(1,count+1):
        y,x=np.nonzero(labels==i);p=np.column_stack((x+.5,y+.5))*res+origin
        rec=dict(component=i,occupied_support_cells=len(p),rejection=None)
        if len(p)<10:rec['rejection']='support_cells_below_10'
        else:
            centre=p.mean(axis=0);_,_,v=np.linalg.svd(p-centre,full_matrices=False);axis=v[0]
            if axis@line['normal']<0:axis=-axis
            length=float(np.ptp(p@axis));angle=math.degrees(math.acos(np.clip(axis@line['normal'],-1,1)))
            rec.update(fitted_length_m=length,orientation_deg=math.degrees(math.atan2(axis[1],axis[0])),distance_from_expected_m=None,parallelism_difference_deg=angle)
            if length<.6:rec['rejection']='fitted_length_below_0.6_m'
            elif angle>45:rec['rejection']='not_a_protruding_structure'
            else:structures.append((float(centre@line['tangent']),p,axis,i))
        audit['components'].append(rec)
    structures.sort(key=lambda a:a[0]);candidates=[]
    ray=raw-camera;ray/=np.linalg.norm(ray)
    for a,b in zip(structures,structures[1:]):
        outward=a[2]+b[2];outward/=np.linalg.norm(outward)
        left,la=boundary_fit(a[1],outward,1,res,cfg)
        right,ra=boundary_fit(b[1],outward,-1,res,cfg)
        rec=dict(components=[a[3],b[3]],boundaries=[la,ra],rejection=None)
        audit['pairs'].append(rec)
        if left is None or right is None:rec['rejection']='boundary_support_failed';continue
        gap=gap_geometry(left,right,target,snapshot,cfg)
        angle=math.degrees(math.acos(np.clip(np.dot(left['outward'],right['outward']),-1,1)))
        rec.update(width_m=gap['entrance_width_m'],parallelism_difference_deg=angle)
        if angle>cfg['gap_parallelism_deg']:rec['rejection']='nonparallel_boundaries';continue
        if not cfg['minimum_gap_width_m']<=gap['entrance_width_m']<=cfg['maximum_gap_width_m']:
            rec['rejection']='gap_width_outside_existing_limits';continue
        if abs(np.dot(np.array(left['tip'])-right['tip'],outward))>.6:
            rec['rejection']='outer_tips_differ_by_more_than_0.6_m';continue
        c=np.array(gap['entrance_centre']);direction=c-camera;direction/=np.linalg.norm(direction)
        rec['bearing_difference_deg']=math.degrees(math.acos(np.clip(direction@ray,-1,1)))
        # Evidence of free interior, not a claim about unobserved cells.
        lat=np.array([-outward[1],outward[0]]);yy,xx=np.indices(grid.shape)
        xy=np.stack((xx*res+origin[0]+res/2,yy*res+origin[1]+res/2),axis=-1)-c
        corridor=(abs(xy@lat)<gap['entrance_width_m']*.3)&((xy@outward)<0)&((xy@outward)>-.6)
        rec['observed_free_cells']=int(np.sum(corridor&(grid==0)))
        rec['occupied_corridor_cells']=int(np.sum(corridor&(grid>0)))
        rec['unknown_corridor_cells']=int(np.sum(corridor&(grid<0)))
        if rec['observed_free_cells']<10:rec['rejection']='insufficient_observed_free_gap';continue
        if rec['bearing_difference_deg']>8:rec['rejection']='locked_detection_bearing_inconsistent';continue
        rec['camera_distance_m']=float(np.linalg.norm(c-camera))
        gap['support']=rec;candidates.append((rec['camera_distance_m'],gap))
    if not candidates:
        # A rear connection must not merge separate outer finger tips. Sweep
        # observed cross-sections at map resolution; never edit obstacle cells.
        next_cut=_front_cut+2*res
        if len(local) and next_cut<=np.percentile((local-line['centre'])@line['normal'],95)-.6:
            gap,later=find_coarse_gap(snapshot,target,cfg,next_cut,line)
            later.setdefault('rejected_inner_slices',[]).insert(0,dict(front_cut_m=_front_cut,components=audit['components'],pairs=audit['pairs']))
            return gap,later
        return None,dict(audit,rejection='no_supported_parallel_gap')
    gap=min(candidates,key=lambda a:a[0])[1];audit['rejection']=None
    return gap,audit


def seeded_refinement(snapshot,entry,target,cfg,mc):
    """Keep the same gap, updating only independently supported close-range sides."""
    saved=target['coarse_gap'];boundaries=copy.deepcopy(saved['boundaries']);diagnostics=[]
    fresh=occupied_points(entry);res=entry['meta']['resolution']
    for i,old in enumerate(boundaries):
        normal=np.array(old['normal']);axis=np.array(old['outward']);centre=np.array(old['centre'])
        relative=fresh-centre
        mask=(abs(relative@normal)<=cfg['gap_boundary_update_distance_m'])&(abs(relative@axis)<=old['length_m'])
        updated,record=boundary_fit(fresh[mask],axis,1 if i==0 else -1,res,cfg,expected=old)
        if updated is not None:
            # A partially visible side must not move the entrance tip backwards.
            new_axis=np.array(updated['outward']);new_centre=np.array(updated['centre'])
            updated['tip']=(new_centre+new_axis*(np.dot(old['tip'],axis)-new_centre@axis)/(new_axis@axis)).tolist()
            updated['source']='entry_submap_observed_cells';boundaries[i]=updated
        record['retained_accumulated_boundary']=updated is None;diagnostics.append(record)
    parallel=math.degrees(math.acos(np.clip(np.dot(boundaries[0]['outward'],boundaries[1]['outward']),-1,1)))
    if parallel>cfg['gap_parallelism_deg']:
        boundaries=copy.deepcopy(saved['boundaries'])
        for record in diagnostics:record.update(retained_accumulated_boundary=True,rejection='updated_pair_nonparallel_retained_seed')
    result=gap_geometry(*boundaries,target,snapshot,cfg)
    result['predock_pose']=target['predock_pose']
    if not cfg['minimum_gap_width_m']<=result['entrance_width_m']<=cfg['maximum_gap_width_m']:
        return None,'refined_gap_width_outside_existing_limits',diagnostics
    # Rear surface only if fresh/fused occupied cells cross the selected corridor.
    points=occupied_points(snapshot);centre=np.array(result['entrance_centre']);inward=np.array(result['inward_centreline'])
    lat=np.array([-inward[1],inward[0]]);relative=points-centre;x,y=relative@inward,relative@lat
    rear=(x>.6)&(x<4)&(abs(y)<result['entrance_width_m']*.35)
    groups=np.floor(x[rear]/res).astype(int);rear_depth=None;support=0
    for b in np.unique(groups):
        take=rear&(abs(x-(b+.5)*res)<=cfg['line_inlier_distance_m'])
        if take.sum()>=8 and np.ptp(y[take])>=min(.4,result['entrance_width_m']*.4):
            rear_depth=float(np.median(x[take]));support=int(take.sum());break
    depth=rear_depth-mc['hull_half_length_m']-cfg['desired_final_bow_gap_m'] if rear_depth is not None else cfg['internal_entry_depth_m']
    if depth<=cfg['gate_crossing_depth_m']:return None,'observed_space_too_shallow_for_staged_internal_goal',diagnostics
    result.update(gate_crossing_pose=[*(centre+cfg['gate_crossing_depth_m']*inward),result['inward_heading_rad']],
        internal_dock_pose=[*(centre+depth*inward),result['inward_heading_rad']],
        internal_entry_depth_m=depth,internal_goal_method='observed_rear_boundary' if rear_depth is not None else 'configured_internal_entry_depth_m',
        rear_boundary_visible=rear_depth is not None,rear_boundary_depth_m=rear_depth,rear_boundary_points=support,
        boundary_updates=diagnostics,entry_map_generation=entry['generation'],entry_source_stamp=entry['source_stamp'])
    return result,None,diagnostics


def predock_aligned(metrics,cfg):
    return (metrics['position_error_m']<=.30 and metrics['lateral_error_m']<=cfg['predock_lateral_tolerance_m']
            and metrics['heading_error_deg']<=cfg['predock_heading_tolerance_deg'])


def goal_metrics(pose, goal):
    return dict(lateral_error_m=abs(float(np.dot(np.array(pose['position'][:2])-goal[:2],[-math.sin(goal[2]),math.cos(goal[2])]))),
                position_error_m=math.dist(pose['position'][:2], goal[:2]),
                heading_error_deg=abs(math.degrees(wrap(goal[2]-pose['yaw']))), speed_mps=pose['speed_mps'])


def goal_position_reached(metrics):
    return metrics['position_error_m'] <= .30 and metrics['heading_error_deg'] <= 10.


class NeutralHold:
    """Goal measurement, not an abort gate. Drift resets the measured dwell."""
    def __init__(self):
        self.since = None
        self.duration = 0.

    def update(self, now, metrics, pwm, aligned=None):
        ready = (goal_position_reached(metrics) if aligned is None else aligned) and metrics['speed_mps'] < .05 and list(pwm)==[1500.]*4
        if ready:
            if self.since is None:
                self.since = now
            self.duration = max(0., now-self.since)
        else:
            self.since = None; self.duration = 0.
        return ready
