#!/usr/bin/env python3
"""Small geometry-only berth database, image association and CSC path candidates.

No simulator, GPS or localization subscription. All poses are explicit generic
map-frame inputs. Four Dubins CSC families suffice for this bounded prototype;
failure is reported rather than falling back to reverse or a turn in place.
"""
import json
import math
from pathlib import Path

import cv2
import numpy as np
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation
import yaml
from stage_timing import measured, stage

ROOT = Path(__file__).resolve().parents[1]
LABEL = 'Planning and control using ideal Stonefish-provided Mock SLAM localisation.'


def wrap(a):
    return math.atan2(math.sin(a), math.cos(a))


def generate_database(cfg, pc):
    site = json.loads((ROOT/'config/site_environment.json').read_text())
    if site['heading_deg'] != 0:
        raise ValueError('This database generator supports the existing heading-zero site only')
    half = site['pier_width']/2
    tip = half+site['finger_length']
    centers = [site['finger_first_center']+i*site['finger_spacing']
               for i in range(site['finger_count'])]
    rect = lambda x0, y0, x1, y1: [[x0, y0], [x1, y0], [x1, y1], [x0, y1]]
    static = [dict(id='MainPier', polygon=rect(-half, 0, half, site['pier_length']))]
    static += [dict(id=f'Finger{i+1:02}', polygon=rect(half, c-site['finger_width']/2,
               tip, c+site['finger_width']/2)) for i, c in enumerate(centers)]
    width = site['finger_spacing']-site['finger_width']
    berths = []
    if width >= 2*(pc['hull_half_width_m']+pc['safety_margin_m']):
        for i, (a, b) in enumerate(zip(centers, centers[1:])):
            y = (a+b)/2
            berths.append(dict(berth_id=f'mainpier_gap_{i+1:02}',
                entrance_center_map=[tip, y], entrance_width_m=width,
                entrance_heading_rad=math.pi, water_side_direction_map=[1.0, 0.0],
                pre_dock_pose=[tip+cfg['pre_dock_standoff_m'], y, math.pi],
                final_standoff_pose=[tip+cfg['final_standoff_m'], y, math.pi],
                nearby_static_obstacles=[static[0], static[i+1], static[i+2]]))
    return dict(label=LABEL, frame='map', coordinate_conversion='ENU x=NED.y, y=NED.x, z=-NED.z; yaw=pi/2-yaw_NED',
        source='tools/build_site_environment.py: MainPier and Finger01..09 solid boxes',
        semantics='Mapped gaps between adjacent finger piers; YOLO quay-detection does not establish entrance semantics.',
        stand_off_reference='base_link centre, 1 m waterward of the finger-tip entrance plane; no entry',
        occupancy_map='config/selene_known_map.yaml', static_obstacles=static, berths=berths)


def load_map():
    meta = yaml.safe_load((ROOT/'config/selene_known_map.yaml').read_text())
    raster = cv2.imread(str(ROOT/'config'/meta['image']), cv2.IMREAD_GRAYSCALE)
    if raster is None or meta['origin'][2] != 0:
        raise ValueError('Missing or rotated existing occupancy map')
    # Map server convention: PNG starts at north; grid row zero is south.
    grid = np.flipud(raster)
    probability = (255-grid)/255 if not meta['negate'] else grid/255
    occupancy = np.full(grid.shape, -1, dtype=np.int8)
    occupancy[probability < meta['free_thresh']] = 0
    occupancy[probability > meta['occupied_thresh']] = 100
    return meta, occupancy


class CollisionMap:
    """Full oriented hull versus occupied cell squares and stereo points.

    Cell circumradius is subtracted from exact point-to-oriented-rectangle
    distance. This conservatively encloses each cell and never misses hull
    interior occupancy. Unknown/out-of-map is blocked.
    """
    def __init__(self, meta, grid, cfg, pc):
        self.meta, self.grid, self.cfg, self.pc = meta, grid, cfg, pc
        rows, cols = np.nonzero(grid != 0)
        self.points = np.column_stack((cols+.5, rows+.5))*meta['resolution']+meta['origin'][:2]
        self.tree = cKDTree(self.points)
        self.cell_radius = meta['resolution']/math.sqrt(2)

    @measured('ray_casting_checks')
    def visibility(self, camera, target):
        distance = np.linalg.norm(np.array(target)-camera)
        pts = np.linspace(camera, target, max(2, int(distance/self.meta['resolution']*2)))
        indices = np.floor((pts-np.array(self.meta['origin'][:2]))/self.meta['resolution']).astype(int)
        h, w = self.grid.shape
        return bool(np.all((indices >= 0) & (indices < [w, h])) and
                    np.all(self.grid[indices[:, 1], indices[:, 0]] == 0))

    @measured('ray_casting_checks')
    def raycast(self, origin, direction, maximum_z=25.0):
        """Exact 2-D grid traversal, parameterised by camera optical Z.

        direction is R_map_body @ [1, -(u-cx)/fx, -(v-cy)/fy], NOT
        normalised. Thus origin + Z*direction returns optical depth Z even
        for oblique rays. Unknown cells and map exits never prove free space.
        """
        origin, direction = np.asarray(origin)[:2], np.asarray(direction)[:2]
        resolution = self.meta['resolution']
        southwest = np.array(self.meta['origin'][:2])
        cell = np.floor((origin-southwest)/resolution).astype(int)
        step = np.sign(direction).astype(int)
        increment = np.full(2, math.inf)
        crossing = np.full(2, math.inf)
        for axis in (0, 1):
            if abs(direction[axis]) > 1e-12:
                increment[axis] = resolution/abs(direction[axis])
                edge = southwest[axis]+(cell[axis]+int(step[axis]>0))*resolution
                crossing[axis] = max(0., (edge-origin[axis])/direction[axis])
        z = 0.
        h, w = self.grid.shape
        while z <= maximum_z:
            if not (0 <= cell[0] < w and 0 <= cell[1] < h):
                return dict(status='outside_map', optical_z=None, known_until_z=float(z))
            value = self.grid[cell[1], cell[0]]
            if value != 0:
                return dict(status='occupied' if value>0 else 'unknown',
                            optical_z=float(z) if value>0 else None, known_until_z=float(z),
                            cell=cell.tolist(), point_map=(origin+z*direction).tolist())
            axis = int(np.argmin(crossing))
            z = float(crossing[axis])
            cell[axis] += step[axis]
            crossing[axis] += increment[axis]
        return dict(status='no_surface_within_range', optical_z=None, known_until_z=maximum_z)

    def clearance(self, path, local_obstacles):
        if not len(path):
            return -1.0
        a, b = self.cfg['hull_half_length_m'], self.pc['hull_half_width_m']
        hull_radius = math.hypot(a, b)
        radius = hull_radius+self.pc['safety_margin_m']+self.cell_radius+self.pc['path_step_m']
        minimum = math.inf
        other = cKDTree(local_obstacles) if len(local_obstacles) else None
        for tree, cell in ((self.tree, self.cell_radius), (other, 0.0)):
            if tree is None:
                continue
            nearest = tree.query(path[:, :2])[0]-cell-hull_radius
            far = nearest > self.pc['safety_margin_m']+self.pc['path_step_m']
            if far.any():
                minimum = min(minimum, float(nearest[far].min()))
            close = path[~far]
            for pose in close:
                ids = tree.query_ball_point(pose[:2], radius)
                if not ids:
                    continue
                points = tree.data[ids]-pose[:2]
                co, si = math.cos(pose[2]), math.sin(pose[2])
                body = points @ np.array([[co, -si], [si, co]])
                outside = np.maximum(np.abs(body)-[a, b], 0)
                minimum = min(minimum, float(np.min(np.linalg.norm(outside, axis=1)))-cell)
                # Check the complete path. A first failing sample is not its
                # minimum: epsilon must never accept it while skipping later
                # points or a boundary exit with genuinely smaller clearance.
        # Entire swept footprint must remain within the known map.
        origin = np.array(self.meta['origin'][:2])
        end = origin+np.array(self.grid.shape[::-1])*self.meta['resolution']
        for p in path:
            co, si = math.cos(p[2]), math.sin(p[2])
            corners = np.array([[-a,-b],[a,-b],[a,b],[-a,b]]) @ np.array([[co,si],[-si,co]])+p[:2]
            if np.any(corners < origin) or np.any(corners > end):
                return -1.0
        # Subtract half sample spacing to conservatively cover between poses.
        return minimum-self.pc['path_step_m']


def csc_paths(start, goal, radius, step):
    """Analytic LSL/RSR/LSR/RSL candidates, sampled by exact arc integration."""
    delta = np.array(goal[:2])-start[:2]
    theta, d = math.atan2(delta[1], delta[0]), float(np.linalg.norm(delta))/radius
    alpha, beta = (start[2]-theta) % (2*math.pi), (goal[2]-theta) % (2*math.pi)
    sa, sb, ca, cb = math.sin(alpha), math.sin(beta), math.cos(alpha), math.cos(beta)
    cab, mod = math.cos(alpha-beta), lambda a: a % (2*math.pi)
    specs = []
    p2 = 2+d*d-2*cab+2*d*(sa-sb)
    if p2 >= 0:
        t = math.atan2(cb-ca, d+sa-sb)
        specs.append(('LSL', [mod(-alpha+t), math.sqrt(p2), mod(beta-t)]))
    p2 = 2+d*d-2*cab+2*d*(sb-sa)
    if p2 >= 0:
        t = math.atan2(ca-cb, d-sa+sb)
        specs.append(('RSR', [mod(alpha-t), math.sqrt(p2), mod(-beta+t)]))
    p2 = -2+d*d+2*cab+2*d*(sa+sb)
    if p2 >= 0:
        p = math.sqrt(p2)
        t = math.atan2(-ca-cb, d+sa+sb)-math.atan2(-2, p)
        specs.append(('LSR', [mod(-alpha+t), p, mod(-beta+t)]))
    p2 = d*d-2+2*cab-2*d*(sa+sb)
    if p2 >= 0:
        p = math.sqrt(p2)
        t = math.atan2(ca+cb, d-sa-sb)-math.atan2(2, p)
        specs.append(('RSL', [mod(alpha-t), p, mod(beta-t)]))
    for word, lengths in specs:
        pose, samples = np.array(start, float), [np.array(start, float)]
        for mode, length in zip(word, lengths):
            distance = length*radius
            count = max(1, math.ceil(distance/step))
            ds, curvature = distance/count, {'L': 1/radius, 'S': 0, 'R': -1/radius}[mode]
            for _ in range(count):
                a = pose[2]
                if curvature:
                    b = a+curvature*ds
                    pose = pose+[(math.sin(b)-math.sin(a))/curvature,
                                 (math.cos(a)-math.cos(b))/curvature, curvature*ds]
                else:
                    pose = pose+[ds*math.cos(a), ds*math.sin(a), 0]
                samples.append(pose.copy())
        path = np.array(samples)
        if np.linalg.norm(path[-1, :2]-goal[:2]) > 1e-6 or abs(wrap(path[-1, 2]-goal[2])) > 1e-6:
            raise ValueError('CSC endpoint verification failed')
        yield word, path, sum(lengths)*radius


@measured('candidate_collision_checking')
def certify_path(path, collision, obstacles, pc, numerical_buffer, curvature_limit=None,
                 minimum_clearance=None):
    """Certify the entire rigid footprint, including motion between samples.

    For each circular/straight primitive interval, distance to the nearer end
    pose is bounded by half arc length + hull circumradius * half yaw change.
    The existing clearance() deducts 0.05 m; require it to cover this bound.
    Add a numerical buffer to (never reduce) the existing 0.15 m requirement.
    """
    delta=np.diff(path[:,:2],axis=0)
    chord=np.linalg.norm(delta,axis=1)
    angle=np.abs(np.arctan2(np.sin(np.diff(path[:,2])),np.cos(np.diff(path[:,2]))))
    arc=chord.copy()
    curved=angle>1e-8
    arc[curved]*=angle[curved]/(2*np.sin(angle[curved]/2))
    curvature=np.divide(angle,arc,out=np.zeros_like(angle),where=arc>1e-10)
    a,b=collision.cfg['hull_half_length_m'],pc['hull_half_width_m']
    bound=float(np.max((arc+math.hypot(a,b)*angle)/2)) if len(arc) else 0.
    mid=path[:-1,2]+np.arctan2(np.sin(np.diff(path[:,2])),np.cos(np.diff(path[:,2])))/2
    forward=np.sum(delta*np.column_stack((np.cos(mid),np.sin(mid))),axis=1)
    limit=1/pc['minimum_turning_radius_m'] if curvature_limit is None else curvature_limit
    kinematic=(np.all(forward>=-1e-8) and not np.any((chord<1e-10)&(angle>1e-8)) and
               np.all(curvature<=limit+1e-9) and bound<=pc['path_step_m'])
    # Map-boundary clearance also covers the continuous swept footprint.
    co,si=np.cos(path[:,2]),np.sin(path[:,2])
    corners=[]
    for x,y in [(-a,-b),(a,-b),(a,b),(-a,b)]:
        corners.append(path[:,:2]+np.column_stack((co*x-si*y,si*x+co*y)))
    corners=np.concatenate(corners)
    origin=np.array(collision.meta['origin'][:2])
    end=origin+np.array(collision.grid.shape[::-1])*collision.meta['resolution']
    edge=float(min(np.min(corners-origin),np.min(end-corners)))-bound
    clearance=min(collision.clearance(path,obstacles),edge) if kinematic else -1.
    required=max(pc['safety_margin_m']+numerical_buffer, minimum_clearance or 0.)
    return dict(minimum_clearance_m=clearance,maximum_inter_sample_motion_bound_m=bound,
                maximum_curvature_per_m=float(curvature.max()) if len(curvature) else 0.,
                kinematics_valid=bool(kinematic),
                required_clearance_m=required,
                valid=bool(kinematic and clearance>=required))


@measured('candidate_generation')
def plan(start, berth, collision, obstacles, pc):
    """Small deterministic extension: variable radius/pre-dock and two alignments.

    Require the planner reserve, then prefer more clearance within a small
    length window of the shortest qualifying path. Runtime hard clearance is
    checked separately; epsilon never reduces the planner target.
    """
    search=json.loads((ROOT/'config/mapped_berth_search.json').read_text())
    policy=json.loads((ROOT/'config/mapped_berth_clearance.json').read_text())
    target=policy['planner_target_clearance_m']
    if target < .20 or policy['similar_path_length_m'] < 0:
        raise ValueError('Planner clearance reserve must be at least 0.20 m')
    from mapped_curvature_control import limits
    curvature_config=json.loads((ROOT/'config/mapped_berth_curvature.json').read_text())
    hard_limit,planner_limit=limits(curvature_config,pc['minimum_turning_radius_m'])
    pre,goal=berth['pre_dock_pose'],berth['final_standoff_pose']
    step,rmin=pc['path_step_m'],1/planner_limit
    if min(search['radius_multipliers'])<1 or search['numerical_clearance_buffer_m']<=0:
        raise ValueError('Search cannot weaken radius or numerical clearance')
    def straight(a,b):
        return np.linspace(a,b,max(2,math.ceil(math.dist(a[:2],b[:2])/step)+1))
    final=straight(pre,goal)
    normal=np.array(berth['water_side_direction_map'])
    tangent=np.array([-normal[1],normal[0]])
    candidates=[]
    for multiplier in search['radius_multipliers']:
        radius=rmin*multiplier
        for extra in search['extra_pre_dock_distances_m']:
            outer=[*(np.array(pre[:2])+extra*normal),pre[2]]
            for word,path,length in csc_paths(start,outer,radius,step):
                complete=np.vstack((path,straight(outer,pre)[1:],final[1:]))
                candidates.append(dict(word=word,kind='variable_radius_pre_dock',radius_m=radius,
                    extra_pre_dock_distance_m=extra,path=complete,
                    length_m=length+extra+math.dist(pre[:2],goal[:2])))
    for offset in search['alignment_lateral_offsets_m']:
        waypoint=[*(np.array(pre[:2])+search['alignment_forward_extra_m']*normal+offset*tangent),pre[2]]
        # Reject unsafe alignment endpoints before enumerating their primitives.
        if collision.clearance(np.array([waypoint]),obstacles)<target:
            continue
        for w1,p1,l1 in csc_paths(start,waypoint,rmin,step):
            for w2,p2,l2 in csc_paths(waypoint,pre,rmin,step):
                candidates.append(dict(word=w1+'+'+w2,kind='intermediate_alignment',radius_m=rmin,
                    alignment_pose=waypoint,path=np.vstack((p1,p2[1:],final[1:])),
                    length_m=l1+l2+math.dist(pre[:2],goal[:2])))
    with stage('candidate_selection'):
        candidates.sort(key=lambda c:c['length_m'])
    selected=None
    shortest_valid=None
    for candidate in candidates:
        if shortest_valid is None or candidate['length_m'] <= shortest_valid+policy['similar_path_length_m']:
            candidate.update(certify_path(candidate['path'],collision,obstacles,pc,search['numerical_clearance_buffer_m'],planner_limit,target))
            candidate.update(planner_curvature_limit_per_m=planner_limit,hard_curvature_limit_per_m=hard_limit)
            candidate['collision_checked']=True
            if candidate['valid']:
                if shortest_valid is None:
                    shortest_valid=candidate['length_m']
                if selected is None or candidate['minimum_clearance_m']>selected['minimum_clearance_m']:
                    selected=candidate
        else:
            candidate.update(valid=None,collision_checked=False,minimum_clearance_m=None,
                             not_checked_reason='Outside the similar-length window of the shortest reserved-clearance path')
    return selected,candidates


def rotation(pose):
    return Rotation.from_quat(pose['quaternion']).as_matrix()


def obstacles_to_map(data, pose):
    # Stereo obstacle points are in the capture's boat frame; rotate exactly
    # once using the time-aligned generic pose, never an untransformed history.
    a = pose['yaw']
    return data['obstacles'] @ np.array([[math.cos(a), math.sin(a)],[-math.sin(a), math.cos(a)]])+pose['position'][:2]


def depth_distribution(values):
    values = np.asarray(values)
    values = values[np.isfinite(values) & (values>0)]
    if not len(values):
        return dict(count=0, median=None)
    median = float(np.median(values))
    return dict(count=len(values), minimum=float(values.min()), p10=float(np.percentile(values,10)),
                median=median, p90=float(np.percentile(values,90)), maximum=float(values.max()),
                mad=float(np.median(np.abs(values-median))))


def pixel_ray(pixel, k, rot):
    return rot@np.array([1., -(pixel[0]-k[0,2])/k[0,0], -(pixel[1]-k[1,2])/k[1,1]])


def entrance_ray(pixel, k, rot, camera_map, berth, collision):
    direction = pixel_ray(pixel,k,rot)
    normal = np.array(berth['water_side_direction_map'])
    denominator = np.dot(direction[:2],normal)
    z = float(np.dot(np.array(berth['entrance_center_map'])-camera_map[:2],normal)/denominator) if denominator < -1e-9 else None
    surface = collision.raycast(camera_map,direction)
    return dict(entrance_plane_optical_z=z,
                entrance_plane_euclidean_range=z*float(np.linalg.norm(direction)) if z is not None else None,
                first_map_surface_depth=surface['optical_z'], map_ray=surface,
                map_free_to_entrance=bool(z is not None and z>0 and surface['known_until_z']>z))


def depth_evidence(data, detection, projection, berth, collision, cfg, camera_map, rot):
    """Entrance is empty space; supported returns behind it are permissible.

    The unchanged 0.75 m tolerance applies asymmetrically before the entrance
    and symmetrically to predicted physical surfaces. No inferred depth enters
    the obstacle cloud. Free-space statements cover supported rays only.
    """
    k = data['k']
    x0,y0,x1,y1 = detection['xyxy']
    centre = [(x0+x1)/2,(y0+y1)/2]
    ray = entrance_ray(centre,k,rot,camera_map,berth,collision)
    yy,xx = np.indices(data['depth'].shape)
    roi = (xx>=x0)&(xx<=x1)&(yy>=y0)&(yy<=y1)&data['good']
    u,v = projection['pixel']
    radius = cfg['stereo_consistency_patch_radius_px']
    patch = roi & (np.abs(xx-round(u))<=radius)&(np.abs(yy-round(v))<=radius)
    # Corridor rays cross the actual mapped opening. This does not declare
    # pixels outside the aperture (or unsampled rays) free.
    y,x = np.nonzero(roi)
    body = np.column_stack((np.ones(len(x)), -(x-k[0,2])/k[0,0], -(y-k[1,2])/k[1,1]))
    directions = body@rot.T
    normal = np.array(berth['water_side_direction_map'])
    tangent = np.array([-normal[1],normal[0]])
    denominator = directions[:,:2]@normal
    plane_z = np.divide(np.dot(np.array(berth['entrance_center_map'])-camera_map[:2],normal),
                        denominator,out=np.full(len(x),np.nan),where=denominator < -1e-9)
    intersections = camera_map[:2]+plane_z[:,None]*directions[:,:2]
    aperture = (plane_z>0)&(np.abs((intersections-berth['entrance_center_map'])@tangent)<berth['entrance_width_m']/2)
    values = data['depth'][y,x]
    tolerance = cfg['stereo_consistency_tolerance_m']
    before = aperture & (values < plane_z-tolerance)
    blocked_count = int(before.sum())
    stats = depth_distribution(data['depth'][patch])
    supported = stats['count'] >= 8
    # Compare observed and expected surfaces on the SAME sampled pixel rays.
    py,px = np.nonzero(patch)
    residuals = []
    for index in np.linspace(0,len(px)-1,min(49,len(px)),dtype=int):
        expected = collision.raycast(camera_map,pixel_ray([px[index],py[index]],k,rot))
        if expected['optical_z'] is not None:
            residuals.append(float(data['depth'][py[index],px[index]])-expected['optical_z'])
    residual = float(np.median(np.abs(residuals))) if len(residuals)>=8 else None
    consistency = ('stereo_unavailable' if not supported else
                   'consistent' if residual is not None and residual<=tolerance else
                   'inconsistent' if residual is not None else 'no_expected_surface_on_supported_rays')
    blocked = bool(blocked_count>=8 or not ray['map_free_to_entrance'])
    free = bool(not blocked and supported and stats['median'] >= projection['optical_depth_m']-tolerance)
    return dict(**ray, entrance_depth=projection['optical_depth_m'],
                entrance_euclidean_range=projection['euclidean_range_m'],
                stereo_depth=stats['median'] if supported else None,
                stereo_valid_pixels=stats['count'], stereo_depth_m=stats['median'] if supported else None,
                stereo_roi_distribution=depth_distribution(values), stereo_patch_distribution=stats,
                approach_corridor_distribution=depth_distribution(values[aperture]),
                blocked_before_entrance=blocked, blocked_stereo_pixel_count=blocked_count,
                free_to_entrance=free if supported else None,
                free_space_scope='Only supported rays through the mapped aperture; unseen space is unknown',
                map_surface_consistency=consistency, map_surface_residual_m=residual,
                map_surface_compared_rays=len(residuals),
                stereo_consistent=not blocked and consistency!='inconsistent')


@measured('mapped_berth_association')
def associate(data, pose, database, collision, cfg, camera):
    k, rot = data['k'], rotation(pose)
    camera_map = np.array(pose['position'])+rot@camera
    visible = []
    for berth in database['berths']:
        world = np.array([*berth['entrance_center_map'], cfg['projection_height_m']])
        body = rot.T@(world-camera_map)
        if body[0] <= .1 or camera_map[0] <= berth['entrance_center_map'][0]:
            continue
        pixel = [float(k[0, 2]-k[0, 0]*body[1]/body[0]), float(k[1, 2]-k[1, 1]*body[2]/body[0])]
        if not (0 <= pixel[0] < 640 and 0 <= pixel[1] < 480):
            continue
        if not collision.visibility(camera_map[:2], world[:2]):
            continue
        normal = np.array(berth['water_side_direction_map'])
        tangent = np.array([-normal[1],normal[0]])
        extent = []
        for sign in (-1,1):
            edge = world.copy()
            edge[:2] += sign*tangent*berth['entrance_width_m']/2
            b = rot.T@(edge-camera_map)
            extent.append([float(k[0,2]-k[0,0]*b[1]/b[0]),float(k[1,2]-k[1,1]*b[2]/b[0])])
        visible.append(dict(berth_id=berth['berth_id'], pixel=pixel, extent_pixels=extent,
                            bearing_rad=math.atan2(body[1], body[0]), optical_depth_m=float(body[0]),
                            euclidean_range_m=float(np.linalg.norm(body))))
    associations = []
    for detection in data['detections']:
        x0, y0, x1, y1 = detection['xyxy']
        center = np.array([(x0+x1)/2, (y0+y1)/2])
        bearing = math.atan2(k[0, 2]-center[0], k[0, 0])
        candidates = []
        for projection in visible:
            distance = float(np.linalg.norm(center-projection['pixel']))
            error = abs(math.degrees(wrap(bearing-projection['bearing_rad'])))
            if distance > cfg['association_max_pixel_distance'] or error > cfg['association_max_bearing_error_deg']:
                continue
            p0,p1 = [tuple(map(round,p)) for p in projection['extent_pixels']]
            intersects,a,b = cv2.clipLine((round(x0),round(y0),max(1,round(x1-x0)),max(1,round(y1-y0))),p0,p1)
            extent_overlap = math.dist(a,b)/max(1.,math.dist(p0,p1)) if intersects else 0.
            berth = next(b for b in database['berths'] if b['berth_id']==projection['berth_id'])
            evidence = depth_evidence(data,detection,projection,berth,collision,cfg,camera_map,rot)
            candidates.append(dict(**projection, pixel_distance=distance, bearing_error_deg=error,
                detection_centre_bearing_rad=bearing, projected_extent_overlap=extent_overlap, **evidence))
        candidates.sort(key=lambda c: c['pixel_distance'])
        accepted = [c for c in candidates if c['projected_extent_overlap']>0 and c['stereo_consistent']]
        ambiguous = len(accepted)>1 and accepted[1]['pixel_distance']-accepted[0]['pixel_distance'] < cfg['association_ambiguity_margin_px']
        choice = accepted[0] if accepted and not ambiguous else None
        associations.append(dict(detection=detection, candidates=candidates, association=choice,
                                 rejected_reason='ambiguous_mapped_entrance' if ambiguous else ('no_consistent_visible_entrance' if choice is None else None)))
    return visible, associations
