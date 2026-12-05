"""Observed-only mapping, persistent entrance hypotheses and finite signed search.

No scene geometry, map file, GPS or simulator pose reader lives in this module.
Free means traversed by a supported stereo ray in the existing height band,
not proven free at every height. Unknown is retained separately. Forward search
penalises unknown coverage; reverse requires an entirely observed swept hull.
"""
import copy
import math
import numpy as np
from scipy.spatial import cKDTree
from mapped_berth_geometry import CollisionMap, csc_paths, wrap
from mapped_reverse_planner import primitive, assemble, segment_stats, self_intersects
from berth_path_demo import select_detection


class ObservedMap:
    def __init__(self, cfg):
        self.cfg = cfg
        self.resolution = cfg['resolution_m']
        self.origin = np.array(cfg['map_origin_xy'], float)
        # ROS MapMetaData requires Python int, not NumPy integer scalars.
        self.shape = tuple(int(n) for n in np.ceil(np.array(cfg['map_size_xy_m'])[::-1]/self.resolution))
        self.observed = np.zeros(self.shape, bool)
        self.score = np.zeros(self.shape, np.int16)
        self.last_seen = np.zeros(self.shape, float)
        self.activation_stamp = None
        self.generation = 0
        self.last_source = -math.inf

    def activate(self, stamp):
        if self.activation_stamp is None:
            self.activation_stamp = stamp

    def indices(self, points):
        return np.floor((np.asarray(points)-self.origin)/self.resolution).astype(int)

    def inside(self, indices):
        return np.all((indices >= 0) & (indices < self.shape[::-1]), axis=-1)

    def integrate(self, camera_xy, endpoints_xy, source_stamp):
        if (self.activation_stamp is None or source_stamp <= self.activation_stamp or
                source_stamp <= self.last_source or not len(endpoints_xy)):
            return False
        points = np.asarray(endpoints_xy, float)
        if not np.isfinite(points).all() or not np.isfinite(camera_xy).all():
            raise ValueError('Non-finite stereo map coordinates')
        # One ray per observed endpoint cell, never a filled field-of-view cone.
        ends = self.indices(points)
        keep = self.inside(ends)
        ends, points = ends[keep], points[keep]
        _, unique = np.unique(ends, axis=0, return_index=True)
        ends, points = ends[unique], points[unique]
        free = []
        for endpoint in points:
            vector = endpoint-camera_xy
            distance = np.linalg.norm(vector)
            n = max(2, math.ceil(distance/(self.resolution*.5)))
            # Leave the final cell/uncertain endpoint neighbourhood occupied.
            f = np.linspace(0, max(0., 1-self.resolution*1.5/max(distance, .01)), n)
            cells = self.indices(np.asarray(camera_xy)+f[:, None]*vector)
            free.append(cells[self.inside(cells)])
        if free:
            cells = np.unique(np.vstack(free), axis=0)
            x, y = cells.T
            self.observed[y, x] = True
            self.score[y, x] = np.maximum(-6, self.score[y, x]-1)
            self.last_seen[y, x] = source_stamp
        if len(ends):
            x, y = ends.T
            self.observed[y, x] = True
            self.score[y, x] = np.minimum(6, self.score[y, x]+3)
            self.last_seen[y, x] = source_stamp
        self.last_source = source_stamp
        self.generation += 1
        return True

    def snapshot(self):
        grid = np.full(self.shape, -1, np.int8)
        grid[self.observed] = 0
        grid[self.observed & (self.score >= 2)] = 100
        return dict(grid=grid, meta=dict(resolution=self.resolution, origin=[*self.origin, 0.]),
                    generation=self.generation, source_stamp=self.last_source)

    def statistics(self):
        grid = self.snapshot()['grid']
        total = grid.size
        return dict(generation=self.generation, source_stamp_s=self.last_source if math.isfinite(self.last_source) else None,
                    observed_cells=int(np.count_nonzero(grid >= 0)),
                    occupied_cells=int(np.count_nonzero(grid > 0)),
                    observed_percent=float(np.mean(grid >= 0)*100),
                    free_percent=float(np.mean(grid == 0)*100),
                    unknown_percent=float(np.mean(grid < 0)*100), total_cells=total,
                    observed_area_m2=float(np.count_nonzero(grid >= 0)*self.resolution**2))


def robust_quay(points, camera, cfg):
    """Dominant extended surface; deterministic RANSAC, then robust TLS refit."""
    points = np.unique(np.round(np.asarray(points)/.05), axis=0)*.05
    if len(points) < 30:
        return None
    rng = np.random.default_rng(20261101)
    best = None
    for _ in range(160):
        a, b = points[rng.choice(len(points), 2, replace=False)]
        t = b-a
        if np.linalg.norm(t) < 2:
            continue
        t /= np.linalg.norm(t)
        n = np.array([-t[1], t[0]])
        mask = np.abs((points-a)@n) <= cfg['line_inlier_distance_m']
        span = np.ptp(points[mask]@t)
        score = mask.sum()*min(span, 15.)
        if span >= cfg['minimum_line_span_m'] and (best is None or score > best[0]):
            best = score, mask
    if best is None:
        return None
    subset = points[best[1]]
    centre = subset.mean(axis=0)
    _, _, vt = np.linalg.svd(subset-centre, full_matrices=False)
    tangent = vt[0]
    # Deterministic orientation makes cluster/landmark identity independent of SVD sign.
    if tangent[1] < 0:
        tangent = -tangent
    normal = np.array([-tangent[1], tangent[0]])
    if np.dot(camera-centre, normal) < 0:
        normal = -normal
    residual = np.sqrt(np.mean(((subset-centre)@normal)**2))
    return dict(centre=centre, tangent=tangent, normal=normal, residual_m=float(residual),
                inliers=len(subset), span_m=float(np.ptp(subset@tangent)))


def observed_entrances(points, camera, cfg):
    """Gaps between two observed protruding structures in front of a quay line.

    Box edges are never used as physical boundaries. Two independently supported
    finger-like structures, matching tips and a hull-sized gap are required.
    These remain geometric entrance hypotheses, not trained berth semantics.
    """
    line = robust_quay(points, camera, cfg)
    if line is None:
        return [], None
    p = np.unique(np.round(np.asarray(points)/.05), axis=0)*.05
    t, n, origin = line['tangent'], line['normal'], line['centre']
    s, d = p@t, (p-origin)@n
    mask = (d > .5) & (d < 4.)
    p, s, d = p[mask], s[mask], d[mask]
    bins = np.unique(np.floor(s/.1).astype(int))
    clusters = []
    for group in np.split(bins, np.where(np.diff(bins) > 2)[0]+1):
        if not len(group):
            continue
        take = (s >= group[0]*.1) & (s < (group[-1]+1)*.1)
        if take.sum() < 10 or np.ptp(d[take]) < .6:
            continue
        clusters.append(dict(lo=float(s[take].min()), hi=float(s[take].max()),
                             tip=float(np.percentile(d[take], 95)), count=int(take.sum())))
    candidates = []
    for left, right in zip(clusters, clusters[1:]):
        width = right['lo']-left['hi']
        if not cfg['minimum_gap_width_m'] <= width <= cfg['maximum_gap_width_m']:
            continue
        if abs(left['tip']-right['tip']) > .6:
            continue
        middle = (left['hi']+right['lo'])/2
        tip = (left['tip']+right['tip'])/2
        entrance = origin + (middle-np.dot(origin, t))*t + tip*n
        heading = math.atan2(-n[1], -n[0])
        goal = entrance+cfg['predock_standoff_m']*n
        # Reject an apparent gap containing observed foreground structure.
        centre_strip = (s > left['hi']+.15) & (s < right['lo']-.15) & (d > tip-.3)
        if np.any(centre_strip):
            continue
        candidates.append(dict(entrance_centre=entrance.tolist(), position=entrance.tolist(),
            estimated_width_m=width, heading=heading, water_side_normal=n.tolist(),
            predock_pose=[*goal, heading], boundary_support=[left, right],
            surface_fit=dict(residual_m=line['residual_m'], inliers=line['inliers'], span_m=line['span_m'])))
    return candidates, line


def project_point(point, pose, k, camera, height=.5):
    from scipy.spatial.transform import Rotation
    rot = Rotation.from_quat(pose['quaternion']).as_matrix()
    body = rot.T@(np.array([*point, height])-pose['position'])-camera
    if body[0] <= .1:
        return None
    return np.array([k[0, 2]-k[0, 0]*body[1]/body[0], k[1, 2]-k[1, 1]*body[2]/body[0]])


def associate_observed(detections, candidates, pose, k, camera):
    matches = []
    for candidate in candidates:
        pixel = project_point(candidate['entrance_centre'], pose, k, camera)
        if pixel is None or not (0 <= pixel[0] < 640 and 0 <= pixel[1] < 480):
            continue
        for detection in detections:
            x1, y1, x2, y2 = detection['xyxy']
            centre = np.array([(x1+x2)/2, (y1+y2)/2])
            delta = float(np.linalg.norm(pixel-centre))
            bearing_error = abs(math.atan2(pixel[0]-k[0, 2], k[0, 0])-math.atan2(centre[0]-k[0, 2], k[0, 0]))
            if (x1 <= pixel[0] <= x2 and y1-12 <= pixel[1] <= y2+12 and
                    delta <= 50 and bearing_error <= math.radians(6)):
                matches.append(dict(candidate=copy.deepcopy(candidate), detection=copy.deepcopy(detection),
                                    projected_pixel=pixel.tolist(), separation_px=delta,
                                    bearing_error_deg=math.degrees(bearing_error)))
    # A detection can identify only its closest geometrically plausible opening.
    chosen = {}
    for m in sorted(matches, key=lambda m:m['separation_px']):
        chosen.setdefault(m['detection']['index'], m)
    return list(chosen.values())


class Landmarks:
    def __init__(self, cfg, pc):
        self.cfg, self.pc = cfg, pc
        self.items = {}
        self.locked_id = None

    def update(self, matches, stamp):
        observed_ids = set()
        for match in matches:
            c = match['candidate']
            compatible = [v for v in self.items.values() if
                math.dist(v['entrance_centre'], c['entrance_centre']) <= self.cfg['landmark_match_distance_m'] and
                abs(wrap(v['heading']-c['heading'])) < math.radians(15)]
            old = min(compatible, key=lambda v:math.dist(v['entrance_centre'], c['entrance_centre'])) if compatible else None
            if old is None:
                key = f'observed_berth_{len(self.items)+1:03d}'
                old = dict(c, berth_id=key, observation_count=0, first_observation_stamp=stamp,
                           last_observation_stamp=-math.inf, confidence=0.)
                self.items[key] = old
            key = old['berth_id']
            if key in observed_ids or stamp <= old['last_observation_stamp']:
                continue
            observed_ids.add(key)
            # Filtering occurs in the fixed map frame, never across raw camera frames.
            if old['observation_count']:
                old['entrance_centre'] = (.8*np.array(old['entrance_centre'])+.2*np.array(c['entrance_centre'])).tolist()
                old['heading'] = wrap(old['heading']+.2*wrap(c['heading']-old['heading']))
                old['estimated_width_m'] = .8*old['estimated_width_m']+.2*c['estimated_width_m']
            normal = -np.array([math.cos(old['heading']), math.sin(old['heading'])])
            old.update(position=old['entrance_centre'], water_side_normal=normal.tolist(),
                predock_pose=[*(np.array(old['entrance_centre'])+self.cfg['predock_standoff_m']*normal), old['heading']],
                confidence=match['detection']['confidence'], last_observation_stamp=stamp,
                observation_count=old['observation_count']+1, association=match)
        if self.locked_id is None:
            eligible = [v for v in self.items.values() if v['berth_id'] in observed_ids and
                        v['observation_count'] >= self.cfg['landmark_confirmations']]
            selected, _ = select_detection(eligible, self.pc['tie_tolerance'], self.pc['random_seed'])
            if selected is not None:
                self.locked_id = eligible[selected]['berth_id']
        return observed_ids

    def target(self):
        return copy.deepcopy(self.items.get(self.locked_id))


class LocalCollision:
    def __init__(self, snapshot, pc, mc):
        self.grid, self.meta = snapshot['grid'], snapshot['meta']
        # Unknown remains in self.grid. Occupied-only collision checking is
        # separate from explicit unknown coverage/cost below; never publish
        # this internal binary mask as a free-space map.
        self.collision = CollisionMap(self.meta, np.where(self.grid > 0, 100, 0), mc, pc)
        self.pc, self.mc = pc, mc

    def clearance(self, path):
        return self.collision.clearance(path, np.empty((0, 2)))

    def unknown_fraction(self, path):
        a, b = self.mc['hull_half_length_m'], self.pc['hull_half_width_m']
        resolution = self.meta['resolution']
        # Include all footprint edges and the same inter-sample motion envelope.
        a, b = a+self.pc['path_step_m'], b+self.pc['path_step_m']
        xx, yy = np.meshgrid(np.linspace(-a, a, math.ceil(4*a/resolution)+1),
                             np.linspace(-b, b, math.ceil(4*b/resolution)+1))
        body = np.column_stack((xx.ravel(), yy.ravel()))
        unknown = count = 0
        for pose in path:
            co, si = math.cos(pose[2]), math.sin(pose[2])
            points = body@np.array([[co, si], [-si, co]])+pose[:2]
            cells = np.floor((points-np.array(self.meta['origin'][:2]))/resolution).astype(int)
            inside = np.all((cells >= 0) & (cells < self.grid.shape[::-1]), axis=1)
            unknown += int((~inside).sum())
            good = cells[inside]
            unknown += int(np.count_nonzero(self.grid[good[:, 1], good[:, 0]] < 0))
            count += len(cells)
        return unknown/max(1, count)


def plan_local(start, goal, snapshot, pc, mc, cfg):
    """Small deterministic Reeds–Shepp-style finite candidate set.

    Forward CSC preferred. Otherwise one <=2 m reverse primitive followed by
    forward CSC. Existing exact arc sampler and full oriented hull checker;
    0.05 m inter-sample allowance exceeds the maximum hull corner motion.
    """
    collision = LocalCollision(snapshot, pc, mc)
    radius, step = 1/cfg['planner_curvature_per_m'], pc['path_step_m']
    candidates = []

    def consider(parts, word):
        c = assemble(parts, word)
        length, curvature, rotation = segment_stats(c['path'])
        if length > max(12., 2.5*math.dist(start[:2], goal[:2])) or rotation > math.pi or self_intersects(c['path']):
            return
        if curvature > cfg['planner_curvature_per_m']+1e-8:
            return
        raw = collision.clearance(c['path'])
        if raw+cfg['numerical_epsilon_m'] < cfg['forward_clearance_m']:
            return
        reverse_length = 0.
        for s in c['segments']:
            if s['direction'] < 0:
                p = c['path'][s['start_index']:s['end_index']+1]
                reverse_length += segment_stats(p)[0]
                if (collision.clearance(p) < cfg['minimum_reverse_clearance_m'] or
                        collision.unknown_fraction(p) != 0):
                    return
        unknown = collision.unknown_fraction(c['path'][::4])
        c.update(length_m=length, curvature_per_m=curvature, clearance_m=raw,
                 unknown_hull_fraction=unknown, reverse_distance_m=reverse_length,
                 cost=length+2*reverse_length+4*c['gear_changes']+2*unknown,
                 map_generation=snapshot['generation'])
        candidates.append(c)

    for word, path, _ in csc_paths(start, goal, radius, step):
        consider([(1, path, 'forward_predock')], word)
    if not candidates:
        for distance in sorted(set(d for d in (.5, 1., 1.5, cfg['maximum_reverse_distance_m'])
                                   if 0 < d <= cfg['maximum_reverse_distance_m'])):
            for k in (-cfg['planner_curvature_per_m'], 0., cfg['planner_curvature_per_m']):
                reverse = primitive(start, -1, k, distance, step)
                if collision.unknown_fraction(reverse) or collision.clearance(reverse) < cfg['minimum_reverse_clearance_m']:
                    continue
                for word, forward, _ in csc_paths(reverse[-1], goal, radius, step):
                    consider([(-1, reverse, 'bounded_alignment'), (1, forward, 'forward_predock')], 'R/'+word)
    return min(candidates, key=lambda c:c['cost']) if candidates else None
