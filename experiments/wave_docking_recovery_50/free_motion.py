"""Small planar azimuth controller and observed-map holonomic route search."""
import heapq
import math
import xml.etree.ElementTree as ET

import numpy as np
from scipy.optimize import lsq_linear
from path_progress import route_target, limit_translation


def wrap(a):
    return np.arctan2(np.sin(a), np.cos(a))


class AzimuthDrive:
    def __init__(self, model, cfg):
        robot = ET.parse(model).getroot().find('robot')
        joints = [robot.find(f"joint[@name='Joint{i}']") for i in range(1, 5)]
        self.xy = np.array([list(map(float, j.find('origin').get('xyz').split()))[:2] for j in joints])
        self.xy[:, 1] *= -1  # Model FRD -> controller FLU.
        self.mount = np.array([float(j.find('origin').get('rpy').split()[2]) for j in joints])
        assert all(j.find('axis').get('xyz') == '0.0 0.0 1.0' for j in joints)
        curve = robot.find("actuator[@name='Thruster1']/thrust_model")
        self.pwm = np.array(list(map(float, curve.find('input').get('value').split())))
        self.force = np.array(list(map(float, curve.find('output').get('value').split())))
        self.cfg, self.integral, self.last = cfg, np.zeros(3), None
        self.vector_matrix = np.zeros((3, 8))
        for i, (x, y) in enumerate(self.xy):
            self.vector_matrix[:, 2*i:2*i+2] = [[1, 0], [0, 1], [-y, x]]
        self.vector_inverse = np.linalg.pinv(self.vector_matrix)
        # Non-parallel axes provide surge, sway and yaw without servo chasing.
        diagonal = np.arctan2(-np.sign(self.xy[:, 0]*self.xy[:, 1]), np.ones(4))
        self.diagonal_angles = (-diagonal-self.mount) % (2*math.pi)
        self.fixed_azimuth_active = False

    def matrix(self, angles):
        theta = -(self.mount + np.asarray(angles))
        c, s = np.cos(theta), np.sin(theta)
        return np.array([c, s, self.xy[:, 0]*s-self.xy[:, 1]*c])

    def allocate(self, wrench, angles, limit):
        wrench, angles = np.asarray(wrench, float), np.asarray(angles, float)
        if wrench.shape != (3,) or angles.shape != (4,) or not np.isfinite(np.r_[wrench, angles, limit]).all() or limit <= 0:
            raise ValueError('Invalid azimuth allocation input')
        vectors = (self.vector_inverse @ wrench).reshape(4, 2)
        desired = angles.copy()
        for i, vector in enumerate(vectors):
            if self.fixed_azimuth_active:
                desired[i] = self.diagonal_angles[i]
                continue
            if np.linalg.norm(vector) < 1e-8:
                continue
            angle = (-math.atan2(vector[1], vector[0])-self.mount[i]) % (2*math.pi)
            choices = [angle, (angle+math.pi) % (2*math.pi)]
            desired[i] = min(choices, key=lambda a: abs(float(wrap(a-angles[i]))))
        # Solve against measured servo directions, not instantaneous ideal steering.
        matrix = self.matrix(angles)
        forces = lsq_linear(np.vstack((matrix, .02*np.eye(4))), np.r_[wrench, np.zeros(4)],
                            bounds=(-limit, limit), method='bvls').x
        pwm = [1500. if abs(f) < 1e-7 else float(np.interp(f, self.force, self.pwm)) for f in forces]
        if not np.isfinite(pwm).all() or not all(1100 <= p <= 1900 for p in pwm):
            raise ValueError('Invalid PWM allocation')
        return pwm, desired.tolist(), matrix @ forces, forces

    def step(self, desired_velocity, measured_velocity, angles, now, limit, neutral=False, feedforward=None):
        desired, measured = np.asarray(desired_velocity, float), np.asarray(measured_velocity, float)
        if not np.isfinite(np.r_[desired, measured, now]).all():
            raise ValueError('Nonfinite control state')
        dt = 0. if self.last is None or now < self.last else now-self.last
        self.last = now
        if neutral:
            self.integral[:] = 0
            return [1500.]*4, list(angles), dict(neutral=True, requested_velocity=[0., 0., 0.])
        error = desired-measured
        kp = np.array([64., 64., 30.])  # Existing four-thruster surge and yaw gains.
        ki = np.array([16., 16., 3.])
        bias = np.zeros(3) if feedforward is None else np.asarray(feedforward, float)
        if bias.shape != (3,) or not np.isfinite(bias).all():
            raise ValueError('Nonfinite corrective-force estimate')
        wanted = kp*error+self.integral+bias
        pwm, servos, delivered, forces = self.allocate(wanted, angles, limit)
        permit = (abs(wanted-delivered) < .02) | (error*(wanted-delivered) < 0)
        self.integral = np.clip(self.integral+permit*ki*error*dt, -4*limit, 4*limit)
        return pwm, servos, dict(neutral=False, requested_velocity=desired.tolist(),
            measured_velocity=measured.tolist(), requested_wrench=wanted.tolist(),
            delivered_wrench=delivered.tolist(), forces=forces.tolist(), integral=self.integral.tolist(),
            feedforward_wrench=bias.tolist(),
            allocation_mode='fixed_diagonal' if self.fixed_azimuth_active else 'steer_to_wrench',
            steering_error_deg=np.degrees(wrap(np.asarray(servos)-angles)).tolist())


def sample_segment(a, b, step, radius):
    a, b = np.asarray(a, float), np.asarray(b, float)
    yaw = float(wrap(b[2]-a[2]))
    # Translation + corner rotational displacement bounds inter-sample motion.
    count = max(1, math.ceil((np.linalg.norm(b[:2]-a[:2])+radius*abs(yaw))/step))
    t = np.linspace(0, 1, count+1)
    return np.column_stack((a[:2]+t[:, None]*(b[:2]-a[:2]), a[2]+t*yaw))


def free_plan(start, goal, snapshot, pc, mc, cfg):
    from incremental_mock_mapping import LocalCollision
    start, goal = np.asarray(start, float), np.asarray(goal, float)
    collision = LocalCollision(snapshot, pc, mc)
    step = pc['path_step_m']
    radius = math.hypot(mc['hull_half_length_m'], pc['hull_half_width_m'])
    epsilon, minimum = cfg['numerical_epsilon_m'], cfg['forward_clearance_m']
    candidates = []

    def segment(a, b):
        return sample_segment(a, b, step, radius)

    def valid(p):
        return collision.clearance(p)+epsilon >= minimum

    def consider(parts, name):
        path = np.vstack([p if i == 0 else p[1:] for i, p in enumerate(parts)])
        clearance = collision.clearance(path)
        if clearance+epsilon < minimum:
            return
        length = float(np.linalg.norm(np.diff(path[:, :2], axis=0), axis=1).sum())
        turn = float(abs(wrap(np.diff(path[:, 2]))).sum())
        directions, reverse = [], 0.
        for d, p in zip(np.diff(path[:, :2], axis=0), path[:-1]):
            along = d @ [math.cos(p[2]), math.sin(p[2])]
            if np.linalg.norm(d) < 1e-8:
                label = 'ROTATE'
            elif abs(along) < .5*np.linalg.norm(d):
                label = 'SWAY'
            else:
                label = 'FORWARD' if along >= 0 else 'REVERSE'
            if along < 0:
                reverse += -along
            if not directions or directions[-1] != label:
                directions.append(label)
        candidates.append(dict(path=path, length_m=length, clearance_m=clearance,
            curvature_per_m=None, reverse_distance_m=reverse, direction_sequence=directions,
            segments=[dict(start_index=0, end_index=len(path)-1, direction=1)], gear_changes=0,
            planner=name, cost=length+.5*turn, map_generation=snapshot['generation']))

    # Fast direct holonomic candidates; all use the same complete hull test.
    consider([segment(start, goal)], 'holonomic_direct')
    for heading in (goal[2], start[2]):
        a, b = np.r_[start[:2], heading], np.r_[goal[:2], heading]
        prefix, suffix = segment(start, a), segment(b, goal)
        if not valid(prefix) or not valid(suffix):
            continue
        direct = segment(a, b)
        if valid(direct):
            consider([prefix, direct, suffix], 'rotate_translate_rotate')
            continue
        # Eight-direction A*, with fixed boat heading; sway is physically allowed.
        spacing = .20
        offsets = [(x, y) for x in (-1, 0, 1) for y in (-1, 0, 1) if x or y]
        origin = a[:2]
        target = tuple(np.rint((b[:2]-origin)/spacing).astype(int))
        bounds = math.ceil((np.linalg.norm(b[:2]-a[:2])+3)/spacing)
        todo = [(0., (0, 0))]; cost = {(0, 0): 0.}; parent = {}; closed = set(); end = None

        def pose(key):
            return np.r_[origin+spacing*np.array(key), heading]

        while todo and len(closed) < 2500:
            _, key = heapq.heappop(todo)
            if key in closed:
                continue
            closed.add(key)
            if math.dist(key, target) <= 1.5 and valid(segment(pose(key), b)):
                end = key
                break
            for dx, dy in offsets:
                nxt = (key[0]+dx, key[1]+dy)
                if max(abs(nxt[0]), abs(nxt[1])) > bounds or nxt in closed:
                    continue
                new_cost = cost[key]+spacing*math.hypot(dx, dy)
                if new_cost >= cost.get(nxt, math.inf) or not valid(segment(pose(key), pose(nxt))):
                    continue
                cost[nxt], parent[nxt] = new_cost, key
                heapq.heappush(todo, (new_cost+np.linalg.norm(pose(nxt)[:2]-b[:2]), nxt))
        if end is not None:
            keys = [end]
            while keys[-1] != (0, 0):
                keys.append(parent[keys[-1]])
            points = [pose(k) for k in keys[::-1]]+[b]
            # Visibility shortcuts retain full swept-hull checking.
            simplified = [points[0]]; i = 0
            while i < len(points)-1:
                j = len(points)-1
                while j > i+1 and not valid(segment(points[i], points[j])):
                    j -= 1
                simplified.append(points[j]); i = j
            consider([prefix]+[segment(x, y) for x, y in zip(simplified, simplified[1:])]+[suffix],
                     'holonomic_fixed_heading_astar')
    return min(candidates, key=lambda c: c['cost']) if candidates else None


def guidance(path, pose, index, speed, cfg):
    from near_quay import tracking_lookahead
    path, pose = np.asarray(path), np.asarray(pose)
    lookahead = tracking_lookahead(speed, cfg)
    progress = route_target(path, pose, index, lookahead=lookahead)
    index, target = progress['index'], progress['target']
    delta = target[:2]-pose[:2]
    norm = np.linalg.norm(delta)
    world = delta*min(.8, speed/max(norm, 1e-9))
    c, s = math.cos(pose[2]), math.sin(pose[2])
    body = np.array([[c, s], [-s, c]]) @ world
    body = limit_translation(body, speed, cfg['maximum_reverse_speed_mps'], cfg['maximum_sway_speed_mps'])
    yaw_error = float(wrap(target[2]-pose[2]))
    yaw_rate = float(np.clip(.6*yaw_error, -cfg['maximum_yaw_rate_rad_s'], cfg['maximum_yaw_rate_rad_s']))
    if norm < .02:
        body[:] = 0.
    return np.r_[body, yaw_rate], index, dict(heading_error_deg=math.degrees(yaw_error),
        path_distance_m=float(np.linalg.norm(progress['projection'][:2]-pose[:2])),
        path_index=index, path_target_index=progress['target_index'],
        path_target_map=target.tolist(), path_projection_map=progress['projection'].tolist(),
        path_progress_mode=progress['mode'], lookahead_m=lookahead)


def validate_remaining_route(plan, start, snapshot, pc, mc, cfg, index=0):
    """Check the current-to-route connection and remaining full swept hull."""
    from incremental_mock_mapping import LocalCollision
    path = plan['path']
    target = route_target(path, start, index)
    radius = math.hypot(mc['hull_half_length_m'], pc['hull_half_width_m'])
    connection = sample_segment(start, target['target'], pc['path_step_m'], radius)
    suffix = path[target['target_index']:]
    # target lies on the segment ending at target_index; sample that remainder.
    join = sample_segment(target['target'], suffix[0], pc['path_step_m'], radius)
    remaining = np.vstack((connection, join[1:], suffix[1:]))
    clearance = LocalCollision(snapshot, pc, mc).clearance(remaining)
    return dict(valid=bool(clearance+cfg['numerical_epsilon_m'] >= cfg['forward_clearance_m']),
                clearance_m=float(clearance), map_generation=snapshot['generation'],
                path_index=target['index'], checked_samples=len(remaining))
