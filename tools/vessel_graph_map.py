"""Re-register measured observations using RTAB-Map keyframes, never truth.

Raw odometry remains continuous. Each observation is kept in that frame;
optimized keyframe poses supply a piecewise rigid odom-to-map correction.
Rebuilding replays both endpoints AND free rays with their original stamps.
"""
from dataclasses import dataclass
import threading

import numpy as np
from scipy.spatial.transform import Rotation


def transform(pose):
    result = np.eye(4)
    result[:3, :3] = Rotation.from_quat(pose['quaternion']).as_matrix()
    result[:3, 3] = pose['position']
    return result


def apply(matrix, points):
    return np.asarray(points) @ matrix[:3, :3].T + matrix[:3, 3]


def frozen(value):
    result = np.array(value, dtype=float, copy=True)
    if not np.isfinite(result).all():
        raise ValueError('Nonfinite graph-map observation')
    result.flags.writeable = False
    return result


@dataclass(frozen=True)
class Observation:
    source: float
    camera_odom: np.ndarray
    points_odom: np.ndarray


class GraphHistory:
    def __init__(self):
        self.lock = threading.Lock()
        self.observations = []
        self.nodes = {}  # id -> (capture stamp, raw odometry SE3)
        self.poses = {}
        self.graph_stamp = -float('inf')
        self.revision = 0
        self.last_source = -float('inf')

    def append(self, source, camera_map, points_map, capture_map, capture_odom):
        # Undo the capture-time map transform once, retaining full xyz.
        matrix = transform(capture_odom) @ np.linalg.inv(transform(capture_map))
        observation = Observation(float(source), frozen(apply(matrix, camera_map)),
                                  frozen(apply(matrix, points_map)))
        with self.lock:
            if source <= self.last_source:
                return False
            self.observations.append(observation)
            self.last_source = source
        return True

    def graph(self, stamp, nodes, poses):
        """Reject old graph messages; retain node odometry, replace optimized poses."""
        nodes = {int(k): (float(t), frozen(matrix)) for k, (t, matrix) in nodes.items()}
        poses = {int(k): frozen(matrix) for k, matrix in poses.items()}
        with self.lock:
            if stamp < self.graph_stamp:
                return False
            # New keyframes do not invalidate already assigned anchors. Changed
            # historical poses (or removed nodes) require a complete rebuild.
            changed = any(k not in poses or not np.allclose(v, poses[k], atol=1e-7, rtol=0)
                          for k, v in self.poses.items())
            changed |= any(k in self.nodes and
                           not np.allclose(self.nodes[k][1], value[1], atol=1e-7, rtol=0)
                           for k, value in nodes.items())
            self.nodes.update(nodes)
            self.poses = poses
            self.graph_stamp = stamp
            if changed:
                self.revision += 1
        return True

    def snapshot(self):
        with self.lock:
            return (self.revision, tuple(self.observations), dict(self.nodes), dict(self.poses))


def project(observation, nodes, poses, anchor=None):
    available = set(nodes) & set(poses)
    if not available:
        return None
    if anchor not in available:
        anchor = min(available, key=lambda k: (abs(nodes[k][0]-observation.source), k))
    correction = poses[anchor] @ np.linalg.inv(nodes[anchor][1])
    return (apply(correction, observation.camera_odom),
            apply(correction, observation.points_odom), anchor)


class GraphMapWorker:
    """One map writer, short reference swaps; never holds the controller lock.

    Append while rebuilding is allowed. Revisions are published monotonically;
    a pending newer revision is coalesced into the next rebuild. Discarding all
    completed work whenever another graph arrives would starve the map forever.
    Reader snapshots never combine two graph revisions or relabel old stamps.
    """
    def __init__(self, factory, publish, audit=lambda **_: None):
        self.history = GraphHistory()
        self.factory, self.publish, self.audit = factory, publish, audit
        self.activation = None
        self.anchors = {}
        self.wake = threading.Event()
        self.closed = False
        self.thread = threading.Thread(target=self.run, name='graph_map_rebuild', daemon=True)
        self.thread.start()

    def activate(self, stamp):
        self.activation = float(stamp)
        self.wake.set()

    def run(self):
        import time
        current, revision, count, published_revision = None, -1, 0, -1
        supported = np.empty((0, 2))
        while not self.closed:
            self.wake.wait(.2)
            self.wake.clear()
            if self.activation is None:
                continue
            rev, observations, nodes, poses = self.history.snapshot()
            if not (set(nodes) & set(poses)):
                continue
            if current is not None and rev == revision and len(observations) == count:
                continue
            start = time.monotonic()
            rebuilding = current is None or rev != revision
            if rebuilding:
                current = self.factory()
                current.activate(self.activation)
                count = 0
                supported = np.empty((0, 2))
            try:
                for observation in observations[count:]:
                    camera, points, anchor = project(observation, nodes, poses,
                                                    self.anchors.get(observation.source))
                    self.anchors[observation.source] = anchor
                    current.integrate(camera[:2], points[:, :2], observation.source)
                    points_supported = getattr(current, 'last_supported_points', np.empty((0, 2)))
                    if len(points_supported):
                        new_points = np.unique(np.round(points_supported/.05), axis=0)*.05
                        supported = np.unique(np.vstack((supported, new_points)), axis=0)
                # Preserve the entry extractor's existing measured-point
                # representation, rather than replacing it with grid centres.
                current.graph_supported_points = supported
                if rev < published_revision:
                    raise RuntimeError('Out-of-order graph-map publication')
                self.publish(current, rev, len(observations))
                published_revision = rev
                with self.history.lock:
                    pending_revision = self.history.revision
                if pending_revision > rev:
                    self.audit(kind='graph_map_pending_revision', published_revision=rev,
                               pending_revision=pending_revision)
                    self.wake.set()
                count, revision = len(observations), rev
                if rebuilding:
                    self.audit(kind='graph_map_rebuilt', graph_revision=rev,
                               observations=count, duration_s=time.monotonic()-start,
                               original_source_stamps_preserved=True)
            except Exception as error:
                self.audit(kind='graph_map_error', error=repr(error))
                current = None

    def close(self):
        self.closed = True
        self.wake.set()
        self.thread.join()
