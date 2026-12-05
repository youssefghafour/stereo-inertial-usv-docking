"""Wave-only command timing and completed-map handoff; no actuator policy."""
from collections import deque
import copy
import json
import math
import threading
import time

import numpy as np

from wave_mapping import ConfirmedObservedMap
from incremental_mock_mapping import ObservedMap
from vessel_graph_map import GraphMapWorker


class NumericCellMap(ObservedMap):
    """Same ray/score algorithm, numeric cell keys instead of structured sort.

    x*height+y preserves the original lexicographic (x,y) ordering and first
    endpoint selection. NumPy numeric sorts release the GIL, unlike its large
    two-column structured sort. No resolution, ray, score or filter changes.
    """
    def integrate(self, camera_xy, endpoints_xy, source_stamp):
        if (self.activation_stamp is None or source_stamp <= self.activation_stamp or
                source_stamp <= self.last_source or not len(endpoints_xy)):
            return False
        points = np.asarray(endpoints_xy, float)
        if not np.isfinite(points).all() or not np.isfinite(camera_xy).all():
            raise ValueError('Non-finite stereo map coordinates')
        ends = self.indices(points)
        keep = self.inside(ends)
        ends, points = ends[keep], points[keep]
        height = self.shape[0]
        _, unique = np.unique(ends[:, 0]*height+ends[:, 1], return_index=True)
        ends, points = ends[unique], points[unique]
        if len(points):
            # Vectorized form of the same independent linspace rays. Preserve
            # endpoint order, first-per-cell choice, scores and source stamps.
            vectors = points-np.asarray(camera_xy)
            distances = np.linalg.norm(vectors, axis=1)
            counts = np.maximum(2, np.ceil(distances/(self.resolution*.5))).astype(int)
            stops = np.maximum(0., 1-self.resolution*1.5/np.maximum(distances, .01))
            owners = np.repeat(np.arange(len(points)), counts)
            indices = np.arange(counts.sum())-np.repeat(np.cumsum(counts)-counts, counts)
            fractions = indices*(stops/(counts-1))[owners]
            fractions[indices == counts[owners]-1] = stops[owners[indices == counts[owners]-1]]
            cells = self.indices(np.asarray(camera_xy)+fractions[:, None]*vectors[owners])
            cells = cells[self.inside(cells)]
            keys = np.unique(cells[:, 0]*height+cells[:, 1])
            x, y = np.divmod(keys, height)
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


class NumericConfirmedMap(ConfirmedObservedMap, NumericCellMap):
    """Keep confirmation unchanged; super().integrate uses the numeric kernel."""


class TimingTrace:
    """Bounded in-memory producer; only the report worker writes timing JSONL."""
    def __init__(self, path):
        self.path = path
        self.rows = deque(maxlen=50000)
        self.lock = threading.Lock()
        self.dropped = 0

    def record(self, kind, **values):
        row = dict(kind=kind, monotonic_s=time.monotonic(), **values)
        with self.lock:
            self.dropped += int(len(self.rows) == self.rows.maxlen)
            self.rows.append(row)

    def flush(self):
        with self.lock:
            rows = list(self.rows)
            self.rows.clear()
        with self.path.open('a') as stream:
            for row in rows:
                stream.write(json.dumps(row)+'\n')


class TimedRLock:
    """Measure outer lock waits/holds without doing file I/O under the lock."""
    def __init__(self):
        self._lock = threading.RLock()
        self._local = threading.local()
        self._records = deque(maxlen=10000)
        self._records_lock = threading.Lock()

    def __enter__(self):
        began = time.monotonic()
        self._lock.acquire()
        acquired = time.monotonic()
        depth = getattr(self._local, 'depth', 0)
        if depth == 0:
            self._local.start, self._local.wait = acquired, acquired-began
        self._local.depth = depth+1
        return self

    def __exit__(self, *_):
        self._local.depth -= 1
        outer = self._local.depth == 0
        if outer:
            row = dict(thread=threading.current_thread().name,
                       wait_s=self._local.wait,
                       hold_s=time.monotonic()-self._local.start)
        self._lock.release()
        if outer:
            with self._records_lock:
                self._records.append(row)

    def drain(self):
        with self._records_lock:
            rows = list(self._records)
            self._records.clear()
        return rows


class AdvancingControl:
    """Wall timer may compute only when ROS time advances; never a PWM repeater.

    A paused /clock produces no upstream heartbeat. The unchanged wall-time
    command guard therefore still expires normally. Control dt stays ROS time.
    """
    def __init__(self):
        self.last_ros = None

    def ready(self, now):
        if not math.isfinite(now) or now <= 0:
            return False
        if self.last_ros is not None and now <= self.last_ros:
            if now < self.last_ros:
                self.last_ros = now
            return False
        self.last_ros = now
        return True


class PublishedObservedMap:
    """One writer owns the mutable map; readers see completed immutable views.

    Ray integration and array copies never acquire the controller lock. The
    small swap lock only transfers a reference, including its generation and
    original observation stamp. Mapping and confirmation rules are unchanged.
    """
    def __init__(self, cfg, confirmation):
        self._map = NumericConfirmedMap(cfg, confirmation)
        self._writer_lock = threading.Lock()
        self._swap_lock = threading.Lock()
        self.shape = self._map.shape
        self.origin = self._map.origin.copy()
        self.resolution = self._map.resolution
        self._published = self._make_view()

    def _make_view(self):
        snapshot = self._map.snapshot()
        grid = snapshot['grid']
        grid.flags.writeable = False
        seen = self._map.last_seen.copy()
        seen.flags.writeable = False
        observed = int(np.count_nonzero(grid >= 0))
        occupied = int(np.count_nonzero(grid > 0))
        stats = dict(generation=snapshot['generation'],
            source_stamp_s=snapshot['source_stamp'] if math.isfinite(snapshot['source_stamp']) else None,
            observed_cells=observed, occupied_cells=occupied,
            observed_percent=observed/grid.size*100,
            free_percent=(observed-occupied)/grid.size*100,
            unknown_percent=(grid.size-observed)/grid.size*100,
            total_cells=grid.size, observed_area_m2=observed*self.resolution**2)
        supported = self._map.last_supported_points.copy()
        supported.flags.writeable = False
        return dict(snapshot=snapshot, last_seen=seen, stats=stats,
            activation_stamp=self._map.activation_stamp, supported=supported,
            confirmation=copy.deepcopy(self._map.confirmation_audit))

    def view(self):
        with self._swap_lock:
            return self._published

    def _commit(self):
        view = self._make_view()
        with self._swap_lock:
            self._published = view

    def activate(self, stamp):
        with self._writer_lock:
            self._map.activate(stamp)
            # Activation changes metadata only; no full-map copy on control.
            with self._swap_lock:
                self._published = dict(self._published, activation_stamp=self._map.activation_stamp)

    def integrate(self, camera, points, source):
        with self._writer_lock:
            changed = self._map.integrate(camera, points, source)
            self._commit()
            return changed

    def snapshot(self):
        return dict(self.view()['snapshot'])

    def statistics(self):
        return dict(self.view()['stats'])

    @property
    def generation(self):
        return self.view()['snapshot']['generation']

    @property
    def activation_stamp(self):
        return self.view()['activation_stamp']

    @property
    def last_seen(self):
        return self.view()['last_seen']

    @property
    def last_supported_points(self):
        return self.view()['supported']

    @property
    def confirmation_audit(self):
        return self.view()['confirmation']


class GraphPublishedMap(PublishedObservedMap):
    """SLAM-only variant: rebuild historical rays after graph optimization."""
    def __init__(self, cfg, confirmation, audit):
        super().__init__(cfg, confirmation)
        self.graph_worker = GraphMapWorker(lambda: NumericConfirmedMap(cfg, confirmation),
                                          self.publish_rebuilt, audit)

    def publish_rebuilt(self, completed, revision, observations):
        self._map = completed
        view = self._make_view()
        view['snapshot'].update(graph_revision=revision, anchored_observations=observations)
        view['stats'].update(graph_revision=revision, anchored_observations=observations)
        history = completed.graph_supported_points.copy()
        history.flags.writeable = False
        view['supported_history'] = history
        with self._swap_lock:
            self._published = view

    def activate(self, stamp):
        super().activate(stamp)
        self.graph_worker.activate(stamp)

    def graph(self, stamp, nodes, poses):
        changed = self.graph_worker.history.graph(stamp, nodes, poses)
        if changed:
            self.graph_worker.wake.set()

    def integrate_observation(self, camera, points, source, capture_map, capture_odom):
        if self.activation_stamp is None or source <= self.activation_stamp:
            return False
        changed = self.graph_worker.history.append(source, camera, points, capture_map, capture_odom)
        if changed:
            self.graph_worker.wake.set()
        return changed

    def integrate(self, *args):
        raise RuntimeError('Graph map requires stamped 3D observations and capture odometry')

    @property
    def historical_supported_points(self):
        return self.view().get('supported_history', np.empty((0, 2)))

    def close(self):
        self.graph_worker.close()
