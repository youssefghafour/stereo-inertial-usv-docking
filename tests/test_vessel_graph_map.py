"""Capture anchors, graph corrections, immutable handoff; no truth/ROS inputs."""
from pathlib import Path
import sys
import threading
import time

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT/'tools'), str(ROOT/'experiments/wave_docking')]
from vessel_graph_map import GraphHistory, GraphMapWorker, project, transform
from wave_command_timing import GraphPublishedMap


def pose(x=0., y=0.):
    return dict(position=[x, y, 0.], quaternion=[0., 0., 0., 1.])


def wait_for(predicate):
    end = time.monotonic()+3
    while not predicate():
        assert time.monotonic() < end
        time.sleep(.005)


def test_captured_map_transform_removed_once_and_optimized_anchor_applied():
    history = GraphHistory()
    history.append(1., [11., 2., 0.], [[13., 2., 1.]], pose(10., 2.), pose(1., 0.))
    history.graph(2., {4: (1., transform(pose(1., 0.)))}, {4: transform(pose(20., 3.))})
    _, records, nodes, poses = history.snapshot()
    camera, points, anchor = project(records[0], nodes, poses)
    np.testing.assert_allclose(camera, [21., 3., 0.])
    np.testing.assert_allclose(points, [[23., 3., 1.]])
    assert records[0].source == 1. and anchor == 4
    assert not records[0].points_odom.flags.writeable


def test_nonrigid_graph_updates_correct_each_anchor_and_reject_old_graph():
    h = GraphHistory()
    for t in [1., 5.]:
        h.append(t, [t, 0, 0], [[t+2, 0, 1]], pose(t), pose(t))
    nodes = {1: (1., transform(pose(1))), 5: (5., transform(pose(5)))}
    h.graph(6., nodes, {1: transform(pose(1, 1)), 5: transform(pose(5, -1))})
    _, records, nodes, poses = h.snapshot()
    np.testing.assert_allclose(project(records[0], nodes, poses)[1], [[3, 1, 1]])
    np.testing.assert_allclose(project(records[1], nodes, poses)[1], [[7, -1, 1]])
    assert not h.graph(4., {}, {1: transform(pose(100))})
    assert len(h.snapshot()[3]) == 2
    assert not h.append(1., [0, 0, 0], [[0, 0, 1]], pose(), pose())


def test_updated_raw_keyframe_pose_invalidates_old_projection():
    h = GraphHistory()
    h.graph(1., {1: (1., transform(pose()))}, {1: transform(pose())})
    h.graph(2., {1: (1., transform(pose(1.)))}, {1: transform(pose())})
    assert h.revision == 1


def test_rebuild_removes_old_occupied_and_free_rays_preserves_entry_activation():
    cfg = dict(resolution_m=.1, map_origin_xy=[-2., -2.], map_size_xy_m=[8., 8.])
    grid = GraphPublishedMap(cfg, {}, lambda **_: None)
    try:
        grid.activate(10.)
        nodes = {1: (10., transform(pose()))}
        grid.graph(10., nodes, {1: transform(pose())})
        assert not grid.integrate_observation([0, 0, 0], [[2, 0, 1]], 9., pose(), pose())
        for stamp in [10.1, 10.2, 10.3]:
            grid.integrate_observation([0, 0, 0], [[2, 0, 1]], stamp, pose(), pose())
        wait_for(lambda: grid.generation == 1)
        old = grid.snapshot()
        assert old['grid'][20, 40] == 100 and old['grid'][20, 25] == 0
        grid.graph(11., {}, {1: transform(pose(0, 1))})
        wait_for(lambda: grid.snapshot().get('graph_revision') == 1)
        new = grid.snapshot()
        assert new['grid'][20, 40] == -1 and new['grid'][20, 25] == -1
        assert new['grid'][30, 40] == 100 and new['grid'][30, 25] == 0
        assert old['grid'][20, 40] == 100 and not new['grid'].flags.writeable
        assert grid.last_seen[30, 40] == 10.3
        np.testing.assert_allclose(grid.historical_supported_points, [[2., 1.]])
        assert set(np.unique(new['grid'])) == {-1, 0, 100}
    finally:
        grid.close()


def test_inflight_old_revision_cannot_overwrite_new_graph_or_lose_appended_observation():
    entered, release = threading.Event(), threading.Event()
    published = []

    class SlowMap:
        def activate(self, _):
            self.rows = []

        def integrate(self, camera, points, stamp):
            if not entered.is_set():
                entered.set()
                assert release.wait(2.)
            self.rows.append((stamp, points.copy()))

    worker = GraphMapWorker(SlowMap, lambda grid, rev, n: published.append((rev, n, list(grid.rows))))
    try:
        worker.activate(0.)
        worker.history.graph(1., {1: (0., transform(pose()))}, {1: transform(pose())})
        worker.history.append(1., [0, 0, 0], [[2, 0, 1]], pose(), pose())
        worker.wake.set()
        assert entered.wait(1.)
        worker.history.graph(2., {}, {1: transform(pose(0, 1))})
        worker.history.append(2., [0, 0, 0], [[3, 0, 1]], pose(), pose())
        release.set()
        worker.wake.set()
        wait_for(lambda: published and published[-1][1] == 2)
        revisions = [x[0] for x in published]
        assert revisions == sorted(revisions) and revisions[-1] == 1
        np.testing.assert_allclose(published[-1][2][-1][1], [[3, 1]])
    finally:
        release.set()
        worker.close()
