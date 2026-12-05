"""Offline timing/handoff checks; no simulator or physical actuator output."""
import json
from pathlib import Path
import sys
import threading
import time
from types import SimpleNamespace

import numpy as np
import pytest

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE/'baseline/tools')]
from wave_command_timing import (AdvancingControl, PublishedObservedMap,
                                 TimedRLock, TimingTrace, NumericCellMap)
from wave_mapping import ConfirmedObservedMap
from incremental_mock_mapping import ObservedMap

CFG = dict(resolution_m=.025, map_origin_xy=[0., -3.], map_size_xy_m=[15., 8.])


def test_numeric_cell_sort_preserves_first_endpoint_rays_scores_and_timestamps():
    old, new = ObservedMap(CFG), NumericCellMap(CFG)
    old.activate(0.)
    new.activate(0.)
    rng = np.random.default_rng(42)
    for source in range(1, 9):
        # Include duplicate-cell endpoints, repeats and points outside the map.
        points = rng.uniform([-1., -4.], [16., 6.], size=(45, 2))
        points = np.vstack((points, points[:10]+.00001, points[:10], [[0., -3.], [15., 5.]]))
        camera = rng.uniform([0., -2.], [5., 2.])
        assert old.integrate(camera, points, source) == new.integrate(camera, points, source)
        for field in ('score', 'observed', 'last_seen'):
            np.testing.assert_array_equal(getattr(old, field), getattr(new, field))
        np.testing.assert_array_equal(old.snapshot()['grid'], new.snapshot()['grid'])


def test_complete_map_views_match_original_and_never_change_after_publication():
    reference, published = ConfirmedObservedMap(CFG, {}), PublishedObservedMap(CFG, {})
    for grid in (reference, published):
        grid.activate(10.)
    old = published.view()
    old_grid = old['snapshot']['grid'].copy()
    for source in (10.1, 10.2, 10.3, 10.4):
        points = np.array([[4., .2], [4.1, .5]])
        assert reference.integrate([.5, 0.], points, source) == published.integrate([.5, 0.], points, source)
        np.testing.assert_array_equal(reference.snapshot()['grid'], published.snapshot()['grid'])
        np.testing.assert_array_equal(reference.last_seen, published.last_seen)
        assert published.statistics() == pytest.approx(reference.statistics())
        assert not published.snapshot()['grid'].flags.writeable
    np.testing.assert_array_equal(old['snapshot']['grid'], old_grid)
    assert old['snapshot']['generation'] == 0
    assert published.generation == 2
    assert set(np.unique(published.snapshot()['grid'])) == {-1, 0, 100}


def test_slow_map_update_cannot_hold_reader_or_controller_lock():
    grid = PublishedObservedMap(CFG, {})
    grid.activate(10.)
    entered, release, finished = threading.Event(), threading.Event(), threading.Event()
    original = grid._map.integrate

    def blocked(*args):
        entered.set()
        assert release.wait(2.)
        return original(*args)

    grid._map.integrate = blocked
    writer = threading.Thread(target=lambda: grid.integrate([0., 0.], np.array([[4., 0.]]), 10.1))
    writer.start()
    assert entered.wait(1.)
    observed = []

    def read():
        observed.append(grid.snapshot())
        observed.append(grid.statistics())
        finished.set()

    reader = threading.Thread(target=read)
    reader.start()
    try:
        assert finished.wait(.15), 'Reader waited for ray integration'
        assert observed[0]['generation'] == 0
    finally:
        release.set()
        writer.join()
        reader.join()


def test_clock_pause_does_not_feed_watchdog_and_reset_skips_one_update():
    gate = AdvancingControl()
    assert not gate.ready(0.)
    assert gate.ready(10.)
    assert all(not gate.ready(10.) for _ in range(20))
    assert not gate.ready(9.)
    assert gate.ready(9.01)
    assert not gate.ready(float('nan'))


def test_timed_reentrant_lock_records_one_outer_hold_and_wait():
    lock = TimedRLock()
    with lock:
        with lock:
            pass
    rows = lock.drain()
    assert len(rows) == 1 and rows[0]['hold_s'] >= 0 and rows[0]['wait_s'] >= 0
    assert not lock.drain()


def test_trace_is_incremental_and_retains_source_vs_monotonic_times(tmp_path):
    trace = TimingTrace(tmp_path/'timing.jsonl')
    trace.record('publish', source_ros_s=4., pwm=[1500.]*4)
    trace.flush()
    trace.record('publish', source_ros_s=4.1, pwm=[1501.]*4)
    trace.flush()
    rows = [json.loads(line) for line in trace.path.read_text().splitlines()]
    assert len(rows) == 2 and rows[1]['source_ros_s'] == 4.1
    assert rows[1]['monotonic_s'] >= rows[0]['monotonic_s']
    assert trace.dropped == 0


def test_real_wave_callback_recomputes_and_does_not_repeat_on_paused_clock(tmp_path):
    from wave_docking import WaveDocking
    now, outputs = [10.], []
    node = SimpleNamespace(lock=TimedRLock(), closing=False, clock_gate=AdvancingControl(),
        now=lambda: now[0], tick=lambda: outputs.append(now[0]),
        timing=TimingTrace(tmp_path/'trace.jsonl'), command_period_s=.05, last_callback_mono=None)
    for stamp in (10., 10., 10.1, 10.1, 10.2):
        now[0] = stamp
        WaveDocking.command_tick(node)
    assert outputs == [10., 10.1, 10.2]
    node.closing = True
    now[0] = 10.3
    WaveDocking.command_tick(node)
    assert len(outputs) == 3


def test_slow_reporting_is_not_executed_in_control_callback():
    from wave_docking import WaveDocking
    from decoupled_stereo import LatestWorker
    entered, release = threading.Event(), threading.Event()
    errors = []

    def report(_):
        entered.set()
        if not release.wait(2.):
            raise AssertionError('report not released')

    worker = LatestWorker('test_report', report, lambda _, error: errors.append(error))
    node = SimpleNamespace(report_worker=worker, report_process=object(), closing=False)
    try:
        WaveDocking.save_progress(node, 10.)
        assert entered.wait(1.)
        WaveDocking.save_progress(node, 11.)
        WaveDocking.save_progress(node, 12.)
        assert worker.pending == 12.  # latest-only, no control-thread report work
    finally:
        release.set()
        worker.close()
    assert not errors


def test_map_ros_serialization_preserves_unknown_and_python_dimensions():
    from nav_msgs.msg import OccupancyGrid
    from rclpy.serialization import serialize_message, deserialize_message
    grid = PublishedObservedMap(CFG, {})
    msg = OccupancyGrid()
    msg.info.height, msg.info.width = grid.shape
    msg.data = grid.snapshot()['grid'].ravel().tolist()
    recovered = deserialize_message(serialize_message(msg), OccupancyGrid)
    assert type(msg.info.width) is int and type(msg.info.height) is int
    assert set(recovered.data) == {-1}
