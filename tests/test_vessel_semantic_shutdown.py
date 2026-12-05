"""Signals stop the executor before message handles/context are invalidated."""
import sys
import threading
from pathlib import Path
from types import SimpleNamespace as NS

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'tools'))
import vessel_slam_semantic as semantic
from check_vessel_drift_weighting import depth_weights, refine


def test_orderly_shutdown_finishes_take_before_destroying_handles(monkeypatch):
    stopped = threading.Event()
    events = []
    monkeypatch.setattr(semantic.rclpy, 'ok', lambda: True)
    def spin(**_):
        events.append('take_begin')
        stopped.set()  # SIGINT/SIGTERM requests exit, not context invalidation.
        events.append('take_end')
    node = NS(timers=[NS(cancel=lambda: events.append('cancel_timer'))],
              destroy_node=lambda: events.append('destroy'))
    executor = NS(add_node=lambda _: events.append('add'), spin_once=spin,
                  shutdown=lambda: events.append('executor_shutdown'),
                  remove_node=lambda _: events.append('remove'))
    semantic.spin_until_stopped(node, stopped, executor)
    assert events == ['add', 'take_begin', 'take_end', 'cancel_timer',
                      'executor_shutdown', 'remove', 'destroy']


def test_runtime_conversion_error_is_not_hidden(monkeypatch):
    events = []
    monkeypatch.setattr(semantic.rclpy, 'ok', lambda: True)
    def fail(**_): raise RuntimeError('runtime conversion fault')
    node = NS(timers=[], destroy_node=lambda: events.append('destroy'))
    executor = NS(add_node=lambda _: None, spin_once=fail, shutdown=lambda: None,
                  remove_node=lambda _: None)
    with pytest.raises(RuntimeError, match='runtime conversion fault'):
        semantic.spin_until_stopped(node, threading.Event(), executor)
    assert events == ['destroy']


def test_depth_weights_keep_all_points_without_modifying_depth():
    z = np.array([1., 8., 16., 30.]); original = z.copy()
    np.testing.assert_allclose(depth_weights(z), [1, 1, .25, (8/30)**2])
    np.testing.assert_array_equal(z, original)
    with pytest.raises(ValueError): depth_weights([float('nan')])


def test_weighted_fit_preserves_exact_calibrated_solution():
    import cv2
    rng = np.random.default_rng(3)
    points = rng.uniform([-2, -2, 2], [2, 2, 25], (60, 3))
    k = np.array([[300., 0, 320.], [0, 300., 240.], [0, 0, 1.]])
    pixels, _ = cv2.projectPoints(points, np.zeros(3), np.zeros(3), k, None)
    x, error, _, success = refine(points, pixels.reshape(-1, 2), k,
                                  np.array([.001, 0, 0, .01, 0, 0]), depth_weights(points[:, 2]))
    assert success and error.max() < 1e-6
    np.testing.assert_allclose(x, 0, atol=1e-6)
