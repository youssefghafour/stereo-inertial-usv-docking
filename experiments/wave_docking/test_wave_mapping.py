"""No ROS/simulator or model needed: fixed-frame map confirmation regression."""
import json
from pathlib import Path
import sys

import numpy as np
import pytest

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE/'baseline/tools')]
from incremental_mock_mapping import ObservedMap
from wave_mapping import ConfirmedObservedMap


CFG = dict(resolution_m=.025, map_origin_xy=[0., -3.], map_size_xy_m=[15., 8.])


def make_map():
    grid = ConfirmedObservedMap(CFG, {})
    grid.activate(10.)
    return grid


def value(grid, xy):
    x, y = grid.indices(np.array(xy))
    return grid.snapshot()['grid'][y, x]




def test_three_independent_observations_promote_exact_current_endpoint():
    grid = make_map()
    for t, x in [(10.1, 4.), (10.3, 4.04)]:
        assert not grid.integrate([.5, 0.], np.array([[x, .2]]), t)
    assert grid.integrate([.5, 0.], np.array([[4.08, .2]]), 10.5)
    np.testing.assert_array_equal(grid.last_supported_points, [[4.08, .2]])
    assert value(grid, [4.08, .2]) == 100
    assert value(grid, [2., .08]) == 0
    assert value(grid, [7., 3.]) == -1


def test_repeated_or_out_of_order_source_is_not_independent_support():
    grid = make_map()
    p = np.array([[4., 0.]])
    for t in [10.1, 10.1, 10.1, 10.05]:
        assert not grid.integrate([0., 0.], p, t)
    assert len(grid.history) == 1
    assert not grid.integrate([0., 0.], p, 10.2)
    assert grid.integrate([0., 0.], p, 10.3)


def test_expired_observations_cannot_confirm_a_new_point():
    grid = make_map()
    p = np.array([[4., 0.]])
    for t in [10.1, 10.2, 12.0]:
        assert not grid.integrate([0., 0.], p, t)
    assert len(grid.history) == 1
    assert value(grid, p[0]) == -1


def test_confirmed_map_remains_behind_boat_and_new_unknown_stays_unknown():
    grid = make_map()
    for t in [10.1, 10.3, 10.5]:
        grid.integrate([.5, 0.], np.array([[4., 0.]]), t)
    grid.integrate([6., 0.], np.array([[9., 2.]]), 14.)
    assert value(grid, [4., 0.]) == 100
    assert value(grid, [9., 2.]) == -1


def test_motion_registered_endpoints_match_and_camera_frame_endpoints_do_not():
    # Three camera poses see the same map point; SE(2) inverse/forward here
    # checks the fixed-frame contract without supplying any simulator pose.
    fixed = np.array([[4., 1.]])
    grid, incorrect = make_map(), make_map()
    for t, translation, yaw in [(10.1, [0., 0.], 0.), (10.3, [.5, 0.], .2),
                                 (10.5, [1., .2], .4)]:
        c, s = np.cos(yaw), np.sin(yaw)
        rotation = np.array([[c, -s], [s, c]])
        local = (fixed-translation)@rotation
        grid.integrate(translation, local@rotation.T+translation, t)
        incorrect.integrate(translation, local, t)
    assert value(grid, fixed[0]) == 100
    assert not np.any(incorrect.snapshot()['grid'] > 0)


def test_partial_confirmation_keeps_real_surface_but_not_transient_return():
    grid = make_map()
    wall = np.column_stack((np.full(20, 5.), np.linspace(-.5, .5, 20)))
    for i, t in enumerate([10.1, 10.3, 10.5]):
        points = np.vstack((wall, [[2.+i, 2.]]))
        grid.integrate([0., 0.], points, t)
    assert len(grid.last_supported_points) == len(wall)
    assert value(grid, [5., .5]) == 100
    assert value(grid, [4., 2.]) == -1


@pytest.mark.parametrize('points', [np.array([[np.nan, 1.]]), np.array([[np.inf, 1.]]), np.array([1., 2.])])
def test_invalid_endpoints_are_rejected(points):
    with pytest.raises(ValueError):
        make_map().integrate([0., 0.], points, 10.1)


def test_entry_map_needs_its_own_post_activation_observations():
    main = make_map()
    for t in [10.1, 10.3, 10.5]:
        main.integrate([0., 0.], np.array([[4., 0.]]), t)
    entry = ConfirmedObservedMap(CFG, {})
    entry.activate(11.)
    assert not entry.integrate([0., 0.], np.array([[4., 0.]]), 10.5)
    for t in [11.1, 11.3]:
        assert not entry.integrate([0., 0.], np.array([[4., 0.]]), t)
    assert entry.integrate([0., 0.], np.array([[4., 0.]]), 11.5)
    assert main.generation == 1
