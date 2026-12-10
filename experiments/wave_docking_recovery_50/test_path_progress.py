import importlib.util
import json
import math
from pathlib import Path
import sys
import threading
from types import SimpleNamespace

import numpy as np
import pytest

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path[:0] = [str(HERE), str(ROOT / 'tools')]
from free_motion import guidance, sample_segment, validate_remaining_route
from path_progress import route_target, limit_translation
from drift_recovery import DriftCompensator


def config():
    return json.loads((HERE / 'wave_config.json').read_text())['free_motion']


def test_wave_offset_does_not_trap_progress_at_passed_waypoint():
    path = sample_segment([0, 0, 0], [4, 0, 0], .025, .8)
    velocity, index, audit = guidance(path, [1.2, .4, 0], 0, .3, config())
    assert index >= 47 and velocity[0] > 0 and velocity[1] < 0
    assert audit['path_target_map'][0] > 1.2
    _, following, _ = guidance(path, [1.19, .42, 0], index, .3, config())
    assert following >= index


def test_common_saturation_preserves_correction_direction():
    np.testing.assert_allclose(limit_translation([.3, -.3], .3, .1, .1), [.1, -.1])
    cfg = config()
    d = DriftCompensator(cfg['drift'])
    path = np.array([[0., 0, 0], [5, 0, 0]])
    velocity, _ = d.correct([.3, 0, 0], [2, .6, 0], path, path, False, cfg)
    np.testing.assert_allclose(velocity[:2], [.1, -.1])
    assert velocity[2] == 0


def test_reverse_sway_and_rotation_remain_available():
    cfg = config()
    for goal, axis, sign in [([-2, 0, 0], 0, -1), ([0, 2, 0], 1, 1), ([0, 0, 1], 2, 1)]:
        v, _, _ = guidance(np.array([[0, 0, 0], goal]), [0, 0, 0], 0, .3, cfg)
        assert sign*v[axis] > 0


def test_projection_cannot_skip_a_deliberate_rotation_or_reverse_cusp():
    rotation = np.array([[0., 0, 0], [0, 0, 1], [2, 0, 1]])
    p = route_target(rotation, [.3, 0, 0])
    assert p['mode'] == 'rotation' and p['index'] == 0
    p = route_target(rotation, [0, 0, 1])
    assert p['mode'] == 'translation' and p['index'] == 1
    reverse = np.array([[0., 0, 0], [1, 0, 0], [0, 0, 0]])
    p = route_target(reverse, [.3, .2, 0])
    assert p['index'] == 0 and p['target'][0] > .3
    p = route_target(reverse, [1, 0, 0])
    assert p['index'] == 1 and p['target'][0] < 1


def test_sub_tolerance_rotation_prefix_does_not_pull_boat_to_old_anchor():
    path = np.vstack((sample_segment([0, .4, -.011], [0, .4, 0], .005, .8),
                      sample_segment([0, .4, 0], [0, 0, 0], .005, .8)[1:],
                      sample_segment([0, 0, 0], [2, 0, 0], .005, .8)[1:]))
    velocity, index, audit = guidance(path, [.5, .35, .097], 0, .3, config())
    assert index > 80 and velocity[0] > 0
    assert audit['path_progress_mode'] == 'translation'
    gentle = np.array([[0., 0, -.15], [0, 0, 0], [2, 0, 0]])
    assert route_target(gentle, [.3, .2, -.15])['mode'] == 'translation'


def test_lookahead_ends_at_corner_and_can_reacquire_after_passing_it():
    path = np.array([[0., 0, 0], [1, 0, 0], [1, 2, 0]])
    np.testing.assert_allclose(route_target(path, [.8, 0, 0])['target'], [1, 0, 0])
    p = route_target(path, [1.2, .5, 0])
    assert p['index'] == 1 and p['target'][1] > .5


def test_identical_route_message_does_not_reset_progress():
    from drive_node import FreeDrive
    path = sample_segment([0, 0, 0], [4, 0, 0], .025, .8)
    node = SimpleNamespace(plan=path, index=90, pose=dict(xy=[1, 0], yaw=0),
        intent=dict(sequence=1, goal_epoch=2), reference_epoch=2, callback_max_s={})
    FreeDrive.receive(node, SimpleNamespace(data=json.dumps(dict(sequence=2, goal_epoch=2, path=path.tolist()))))
    assert node.index == 90
    FreeDrive.receive(node, SimpleNamespace(data=json.dumps(dict(sequence=1, goal_epoch=2, path=[[0, 0, 0]]))))
    assert node.index == 90 and len(node.plan) == len(path)
    # Gate crossing changes the goal epoch, not the route. Do not re-project
    # from its beginning (which can select a passed pre-dock junction).
    FreeDrive.receive(node, SimpleNamespace(data=json.dumps(dict(sequence=3, goal_epoch=3, path=path.tolist()))))
    assert node.index == 90


def fixture():
    pc = json.loads((ROOT / 'config/berth_path_demo.json').read_text())
    pc['path_step_m'] = .025
    mc = json.loads((ROOT / 'config/mapped_berth_approach.json').read_text())
    cfg = dict(numerical_epsilon_m=.0005, forward_clearance_m=.15)
    snapshot = dict(grid=np.zeros((100, 100), np.int8),
                    meta=dict(origin=[-3., -3.], resolution=.1), generation=2)
    path = sample_segment([0, 0, 0], [4, 0, 0], .025, 1.)
    return dict(path=path, direction_sequence=['FORWARD']), snapshot, pc, mc, cfg


def test_remaining_full_hull_validation_ignores_only_already_passed_route():
    plan, snap, pc, mc, cfg = fixture()
    snap['grid'][30, 30] = 100  # At old start, behind the current complete hull.
    assert validate_remaining_route(plan, [2, .05, 0], snap, pc, mc, cfg)['valid']
    snap['grid'][30, 60] = 100  # In the remaining route.
    assert not validate_remaining_route(plan, [2, .05, 0], snap, pc, mc, cfg)['valid']


def test_coordinator_retains_route_but_replans_when_full_hull_check_fails(monkeypatch):
    spec = importlib.util.spec_from_file_location('progress_coordinator', HERE / 'wave_docking.py')
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    plan, snap, pc, mc, cfg = fixture()
    node = object.__new__(module.FreeDocking)
    node.lock = threading.RLock()
    node.reference_routes = {1: plan['path']}
    node.recovery_by_epoch = {1: False}
    node.latest_drift = {}
    node.latest_path_progress = dict(generation=4, index=80)
    node.path = plan
    node.path_goal_epoch = node.goal_epoch = 1
    node.path_generation = 4
    node.last_plan_committed = 1
    node.replan_completions = node.accepted_plans = 0
    node.landmarks = SimpleNamespace(locked_id='locked')
    node.done = False
    node.phase = 'INTERNAL_DOCKING'
    node.cfg = dict(wave_control=dict(free_motion=config()))
    node.pc, node.mc = pc, mc
    node.now = lambda: 10.
    rows, calls = [], []
    node.evidence = SimpleNamespace(write=lambda kind, **kw: rows.append(dict(kind=kind, **kw)))
    monkeypatch.setattr(module, 'free_plan', lambda *a: calls.append(a))
    job = dict(kind='path', epoch=1, request=2, start=np.array([2., .05, 0]), goal=[4, 0, 0],
               snapshot=snap, target=dict(berth_id='locked'), planner_cfg=cfg, leg='entry')
    node.planning_job(job)
    assert not calls and node.path_generation == 4 and node.accepted_plans == 0
    assert rows[-1]['retained'] and rows[-1]['remaining_route_validation']['valid']
    snap['grid'][30, 60] = 100
    node.planning_job(dict(job, request=3))
    assert len(calls) == 1 and not rows[-1]['retained']
    assert rows[-1]['reason'] == 'no_full_hull_free_motion_route'
