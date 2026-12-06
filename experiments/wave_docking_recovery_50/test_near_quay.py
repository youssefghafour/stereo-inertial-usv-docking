import importlib.util
import json
from pathlib import Path

import numpy as np
import pytest

from near_quay import approach_speed, tracking_lookahead
from free_motion import guidance
from drift_recovery import DriftCompensator

ROOT = Path(__file__).resolve().parents[2]
CFG = dict(near_quay_speed_mps=.1, near_quay_distance_m=1.5,
           tracking_lookahead_time_s=.55/.3, tracking_lookahead_min_m=.18,
           tracking_lookahead_max_m=.55)
GAP = dict(entrance_centre=[5., 0.], inward_centreline=[1., 0.])


@pytest.mark.parametrize('x,expected', [(0., .3), (3.499, .3), (3.5, .1), (4., .1), (6., .1)])
def test_latest_slam_pose_controls_close_speed_including_inside(x, expected):
    speed, audit = approach_speed(.3, [x, .4], GAP, CFG)
    assert speed == expected
    assert audit['entrance_plane_distance_m'] == 5.-x


def test_default_profile_and_rotated_map():
    assert approach_speed(.3, [4, 0], GAP, {}) == (.3, None)
    assert approach_speed(.3, [0, 4], dict(entrance_centre=[0, 5], inward_centreline=[0, 1]), CFG)[0] == .1
    assert tracking_lookahead(.1, {}) == .55
    assert tracking_lookahead(.3, CFG) == pytest.approx(.55)
    assert tracking_lookahead(.1, CFG) == pytest.approx(.1833333333)


def test_near_speed_remains_bounded_after_drift_correction():
    cfg = json.loads((ROOT/'experiments/wave_docking_recovery_50/wave_config.json').read_text())['free_motion']
    cfg.update(CFG)
    path = np.array([[0., 0, 0], [7., 0, 0]])
    velocity, index, audit = guidance(path, [4., .15, 0], 0, .1, cfg)
    corrected, _ = DriftCompensator(cfg['drift']).correct(velocity, [4., .15, 0], path, path, False, cfg, index)
    assert 0 < corrected[0] <= .1
    assert corrected[1] < 0
    assert audit['path_target_map'][0] == pytest.approx(4.+.1833333333)


@pytest.mark.parametrize('xy,expected', [([0., 0.], .3), ([3.5, 0.], .2),
    ([5.5, 0.], .2), ([6.49, 0.], .2), ([6.5, 0.], .1), ([7., 0.], .1),
    ([6.6, .4], .2)])
def test_entry_speed_changes_at_final_goal_not_entrance(xy, expected):
    cfg = dict(CFG, near_quay_speed_mps=.2, final_stop_distance_m=.5, final_stop_speed_mps=.1)
    speed, audit = approach_speed(.3, xy, GAP, cfg, stop_pose=[7., 0., 0.])
    assert speed == expected
    assert audit['final_stop_distance_m'] == pytest.approx(np.linalg.norm(np.array(xy)-[7., 0.]))
    # Without an internal goal, the pre-dock stage cannot trigger this slow zone.
    assert approach_speed(.3, [6.5, 0.], GAP, cfg)[0] == .2


@pytest.fixture
def entry_coordinator():
    import threading
    from types import SimpleNamespace
    spec = importlib.util.spec_from_file_location('fixed_entry_coordinator',
        ROOT/'experiments/wave_docking_recovery_50/wave_docking.py')
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    node = object.__new__(module.FreeDocking)
    node.lock = threading.RLock()
    node.cfg = dict(freeze_entry_path_near_quay=True,
        wave_control=dict(free_motion=dict(CFG, drift={})))
    node.phase = 'INTERNAL_DOCKING'
    node.goal_pose = [7., 0., 0.]
    node.goal_epoch = node.path_goal_epoch = 3
    node.path_generation = 2
    node.path = dict(path=np.array([[0., 0., 0.], [7., 0., 0.]]), recovery_active=False)
    node.pose = dict(position=[3.49, 0., 0.], yaw=0.)
    node.landmarks = SimpleNamespace(locked_id='post_pair_001', target=lambda: {'coarse_gap': GAP})
    node.reference_routes = {}
    node.recovery_by_epoch = {}
    node.latest_drift = {}
    node.latest_path_progress = {}
    node.replan_completions = 0
    node.now = lambda: 10.
    events = []
    node.evidence = SimpleNamespace(write=lambda kind, **kw: events.append(dict(kind=kind, **kw)))
    return node, module, events


def test_frozen_entry_route_survives_gate_crossing_and_outward_drift(entry_coordinator, monkeypatch):
    node, module, events = entry_coordinator
    assert not node.retain_entry_path(10.)
    node.pose['position'][0] = 3.5
    assert node.retain_entry_path(11.)
    original = node.path['path'].copy()
    node.goal_epoch += 1  # Gate crossed; internal endpoint is unchanged.
    node.pose['position'][0] = 3.0
    assert node.retain_entry_path(12.)
    assert node.path_goal_epoch == node.goal_epoch
    monkeypatch.setattr(module.previous.WaveDocking, 'schedule_plan',
        lambda *a: pytest.fail('Frozen entry route must not submit planning jobs'))
    node.schedule_plan(12.)
    node.planning_job(dict(kind='path', request=22, epoch=3))
    np.testing.assert_array_equal(node.path['path'], original)
    assert not node.path['path'].flags.writeable
    assert node.path_generation == 2 and node.replan_completions == 1
    assert sum(e['kind'] == 'entry_path_frozen' for e in events) == 1


def test_in_flight_replan_cannot_replace_newly_frozen_route(entry_coordinator, monkeypatch):
    node, module, events = entry_coordinator
    node.pc = node.mc = {}
    original = node.path['path'].copy()
    monkeypatch.setattr(module, 'validate_remaining_route', lambda *a: None)

    def expensive_plan(*args):
        node.pose['position'][0] = 3.6  # Boat enters freeze zone during planning.
        return dict(path=np.array([[3.6, 0., 0.], [5., .5, 0.], [7., 0., 0.]]))

    monkeypatch.setattr(module, 'free_plan', expensive_plan)
    node.planning_job(dict(kind='path', request=23, epoch=3, goal=node.goal_pose,
        start=[3.49, 0., 0.], snapshot={}, planner_cfg={}))
    np.testing.assert_array_equal(node.path['path'], original)
    assert node.path_generation == 2
    assert events[-1]['reason'] == 'entry_path_frozen'


def test_temporary_recovery_path_and_predock_stage_are_not_frozen(entry_coordinator):
    node, _, _ = entry_coordinator
    node.pose['position'][0] = 4.
    node.phase = 'PRE_DOCK_ALIGNMENT'
    assert not node.retain_entry_path(10.)
    node.phase = 'INTERNAL_DOCKING'
    node.path['recovery_active'] = True
    assert not node.retain_entry_path(10.)


def test_water_rise_changes_only_fixed_site_vertical_datum():
    spec = importlib.util.spec_from_file_location('water_site_builder', ROOT/'tools/build_vessel_site.py')
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    site = json.loads((ROOT/'config/site_environment.json').read_text())
    spawn = json.loads((ROOT/'config/vessel_spawn.json').read_text())
    old, _ = module.generate(ROOT, site, spawn)
    new, report = module.generate(ROOT, site, spawn, runtime={'mean_water_level_rise_m': .1})
    for a, b in zip(old.getroot().findall('static'), new.getroot().findall('static')):
        pa = np.fromstring(a.find('world_transform').get('xyz'), sep=' ')
        pb = np.fromstring(b.find('world_transform').get('xyz'), sep=' ')
        np.testing.assert_allclose(pb-pa, [0., 0., .1], atol=1e-8)
        if a.find('dimensions') is not None:
            assert a.find('dimensions').attrib == b.find('dimensions').attrib
        else:
            import xml.etree.ElementTree as ET
            assert ET.tostring(a.find('physical')) == ET.tostring(b.find('physical'))
    import xml.etree.ElementTree as ET
    assert ET.tostring(old.getroot().find('robot')) == ET.tostring(new.getroot().find('robot'))
    assert report['water_datum']['mean_water_to_deck_underside_m'] == pytest.approx(.1)
    assert report['water_datum']['mean_water_to_deck_top_m'] == pytest.approx(.4)
