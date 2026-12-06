"""One complete route, including the pre-dock/entry transition; offline only."""
import importlib.util
import json
from pathlib import Path
import threading
from types import SimpleNamespace

import numpy as np
import pytest

from single_docking_route import plan_complete_route

ROOT = Path(__file__).resolve().parents[2]
RUN = Path(__file__).resolve().parent/'fixtures/single_docking_route'


def test_recorded_initial_map_supports_complete_route():
    from incremental_mock_mapping import LocalCollision
    stem = RUN/'accumulated_at_berth_lock'
    meta = json.loads(stem.with_suffix('.json').read_text())
    z = np.load(stem.with_suffix('.npz'))
    snap = dict(grid=z['grid'], meta=dict(resolution=float(z['resolution']), origin=z['origin'].tolist()),
                generation=int(z['generation']), source_stamp=float(z['source_stamp']))
    cfg = json.loads((RUN/'docking.json').read_text())
    pc = json.loads((ROOT/'config/berth_path_demo.json').read_text())
    pc['path_step_m'] = cfg['planner_path_step_m']
    mc = json.loads((ROOT/'config/mapped_berth_approach.json').read_text())
    start = [*meta['pose']['position'][:2], meta['pose']['yaw']]
    job = dict(start=start, target=meta['landmark'], snapshot=snap, planner_cfg=cfg)
    plan, geometry, audit = plan_complete_route(job, pc, mc, cfg)
    assert plan is not None and audit['reason'] is None
    assert geometry['rear_boundary_visible'] and geometry['rear_wall_support_cells'] > 0
    np.testing.assert_allclose(plan['path'][0], start)
    np.testing.assert_allclose(plan['path'][-1], geometry['internal_dock_pose'])
    np.testing.assert_allclose(plan['path'][plan['stage_indices'][1]], meta['landmark']['predock_pose'])
    np.testing.assert_allclose(plan['path'][plan['stage_indices'][2]], geometry['gate_crossing_pose'])
    clearance = LocalCollision(snap, pc, mc).clearance(plan['path'])
    assert clearance == pytest.approx(plan['clearance_m'])
    assert clearance + cfg['numerical_epsilon_m'] >= cfg['forward_clearance_m']
    assert all(a['end_index'] == b['start_index'] for a, b in zip(plan['segments'], plan['segments'][1:]))


def coordinator():
    spec = importlib.util.spec_from_file_location('single_route_coordinator',
        ROOT/'experiments/wave_docking_recovery_50/wave_docking.py')
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    node = object.__new__(module.FreeDocking)
    node.cfg = dict(single_docking_route=True)
    node.lock = threading.RLock()
    route = np.array([[0., 0., 0.], [3., 0., 0.], [5., 0., 0.], [6., 0., 0.]])
    route.setflags(write=False)
    node.complete_docking_route = dict(plan=dict(path=route), berth_id='post_pair_001')
    node.path = node.complete_docking_route['plan']
    node.goal_epoch = node.path_goal_epoch = node.path_generation = 1
    node.reference_routes = {}
    node.recovery_by_epoch = {}
    node.replan_completions = 0
    node.now = lambda: 20.
    node.phase = 'PRE_DOCK_ALIGNMENT'
    node.geometry = {'internal_dock_pose': [6., 0., 0.]}
    events = []
    node.evidence = SimpleNamespace(write=lambda kind, **kw: events.append(dict(kind=kind, **kw)))
    return node, module, events


def test_approach_entry_and_gate_cannot_replace_complete_route(monkeypatch):
    node, module, events = coordinator()
    original = node.path['path']

    def inherited_transition(n, phase, now):
        n.phase = phase
        n.goal_epoch += 1
        n.path = None  # Reproduce the old pre-dock path retirement.

    monkeypatch.setattr(module.previous.WaveDocking, 'transition', inherited_transition)
    monkeypatch.setattr(module.previous.WaveDocking, 'schedule_plan',
        lambda *a: pytest.fail('No replanning after complete route lock'))
    for phase in ['PRE_DOCK_ALIGNMENT', 'ENTRY_MAPPING', 'ENTRANCE_GEOMETRY_REFINEMENT',
                  'INTERNAL_ENTRY_PLANNING', 'INTERNAL_DOCKING']:
        node.transition(phase, 20.)
        node.schedule_plan(20.)
        node.planning_job(dict(kind='path', request=100, epoch=node.goal_epoch-1))
        assert node.path['path'] is original
        assert not original.flags.writeable and node.path_generation == 1
        assert node.path_goal_epoch == node.goal_epoch
    node.goal_epoch += 1  # Gate bookkeeping cannot regenerate the internal leg.
    node.schedule_plan(21.)
    assert node.path['path'] is original
    assert all(e['reason'] == 'complete_docking_route_locked' for e in events)


def test_geometry_or_collision_failure_never_locks_partial_route(monkeypatch):
    import single_docking_route as planner
    monkeypatch.setattr(planner, 'refine_post_pair', lambda *a: (None, 'wall_not_observed', []))
    job = dict(snapshot=dict(grid=np.zeros((1, 1), dtype=np.int8)), target={})
    plan, geometry, audit = planner.plan_complete_route(job, {}, {}, {})
    assert plan is None and geometry is None and audit['reason'] == 'wall_not_observed'
