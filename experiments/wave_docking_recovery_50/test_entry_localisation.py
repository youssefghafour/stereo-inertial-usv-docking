"""Offline regressions for the two recorded entry failures; no ROS nodes."""
import ast
import json
import threading
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]


def test_handover_keeps_stereo_input_processing_and_only_freezes_metric_map_output():
    # Execute the actual subclass with an instrumented parent, without loading models.
    tree = ast.parse((HERE/'wave_semantic.py').read_text())
    definition = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == 'MeasuredStereo')
    calls = []

    class Parent:
        def receive(self, message): calls.append(('stereo', message))
        def process(self): calls.append(('features_and_vo',))
        def publish_metric(self, *args): calls.append(('metric_map',))

    ns = dict(previous=SimpleNamespace(WaveSemanticStereo=Parent))
    exec(compile(ast.Module(body=[definition], type_ignores=[]), 'wave_semantic.py', 'exec'), ns)
    node = object.__new__(ns['MeasuredStereo'])
    node.stored_map_navigation = False
    node.enhanced_lock = threading.Lock()
    node.enhanced_ready = object()
    node.get_logger = lambda: SimpleNamespace(info=lambda _: None)
    node.publish_metric(None, None, None, False)
    node.handover(SimpleNamespace(data=True))
    for i in range(3):
        node.receive(i)
        node.process()
        node.publish_metric(None, None, None, False)
    assert calls.count(('metric_map',)) == 1
    assert calls.count(('features_and_vo',)) == 3
    assert ('stereo', 2) in calls and node.stored_map_navigation


def test_recorded_gate_epoch_preserves_progress_and_forward_command():
    from drive_node import FreeDrive
    from stsmc import SuperTwisting
    run = ROOT/'validation/0/waves_50_f2m_5000_map15m_goal7m_semantic_geometry_40N_stsmc_20261210_150356_605'
    if not run.exists():
        pytest.skip('Recorded gate-transition evidence not installed')
    plan = pose = geometry = None
    for line in (run/'events.jsonl').open():
        event = json.loads(line)
        if event['kind'] == 'complete_docking_route_locked':
            plan = np.array(event['path']); geometry = event['geometry']
        if event['kind'] == 'gate_crossed':
            pose = event['pose']; break
    node = SimpleNamespace(plan=plan, index=1363,
        pose=dict(xy=pose['position'][:2], yaw=pose['yaw']),
        intent=dict(sequence=1, goal_epoch=3), reference_epoch=3, callback_max_s={})
    FreeDrive.receive(node, SimpleNamespace(data=json.dumps(dict(
        sequence=2, goal_epoch=4, path=plan.tolist()))))
    assert node.index == 1363
    cfg = json.loads((run/'docking.json').read_text())['wave_control']['free_motion']
    control = SuperTwisting(json.loads((HERE/'stsmc.json').read_text()))
    desired, index, audit = control.reference(plan, [*node.pose['xy'], node.pose['yaw']],
        node.index, .1, cfg, geometry, 0.)
    assert index >= 1363 and desired[0] > 0
    assert audit['path_target_map'][0] > node.pose['xy'][0]
