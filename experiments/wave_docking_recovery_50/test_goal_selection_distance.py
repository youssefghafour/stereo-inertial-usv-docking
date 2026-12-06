import importlib.util
from pathlib import Path
import threading
from types import SimpleNamespace

import pytest

HERE = Path(__file__).resolve().parent


@pytest.fixture
def selection(monkeypatch):
    spec = importlib.util.spec_from_file_location('selection7_coordinator', HERE / 'wave_docking.py')
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    node = object.__new__(module.FreeDocking)
    node.cfg = dict(goal_selection_distance_m=7., coarse_region_site_xy=[8., 2.5],
                    wave_control=dict(free_motion=dict(locked_detection_period_s=3.)))
    node.lock = threading.RLock()
    node.landmarks = SimpleNamespace(locked_id=None)
    node.position = [8., 12.5]
    node.clock = 100.
    node.now = lambda: node.clock
    events, submissions = [], []
    node.evidence = SimpleNamespace(write=lambda kind, **fields: events.append(dict(kind=kind, **fields)))
    monkeypatch.setattr(module.previous.WaveDocking, 'schedule_association',
                        lambda self, data: submissions.append(data['source']))
    return node, events, submissions


def test_initial_selection_waits_at_10m_then_uses_only_post_7m_images(selection):
    node, events, submitted = selection
    node.schedule_association({'source': 100.})
    node.position = [8., 9.51]  # 7.01 m to the same coarse GPS reference.
    node.clock = 101.
    node.schedule_association({'source': 101.})
    assert submitted == []
    node.position = [8., 9.5]
    node.clock = 102.
    node.schedule_association({'source': 101.9})  # Queued image from before crossing.
    assert submitted == []
    node.schedule_association({'source': 102.})
    assert submitted == [102.]
    enabled = [e for e in events if e['kind'] == 'goal_selection_enabled']
    assert len(enabled) == 1 and enabled[0]['gps_distance_m'] == 7.
    assert enabled[0]['not_before_image_source_s'] == 102.


def test_selection_gate_latches_and_locked_target_does_not_depend_on_GPS(selection):
    node, events, submitted = selection
    node.position = [8., 9.4]
    node.schedule_association({'source': 100.})
    node.position = [8., 12.5]  # Do not undo selection if waves move back out.
    node.clock = 101.
    node.schedule_association({'source': 101.})
    node.landmarks.locked_id = 'post_pair_001'
    node.position = None
    node.clock = 105.
    node.schedule_association({'source': 105.})
    assert submitted == [100., 101., 105.]
    assert len([e for e in events if e['kind'] == 'goal_selection_enabled']) == 1


def test_profile_without_distance_gate_preserves_existing_behaviour(selection):
    node, events, submitted = selection
    node.cfg.pop('goal_selection_distance_m')
    node.position = None
    node.schedule_association({'source': 100.})
    assert submitted == [100.] and events == []


def test_missing_GPS_cannot_select_a_new_goal(selection):
    node, events, submitted = selection
    node.position = None
    node.schedule_association({'source': 100.})
    assert submitted == []
    assert events[0]['kind'] == 'goal_selection_wait'


def test_gps_ends_at_7m_even_while_selection_or_planning_is_pending(selection):
    node, events, _ = selection
    node.cfg['gps_end_at_selection_distance'] = True
    node.halted = node.done = False
    node.start_stamp = 1.
    node.goal = [8., 2.5]
    node.ac = {'gps_cruise_speed_mps': .35}
    commands = []
    node.intent = lambda mode, **kw: commands.append(mode)
    node.publish = lambda pwm: commands.append(list(pwm))
    node.position = [8., 17.5]  # Mapping starts here; GPS still drives.
    node.gps_car_like()
    assert commands[-1] == 'gps'
    node.position = [8., 9.51]
    node.gps_car_like()
    assert commands[-1] == 'gps'
    node.position = [8., 9.5]
    node.gps_car_like()
    assert commands[-1] == [1500.] * 4
    node.position = [8., 10.5]  # Waves cannot switch guidance back to GPS.
    node.clock = 101.
    node.gps_car_like()
    assert commands[-1] == [1500.] * 4
    assert sum(e['kind'] == 'gps_control_ended' for e in events) == 1
    node.schedule_association({'source': 99.9})
    assert not node.goal_selection_ready({'source': 99.9})
    assert node.goal_selection_ready({'source': 101.})
