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
