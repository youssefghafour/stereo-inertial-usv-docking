"""Focused temporal state and unchanged stereo-worker contract checks."""
import json
import os
from pathlib import Path
import sys

import cv2
import numpy as np
import pytest

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(ROOT/'tools'))
from mobile_water import CameraHistory, MobileWater


def configuration():
    cfg = json.loads((ROOT/'config/semantic_profile.json').read_text())
    cache=Path(os.environ.get('USV_MODEL_CACHE',str(Path.home()/'.cache/usv-docking')))
    cfg['mobile_wasrt']['source_directory']=str(cache/'WaSR-T')
    cfg['mobile_wasrt']['checkpoint']=str(cache/'wasrt_mobile_mastr1325.pth')
    return cfg


class DummyModel:
    def __init__(self):
        self.resets = 0

    def clear_state(self):
        self.resets += 1


def test_source_history_expiry_and_clock_reset():
    state = CameraHistory(DummyModel(), 1.8)
    state.stamps.extend([1_000_000_000, 1_100_000_000])
    assert state.prepare(2_800_000_000) is None
    assert state.prepare(2_800_000_001) == 'expired_context'
    assert not state.stamps
    state.stamps.append(3_000_000_000)
    assert state.prepare(1_000_000_000) == 'source_clock_reset'
    assert state.model.resets == 2


@pytest.mark.parametrize('stamp', [None, 0, -1, 1.5, float('nan')])
def test_invalid_source_cannot_advance_history(stamp):
    state = CameraHistory(DummyModel(), 1.8)
    with pytest.raises(ValueError):
        state.prepare(stamp)


def test_duplicate_exposure_is_not_another_observation():
    state = CameraHistory(DummyModel(), 1.8)
    state.stamps.append(1)
    with pytest.raises(ValueError, match='Duplicate'):
        state.prepare(1)
    assert list(state.stamps) == [1]


def test_weight_identity_is_checked(tmp_path):
    cfg = configuration()
    weight = tmp_path/'wrong.pth'
    weight.write_bytes(b'wrong checkpoint')
    cfg['mobile_wasrt']['checkpoint'] = str(weight)
    with pytest.raises(ValueError, match='differs'):
        MobileWater(cfg)


def test_actual_models_have_independent_histories_and_warmup_is_discarded():
    cfg=configuration()
    if not Path(cfg['mobile_wasrt']['checkpoint']).is_file():pytest.skip('Download Mobile WaSR-T with setup_dependencies.sh')
    model = MobileWater(cfg)
    image = cv2.imread(str(ROOT/'fixtures/left.png'))
    left, la = model.predict(image, 'left', 1_000_000_000)
    # Interleaving another camera must not affect its first-frame result.
    model.predict(np.zeros_like(image), 'left', 1_100_000_000)
    right, ra = model.predict(image, 'right', 1_000_000_000)
    np.testing.assert_allclose(left, right, atol=1e-6)
    assert la['history_source_stamps_ns'] == ra['history_source_stamps_ns'] == []
    assert left.shape == (3, *image.shape[:2]) and np.isfinite(left).all()
    np.testing.assert_allclose(left.sum(0), 1, atol=2e-6)
    model.predict(np.zeros_like(image), 'left', None)
    assert not model.streams['left'].stamps
    after, audit = model.predict(image, 'left', 2_000_000_000)
    np.testing.assert_allclose(left, after, atol=1e-6)
    assert audit['history_source_stamps_ns'] == []
    assert list(model.streams['right'].stamps) == [1_000_000_000]


def test_wave_runner_routes_both_launch_modes_to_new_entrypoint(tmp_path):
    from run_wave_docking import prepare, warm_semantic_command
    out = tmp_path/'new_run'
    prepare(out)
    semantic = json.loads((out/'semantic.json').read_text())
    assert semantic['mobile_wasrt']['checkpoint_sha256'] == configuration()['mobile_wasrt']['checkpoint_sha256']
    baseline=json.loads((ROOT/'config/semantic_profile.json').read_text())
    for field in ('stereo_width','minimum_depth_m','maximum_depth_m','maximum_source_age_s'):
        assert semantic[field] == baseline[field],field
    entrypoint=ROOT/'experiments/wave_docking_recovery_50/wave_semantic.py'
    assert warm_semantic_command(out)[1] == str(entrypoint)
    source=entrypoint.with_name('run_wave_docking.py').read_text()
    assert "f'semantic_script:={HERE}/wave_semantic.py'" in source


def test_existing_depth_fusion_does_not_promote_water_to_free_or_obstacle():
    from vessel_semantic_depth import fuse_depth
    measured = np.array([[2., 4.], [np.nan, 5.]], np.float32)
    inferred = np.ones_like(measured)*3
    obstacle = np.array([[False, True], [True, False]])
    depth, provenance = fuse_depth(measured, inferred, obstacle)
    assert np.isnan(depth[~obstacle]).all()
    assert (provenance[~obstacle] == 0).all()
    assert depth[0, 1] == 4 and depth[1, 0] == 3
