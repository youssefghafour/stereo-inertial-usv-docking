import sys
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'tools'))
from vessel_wave_pose import capture_pose, height_audit


def sample(t, xyz, angles):
    return dict(stamp_s=t, position=xyz, quaternion=Rotation.from_euler('xyz', angles).as_quat().tolist(),
                yaw=angles[2], speed_mps=.1, forward_speed_mps=.1)


def test_unbracketed_future_startup_pose_is_not_used():
    p, audit = capture_pose([sample(1.06, [0, 0, 0], [0, 0, 0])], 1., .1)
    assert p is None and audit['reason']=='capture_pose_not_bracketed'


def test_capture_heave_pitch_and_roll_interpolate_without_mutation():
    h = [sample(1., [0, 0, -.1], [0, 0, 0]), sample(1.08, [.08, 0, .1], [.04, .06, .02])]
    original = repr(h)
    p, a = capture_pose(h, 1.04, .1)
    np.testing.assert_allclose(p['position'], [.04, 0, 0], atol=1e-12)
    expected = Rotation.from_rotvec(Rotation.from_euler('xyz', [.04, .06, .02]).as_rotvec()/2)
    np.testing.assert_allclose(Rotation.from_quat(p['quaternion']).as_matrix(), expected.as_matrix(), atol=1e-12)
    assert p['stamp_s']==1.04 and a['reason']=='accepted' and repr(h)==original


def test_no_interpolation_across_missing_pose_interval():
    p, a = capture_pose([sample(1., [0, 0, 0], [0, 0, 0]), sample(1.3, [0, 0, 0], [0, 0, 0])], 1.15, .1)
    assert p is None and a['reason']=='capture_pose_bracket_too_wide'


def test_exact_sample_is_preserved_and_duplicate_history_is_rejected():
    p = sample(1., [1, 2, 3], [.1, .2, .3])
    q, a = capture_pose([p], 1., .1)
    np.testing.assert_allclose(q['position'], p['position'])
    assert a['bracket_gap_s']==0
    assert capture_pose([p, p], 1., .1)[0] is None


def test_map_height_counts_include_heave_and_pitch_not_boat_z():
    d = np.full((3, 3), 10.)
    k = np.array([[100., 0, 1.], [0, 100., 1.], [0, 0, 1.]])
    cfg = dict(minimum_height_m=.3, maximum_height_m=1.8)
    p = sample(1., [0, 0, .2], [0, -.08, 0])
    a = height_audit(d, k, [.596, .06, .23], p, np.ones_like(d, bool), cfg)
    assert a['inside_height_band']==9 and a['height_band_m']==[.3, 1.8]
    assert a['height_reference']=='map_z'
