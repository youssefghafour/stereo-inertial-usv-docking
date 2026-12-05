"""Evaluator-only checks; no estimator or controller input is changed."""
import sys
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation as R

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'tools'))
from evaluate_vessel_vo_geometry import covered, relative_error, sample, stats


def test_signed_axis_statistics_do_not_cancel_errors():
    result = stats([-0.1, 0.1])
    assert result['mean'] == 0
    assert np.isclose(result['rmse'], 0.1)
    assert np.isclose(result['p95'], 0.1)


def test_relative_motion_ignores_constant_global_alignment():
    a = R.from_euler('xyz', [0.2, -0.1, 1.2])
    p0, p1 = np.array([1., 2., 3.]), np.array([1.1, 2.02, 3.03])
    q0, q1 = R.identity(), R.from_euler('xyz', [0.01, 0.02, 0.03])
    offset = np.array([10., -4., 2.])
    error, angle = relative_error(p0, q0, p1, q1,
                                 a.apply(p0) + offset, a * q0,
                                 a.apply(p1) + offset, a * q1)
    np.testing.assert_allclose(error, 0, atol=1e-14)
    assert angle < 1e-12


def test_relative_error_preserves_body_axes_under_yaw():
    q = R.from_euler('z', 90, degrees=True)
    delta = q.apply([0.1, 0.02, 0.03])
    error, angle = relative_error(np.zeros(3), q, delta, q,
                                 np.zeros(3), q, np.zeros(3), q)
    np.testing.assert_allclose(error, [0.1, 0.02, 0.03], atol=1e-14)
    assert angle == 0


def test_large_tracking_gap_and_extrapolation_are_excluded():
    poses = np.array([[0.], [0.1], [2.], [2.1]])
    np.testing.assert_array_equal(covered(poses, np.array([-0.1, 0.05, 1., 2.05, 3.])),
                                  [False, True, False, True, False])


def test_pose_interpolation_uses_source_timestamp():
    poses = np.column_stack(([1., 1.1], [[0., 0., 0.], [0.2, 0., 0.]],
                             R.from_euler('z', [0., 20.], degrees=True).as_quat()))
    xyz, attitude = sample(poses, np.array([1.05]))
    np.testing.assert_allclose(xyz, [[0.1, 0., 0.]], atol=1e-14)
    np.testing.assert_allclose(attitude.as_euler('xyz', degrees=True)[0], [0, 0, 10], atol=1e-12)
