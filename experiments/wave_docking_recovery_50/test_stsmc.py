"""Focused offline checks; no simulator or ROS nodes are started."""
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from free_motion import AzimuthDrive
from stsmc import SuperTwisting, planar_rotation

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
MODEL = ROOT / 'data/vehicle_assets/drones/selene.scn'


def controller():
    return SuperTwisting(json.loads((HERE / 'stsmc.json').read_text()))


def allocator():
    drive = AzimuthDrive(MODEL, {})
    drive.fixed_azimuth_active = True
    return drive


def motion():
    return dict(maximum_sway_speed_mps=.1, maximum_reverse_speed_mps=.1,
                maximum_yaw_rate_rad_s=.15)


@pytest.mark.parametrize('axis', [0, 1, 2])
@pytest.mark.parametrize('sign', [-1., 1.])
def test_super_twisting_opposes_error_with_actual_motor_allocation(axis, sign):
    control, drive = controller(), allocator()
    measured = np.zeros(3)
    measured[axis] = sign*.08
    pwm, _, audit = control.step(drive, np.zeros(3), measured, 0.,
        drive.diagonal_angles, 1., 40., np.zeros(3))
    assert audit['delivered_wrench'][axis]*sign < 0
    assert max(abs(f) for f in audit['forces']) <= 40.
    assert np.isfinite(pwm).all() and all(1100 <= p <= 1900 for p in pwm)


def test_final_mode_latches_reduces_speed_and_increases_lambda_without_route_changes():
    control, drive = controller(), allocator()
    path = np.array([[0., 0., 0.], [10., 0., 0.]])
    original = path.copy()
    entrance = dict(entrance_centre=[8., 0.], inward_centreline=[1., 0.])
    for i in range(31):
        pose = [3.9 if i == 0 else 4.1, .02, .01]
        desired, _, audit = control.reference(path, pose, 0, .3, motion(), entrance, i*.025)
        control.step(drive, desired, np.zeros(3), pose[2], drive.diagonal_angles,
                     i*.025, 40., np.zeros(3))
        if i == 0:
            assert not audit['final_docking_mode'] and audit['forward_speed_limit_mps'] == .3
    assert audit['final_docking_mode'] and audit['final_mode_blend'] == 1.
    assert audit['forward_speed_limit_mps'] == pytest.approx(.1)
    np.testing.assert_allclose(audit['lambda_per_s'], control.cfg['lambda_final_per_s'])
    assert desired[1] < 0 and desired[2] < 0
    assert abs(desired[0]) <= .1 and abs(desired[1]) <= .1
    _, _, outward = control.reference(path, [3., 0., 0.], 0, .3, motion(), entrance, 1.)
    assert outward['final_docking_mode']
    np.testing.assert_array_equal(path, original)


def test_force_memory_is_frame_consistent_and_duplicate_time_does_not_integrate():
    control, drive = controller(), allocator()
    control.z[:] = [2., 3., 1.]
    yaw = np.pi/2
    for t in (1., 1.):
        _, _, audit = control.step(drive, np.zeros(3), np.zeros(3), yaw,
                                  drive.diagonal_angles, t, 40., np.zeros(3))
        np.testing.assert_allclose(audit['requested_wrench'], planar_rotation(yaw).T@[2., 3., 1.])
        np.testing.assert_array_equal(control.z, [2., 3., 1.])
    control.step(drive, np.zeros(3), np.zeros(3), yaw, drive.diagonal_angles, .5, 40., np.zeros(3))
    np.testing.assert_array_equal(control.z, np.zeros(3))


def test_saturation_does_not_wind_up_and_small_sign_crossing_is_continuous():
    control, drive = controller(), allocator()
    for t in (0., .05, .1):
        _, _, audit = control.step(drive, [100., 100., 100.], np.zeros(3), 0.,
                                  drive.diagonal_angles, t, 1., np.zeros(3))
        assert max(abs(f) for f in audit['forces']) <= 1.
    np.testing.assert_array_equal(control.z, np.zeros(3))
    requests = []
    for sign in (-1, 1):
        control.reset()
        _, _, audit = control.step(drive, np.zeros(3), [sign*1e-9, 0., 0.], 0.,
                                  drive.diagonal_angles, 0., 40., np.zeros(3))
        requests.append(audit['requested_wrench'][0])
    assert abs(requests[1]-requests[0]) < 1e-6
    with pytest.raises(ValueError):
        control.step(drive, [np.nan, 0., 0.], np.zeros(3), 0., drive.diagonal_angles, 1., 40., np.zeros(3))


def test_simple_disturbed_planar_plant_reduces_lateral_error():
    # Sanity check only: ideal pose, nominal mass and linear drag, NOT Stonefish waves.
    control, drive = controller(), allocator()
    path = np.array([[0., 0., 0.], [50., 0., 0.]])
    entrance = dict(entrance_centre=[1., 0.], inward_centreline=[1., 0.])
    pose, velocity = np.array([0., .15, 0.]), np.zeros(3)
    for i in range(750):
        desired, _, _ = control.reference(path, pose, 0, .3, motion(), entrance, i*.02)
        _, _, audit = control.step(drive, desired, velocity, 0., drive.diagonal_angles,
                                  i*.02, 40., np.zeros(3))
        velocity[:2] += .02*(np.array(audit['delivered_wrench'][:2]) +
                             [0., 3.+np.sin(i*.01)]-10.*velocity[:2])/65.7
        pose[:2] += .02*velocity[:2]
    assert abs(pose[1]) < .075  # No centimetre-accuracy claim from this toy plant.


def test_real_drive_tick_uses_stsmc_during_vo_loss_and_neutral_resets_memory():
    from test_tracking_continuity import fake_drive
    node = fake_drive()
    node.stsmc = controller()
    node.cfg['motion_overrides'] = {'maximum_force_per_thruster_n': 40.}
    node.motion_cfg['allocation_mode'] = 'fixed_diagonal'
    node.angles = node.drive.diagonal_angles.tolist()
    node.intent['quay_entrance'] = dict(entrance_centre=[2., 0.], inward_centreline=[1., 0.])
    node.pose = dict(stamp=1., xy=[.2, .05], yaw=.02, velocity=[0., 0.])
    node.imu_stamp = 1.
    node.vo_lost = True
    node.get_clock = lambda: SimpleNamespace(now=lambda: SimpleNamespace(nanoseconds=10**9))
    node.tick()
    row = json.loads(node.log.getvalue().splitlines()[-1])
    assert row['controller'] == 'regularized_stsmc' and not row['neutral']
    assert row['tracking']['final_docking_mode'] and row['vo_lost']
    assert row['delivered_wrench'][1] < 0 and any(p != 1500 for p in row['pwm'])
    node.stsmc.z[:] = 1.
    node.intent['mode'] = 'neutral'
    node.get_clock = lambda: SimpleNamespace(now=lambda: SimpleNamespace(nanoseconds=2*10**9))
    node.tick()
    row = json.loads(node.log.getvalue().splitlines()[-1])
    assert row['pwm'] == [1500.]*4
    np.testing.assert_array_equal(node.stsmc.z, np.zeros(3))


def test_opt_in_preparation_preserves_slam_and_motor_settings(tmp_path, monkeypatch):
    import slam_matrix as matrix
    out = tmp_path/'stsmc'
    matrix.prepare(out, 50, 5000, 40., 5., 4., controller='stsmc')
    cfg = json.loads((out / 'docking.json').read_text())
    assert cfg['wave_control']['free_motion']['tracking_controller'] == 'stsmc'
    assert cfg['wave_control']['free_motion']['stsmc']['final_distance_m'] == 4.
    assert cfg['wave_control']['free_motion']['drift']['maximum_correction_force_n'] == 5.
    assert cfg['motion_overrides']['maximum_force_per_thruster_n'] == 40.
    assert cfg['stored_map_entry_distance_m'] == 2.
    assert cfg['stored_map_entry_reference'] == 'entrance_plane'
    assert cfg['pause_for_vo_loss_before_entry']
    runtime = json.loads((out/'runtime.json').read_text())
    assert runtime['mean_water_level_rise_m'] == .05
    assert cfg['gps_trigger_distance_m'] == 15. and cfg['goal_selection_distance_m'] == 7.
    assert (out/'fusion.yaml').read_bytes() == (matrix.ROOT/'config/fusion_profile.yaml').read_bytes()
    slam = matrix.yaml.safe_load((out/'slam.yaml').read_text())
    assert slam['/selene/slam/stereo_odometry']['ros__parameters']['OdomF2M/MaxSize'] == '5000'


def test_semantic_handover_measures_goal_distance_not_entrance_or_wall():
    import importlib.util
    spec = importlib.util.spec_from_file_location('handover_distance_coordinator', HERE/'wave_docking.py')
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    distance = module.stored_map_entry_distance
    geometry = dict(entrance_centre=[8., 0.], inward_centreline=[1., 0.],
                    internal_dock_pose=[10., 0., 0.])
    pose = dict(position=[8.1, 0., .7])
    assert distance(pose, geometry, 'internal_dock_pose') == pytest.approx(1.9)
    assert distance(pose, geometry, 'entrance_plane') == pytest.approx(-.1)
    pose['position'] = [9.75, 0., .7]
    assert distance(pose, geometry, 'internal_dock_pose') <= .30
    pose['position'] = [10., .4, .7]
    assert distance(pose, geometry, 'internal_dock_pose') > .30  # Lateral error still counts.


def test_rotated_berth_uses_direct_sway_without_changing_heading_or_surge():
    control, drive = controller(), allocator()
    yaw = np.pi/2
    path = np.array([[0., 0., yaw], [0., 10., yaw]])
    entrance = dict(entrance_centre=[0., 8.], inward_centreline=[0., 1.])
    assert not control.active_for([0., 3.9, yaw], entrance)
    assert control.active_for([0., 4.1, yaw], entrance)
    centered, _, _ = control.reference(path, [0., 5., yaw], 0, .1, motion(), entrance, 1.)
    offset, _, audit = control.reference(path, [-.5, 5., yaw], 0, .1, motion(), entrance, 1.)
    assert offset[0] == pytest.approx(centered[0])
    assert offset[1] == pytest.approx(-.1)  # Direct starboard correction for a port error.
    assert offset[2] == pytest.approx(0., abs=1e-12)
    _, _, force = control.step(drive, offset, [0., 0., 0.], yaw,
                               drive.diagonal_angles, 1., 40., np.zeros(3))
    assert force['requested_wrench_berth'][1] < 0
    assert force['requested_wrench_berth'][2] == pytest.approx(0., abs=1e-12)
    assert audit['locked_heading_rad'] == pytest.approx(yaw)
    changed = dict(entrance, inward_centreline=[1., 0.])
    control.active_for([0., 5., yaw], changed)
    assert control.locked_heading == pytest.approx(yaw)


def test_actual_drive_uses_legacy_outside_zone_then_three_axis_stsmc_inside():
    from test_tracking_continuity import fake_drive
    node = fake_drive()
    node.stsmc = controller()
    node.intent['quay_entrance'] = dict(entrance_centre=[5., 0.], inward_centreline=[1., 0.])
    for t, x, expected in [(1, .5, False), (2, 1.1, True), (3, .5, True)]:
        node.get_clock = lambda: SimpleNamespace(now=lambda: SimpleNamespace(nanoseconds=t*10**9))
        node.imu_stamp = float(t)
        node.pose = dict(stamp=float(t), xy=[x, .05], yaw=0., velocity=[.02, 0.])
        node.tick()
        row = json.loads(node.log.getvalue().splitlines()[-1])
        assert (row.get('controller') == 'regularized_stsmc') == expected
        if expected:
            assert row['stsmc_axes'] == 'locked_berth_X_Y_yaw'
