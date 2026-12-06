"""Focused offline control tests: no Stonefish, camera model or truth input."""
import json
import math
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from drift_recovery import DriftCompensator
from predictive_tracking import DEFAULTS, PredictiveDrift, make_drift
from free_motion import AzimuthDrive
from qualify_predictive_tracking import synthetic, synthetic_config, ROOT


def config():
    return synthetic_config()


def test_archived_run_fixtures_are_complete_and_unchanged():
    import hashlib
    fixtures = Path(__file__).resolve().parent/'fixtures'
    manifest = json.loads((fixtures/'manifest.json').read_text())
    for name, entry in manifest['files'].items():
        assert hashlib.sha256((fixtures/name).read_bytes()).hexdigest() == entry['sha256']


def test_synthetic_configuration_does_not_read_validation_folders(monkeypatch):
    read_text = Path.read_text

    def guarded_read(path, *args, **kwargs):
        assert 'validation' not in path.parts, 'Portable unit tests must not read archived run folders'
        return read_text(path, *args, **kwargs)

    monkeypatch.setattr(Path, 'read_text', guarded_read)
    cfg = config()
    assert cfg['maximum_sway_speed_mps'] == .1
    metrics, _ = synthetic('predictive', duration=.2)
    assert metrics['maximum_force_n'] <= 15.


@pytest.mark.parametrize('velocity', [-.2, .2])
def test_predictive_countersteer_before_error_grows_without_changing_route(velocity):
    cfg = config(); model = PredictiveDrift(cfg['drift'])
    route = np.array([[0., 0., 0.], [10., 0., 0.]])
    route.setflags(write=False)
    model.velocity_update([.2, velocity], 0., 1., 'slam_map')
    requested, audit = model.correct([.2, 0., .03], [1., 0., 0.], route, route, False, cfg)
    assert requested[1]*velocity < 0  # Act before lateral position error exists.
    assert requested[2] == .03
    assert abs(requested[1]) <= cfg['maximum_sway_speed_mps']
    assert 0 <= requested[0] <= .2
    assert len(audit['predicted_errors_m']) == DEFAULTS['steps']
    assert np.isfinite(audit['predicted_errors_m']).all()
    np.testing.assert_array_equal(route, [[0.,0.,0.],[10.,0.,0.]])


def test_estimate_is_causal_and_duplicate_measurement_does_not_change_it():
    cfg = config(); model = PredictiveDrift(cfg['drift'])
    model.velocity_update([.1, .2], 0., 1., 'slam_map')
    model.previous_request = np.array([.1, 0.])
    model.velocity_update([.1, .22], 0., 1.1, 'slam_map')
    state = np.r_[model.velocity, model.disturbance]
    model.velocity_update([8., 8.], 0., 1.1, 'slam_map')
    np.testing.assert_array_equal(np.r_[model.velocity, model.disturbance], state)
    model.velocity_update([.1, 0.], 0., 5., 'slam_map')
    assert not model.disturbance.any() and model.previous_request is None
    with pytest.raises(ValueError):
        model.velocity_update([np.nan, 0.], 0., 6., 'slam_map')


def test_original_profiles_and_gps_filter_are_unchanged():
    cfg = config(); old = make_drift(cfg)
    assert type(old) is DriftCompensator
    new = make_drift(dict(cfg, predictive_tracking=dict(DEFAULTS)))
    for t in np.arange(0., 3., .1):
        velocity = [.2, .1*math.sin(t)]
        np.testing.assert_allclose(old.velocity_update(velocity,.1,t,'gps_enu'),
                                   new.velocity_update(velocity,.1,t,'gps_enu'))


@pytest.mark.parametrize('wanted', [[20,12,3], [20,-12,-3], [-15,8,2], [0,25,0]])
def test_diagonal_axes_provide_sway_surge_yaw_with_existing_force_and_pwm_limits(wanted):
    drive = AzimuthDrive(ROOT/'data/vehicle_assets/drones/selene.scn', {})
    drive.fixed_azimuth_active = True
    pwm, angles, actual, force = drive.allocate(wanted, drive.diagonal_angles, 15.)
    np.testing.assert_allclose(actual, wanted, atol=.03)
    np.testing.assert_allclose(angles, drive.diagonal_angles)
    assert np.max(abs(force)) <= 15.
    assert all(1100 <= p <= 1900 for p in pwm)
    assert np.linalg.cond(drive.matrix(angles)) < 1.3
    assert drive.step([.3,.1,.1],[0,0,0],angles,1.,15.,neutral=True)[0] == [1500.]*4


def test_fixed_allocation_still_uses_actual_servo_positions_during_transition():
    drive = AzimuthDrive(ROOT/'data/vehicle_assets/drones/selene.scn', {})
    drive.fixed_azimuth_active = True
    forward = (-drive.mount) % (2*np.pi)
    _, desired, actual, _ = drive.allocate([0,20,0],forward,15.)
    assert abs(actual[1]) < 1e-6  # Steering cannot provide instantaneous sway.
    np.testing.assert_allclose(desired, drive.diagonal_angles)


def test_wave_tilt_and_heave_do_not_become_false_planar_velocity():
    from drive_node import FreeDrive
    from nav_msgs.msg import Odometry
    node = object.__new__(FreeDrive)
    node.pose = None;node.callback_max_s = {}
    node.motion_cfg = dict(predictive_tracking=dict(DEFAULTS))
    msg = Odometry();msg.header.stamp.sec = 1
    r = Rotation.from_euler('xyz', [.4,-.3,.6])
    q = msg.pose.pose.orientation
    q.x,q.y,q.z,q.w = r.as_quat()
    v = msg.twist.twist.linear
    v.x,v.y,v.z = r.inv().apply([.2,-.1,.7])
    node.localisation(msg)
    yaw = node.pose['yaw'];c,s = math.cos(yaw),math.sin(yaw)
    np.testing.assert_allclose(np.array([[c,-s],[s,c]]) @ node.pose['velocity'], [.2,-.1],atol=1e-12)
    assert len(node.pose['body_velocity']) == 3


def test_predictive_control_is_unchanged_by_vo_status_and_honours_neutral():
    from test_tracking_continuity import fake_drive
    from rtabmap_msgs.msg import OdomInfo
    nodes = [fake_drive(), fake_drive()]
    for node in nodes:
        node.motion_cfg.update(predictive_tracking=dict(DEFAULTS), allocation_mode='fixed_diagonal')
        node.drift = make_drift(node.motion_cfg)
    for t in (100.,100.1,100.2):
        commands = []
        for i,node in enumerate(nodes):
            node.get_clock = lambda: SimpleNamespace(now=lambda: SimpleNamespace(nanoseconds=round(t*1e9)))
            node.imu_stamp = t
            node.pose = dict(stamp=t,xy=[.2*(t-100),.1],yaw=0.,velocity=[.2,.1])
            info = OdomInfo();info.header.stamp.sec=100;info.header.stamp.nanosec=round((t-100)*1e9)
            info.lost=bool(i);node.vo_status(info);node.tick()
            commands.append(json.loads(node.log.getvalue().splitlines()[-1]))
        np.testing.assert_allclose(commands[0]['pwm'],commands[1]['pwm'])
        assert commands[1]['allocation_mode']=='fixed_diagonal'
        assert not commands[1]['neutral'] and max(abs(np.array(commands[1]['forces']))) <= 15.
    for node in nodes:
        node.intent['mode']='neutral'
        node.get_clock=lambda:SimpleNamespace(now=lambda:SimpleNamespace(nanoseconds=101*10**9))
        node.tick()
        assert json.loads(node.log.getvalue().splitlines()[-1])['pwm']==[1500.]*4


def test_offline_disturbance_response_improves_over_legacy_without_more_force():
    old,_ = synthetic('legacy')
    new,_ = synthetic('predictive')
    assert new['rmse_m'] < .75*old['rmse_m']
    assert new['maximum_m'] < old['maximum_m']
    assert new['maximum_force_n'] <= 15.
