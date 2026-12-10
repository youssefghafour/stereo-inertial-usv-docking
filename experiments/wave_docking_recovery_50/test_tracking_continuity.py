"""Offline real-method tests: no ROS node, simulator, or actuator publication."""
import io
import json
import math
from pathlib import Path
import sys
from types import SimpleNamespace

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'tools'))
from nav_msgs.msg import Odometry
from geometry_msgs.msg import TransformStamped
from rtabmap_msgs.msg import OdomInfo
from tf2_ros import TransformException
from vessel_slam_localisation import Localisation
from drive_node import FreeDrive
from free_motion import AzimuthDrive
from drift_recovery import DriftCompensator


def odometry(t, x):
    msg = Odometry()
    msg.header.frame_id = 'odom'
    msg.header.stamp.sec = t
    msg.child_frame_id = 'selene/base_link'
    msg.pose.pose.orientation.w = 1.
    msg.pose.pose.position.x = x
    msg.twist.twist.linear.x = .3
    return msg


def test_missing_graph_tf_propagates_new_ekf_pose_and_applies_recovered_correction():
    node = object.__new__(Localisation)
    node.continue_with_last_map_correction = True
    node.last_stamp = -1
    node.last_transform = None
    node.correction_held = False
    sent, logs = [], []
    node.publisher = SimpleNamespace(publish=sent.append)
    node.get_logger = lambda: SimpleNamespace(info=logs.append)
    transform = TransformStamped()
    transform.header.frame_id, transform.child_frame_id = 'map', 'odom'
    transform.transform.rotation.w = 1.
    transform.transform.translation.x = 10.
    available = False

    def lookup(*args):
        if not available:
            raise TransformException('No new graph TF during visual loss')
        return transform

    node.buffer = SimpleNamespace(lookup_transform=lookup)
    node.pending = odometry(1, 0.)
    node.publish()
    assert not sent  # No invented initial map transform.
    available = True
    node.publish()
    available = False
    for t in (2, 3, 4):
        node.pending = odometry(t, (t-1)*.3)
        node.publish()
        assert sent[-1].header.stamp.sec == t
        assert sent[-1].pose.pose.position.x == pytest.approx(10+(t-1)*.3)
        assert sent[-1].twist == node.pending.twist
    assert node.correction_held
    node.publish()
    node.pending = odometry(2, 99.)
    node.publish()
    assert len(sent) == 4  # Duplicate/old estimates cannot replace current pose.
    available = True
    transform.transform.translation.x = 10.2
    node.pending = odometry(5, 1.2)
    node.publish()
    assert sent[-1].pose.pose.position.x == pytest.approx(11.4)
    assert not node.correction_held and len(logs) == 2
    available = False
    node.continue_with_last_map_correction = False
    node.pending = odometry(6, 1.5)
    node.publish()
    assert len(sent) == 5  # Default profile still waits for timestamped TF.


def fake_drive():
    node = object.__new__(FreeDrive)
    node.cfg = json.loads((ROOT / 'config/docking_profile.json').read_text())
    node.motion_cfg = node.cfg['wave_control']['free_motion']
    node.drive = AzimuthDrive(ROOT / 'data/vehicle_assets/drones/selene.scn', {})
    node.drift = DriftCompensator(node.motion_cfg['drift'])
    node.plan = np.array([[0., 0., 0.], [5., 0., 0.]])
    node.reference = node.plan.copy()
    node.reference_epoch = 1
    node.intent = dict(mode='path', sequence=1, speed=.3, path_generation=1,
                       goal_epoch=1, phase='PRE_DOCK_ALIGNMENT')
    node.index = 0
    node.last_ros = node.last_publish = node.vo_stamp = node.vo_lost = None
    node.callback_max_s = {}
    node.last_log_s = node.last_telemetry_s = 0.
    node.halted = False
    node.rate = node.heading = 0.
    node.yaw = math.pi/2
    node.angles = ((-node.drive.mount) % (2*math.pi)).tolist()
    node.commanded_angles = node.angles.copy()
    node.pose_covariance_diagonal = [0.] * 6
    node.log = io.StringIO()
    node.telemetry = SimpleNamespace(publish=lambda _: None)
    node.publish = lambda _: None
    return node


def test_distance_dependent_vo_pause_resumes_and_never_rearms_inside_quay():
    node = fake_drive()
    node.cfg.update(pause_for_vo_loss_before_entry=True, stored_map_entry_distance_m=2.)
    node.intent['quay_entrance'] = dict(entrance_centre=[5., 0.], inward_centreline=[1., 0.])
    route = node.plan.copy()
    # Tracking, loss, recovery outside 2 m; then loss inside, then outward drift.
    for t, x, lost, pause in [(100, 1., False, False), (101, 1.1, True, True),
                              (102, 1.1, False, False), (103, 3.1, True, False),
                              (104, 2.5, True, False)]:
        node.get_clock = lambda: SimpleNamespace(now=lambda: SimpleNamespace(nanoseconds=t*10**9))
        node.imu_stamp = float(t)
        node.pose = dict(stamp=float(t), xy=[x, 0.], yaw=0., velocity=[0., 0.])
        node.vo_lost = lost
        node.tick()
        row = json.loads(node.log.getvalue().splitlines()[-1])
        assert row['tracking']['visual_tracking_pause'] == pause
        assert row['neutral'] == pause
        if pause:
            assert row['pwm'] == [1500.]*4
        else:
            assert any(abs(p-1500.) > 1 for p in row['pwm'])
        np.testing.assert_array_equal(node.plan, route)


def test_vo_loss_changes_neither_requested_speed_nor_path_or_motor_command():
    continuous, dropout = fake_drive(), fake_drive()
    original = dropout.plan.copy()
    for t, lost in [(100, False), (101, True), (102, True), (103, False)]:
        for node in (continuous, dropout):
            node.get_clock = lambda: SimpleNamespace(now=lambda: SimpleNamespace(nanoseconds=t*10**9))
            node.imu_stamp = float(t)
            node.pose = dict(stamp=float(t), xy=[(t-100)*.2, 0.], yaw=0., velocity=[.2, 0.])
            info = OdomInfo()
            info.header.stamp.sec = t
            info.lost = lost if node is dropout else False
            node.vo_status(info)
            node.tick()
        a, b = [json.loads(n.log.getvalue().splitlines()[-1]) for n in (continuous, dropout)]
        assert not b['neutral'] and b['vo_lost'] == lost
        assert b['requested_velocity'] == a['requested_velocity']
        assert b['requested_velocity'][0] == pytest.approx(.3)
        np.testing.assert_allclose(a['pwm'], b['pwm'])
        assert any(abs(p-1500.) > 1 for p in b['pwm'])
        assert all(1100 <= p <= 1900 for p in b['pwm'])
        np.testing.assert_array_equal(dropout.plan, original)
    stale = OdomInfo()
    stale.header.stamp.sec = 102
    stale.lost = True
    dropout.vo_status(stale)
    assert not dropout.vo_lost
