"""Portable preparation checks; never starts a ROS node or simulator."""
import json
import pytest
import slam_matrix as matrix


@pytest.mark.parametrize('waves,size,cap', [(50,2000,15.), (75,2000,15.), (75,5000,40.)])
def test_profile_preserves_estimation_and_sets_continuity_and_predictive_control(tmp_path, waves, size, cap):
    out = tmp_path/'prepared'
    matrix.prepare(out, waves, size, cap)
    cfg = json.loads((out/'docking.json').read_text())
    motion = cfg['wave_control']['free_motion']
    assert cfg['gps_trigger_distance_m'] == 15.
    assert cfg['goal_selection_distance_m'] == 7.
    assert cfg['gps_end_at_selection_distance'] and cfg['single_docking_route']
    assert cfg['continue_with_last_map_correction']
    assert motion['allocation_mode'] == 'fixed_diagonal'
    assert motion['predictive_tracking'] == matrix.PREDICTIVE_DEFAULTS
    assert motion['near_quay_speed_mps'] == .25
    assert motion['final_stop_distance_m'] == .5 and motion['final_stop_speed_mps'] == .25
    for overrides in (cfg['motion_overrides'],cfg['wave_control']['motion_overrides']):
        assert overrides['maximum_force_per_thruster_n'] == cap
        assert overrides['gps_maximum_force_per_thruster_n'] == cap
    assert (out/'fusion.yaml').read_bytes() == (matrix.ROOT/'config/fusion_profile.yaml').read_bytes()
    expected = matrix.yaml.safe_load((matrix.ROOT/'config/slam_profile.yaml').read_text())
    expected['/selene/slam/stereo_odometry']['ros__parameters']['OdomF2M/MaxSize'] = str(size)
    assert matrix.yaml.safe_load((out/'slam.yaml').read_text()) == expected
    assert json.loads((out/'runtime.json').read_text())['ocean_state'] == waves/50.
    with pytest.raises(FileExistsError):
        matrix.prepare(out,waves,size,cap)


def test_launch_wires_opt_in_continuity_without_changing_default():
    launch = (matrix.ROOT/'launch/vessel_stereo_inertial_slam.launch.py').read_text()
    runner = (matrix.HERE/'run_wave_docking.py').read_text()
    assert "DeclareLaunchArgument('continue_with_last_map_correction', default_value='false')" in launch
    assert "get('continue_with_last_map_correction')" in launch
    assert 'continue_with_last_map_correction:=' in runner
    assert 'localisation_script:={ROOT}/tools/vessel_slam_localisation.py' in runner
