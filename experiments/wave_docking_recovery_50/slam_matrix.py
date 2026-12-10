#!/usr/bin/env python3
"""Prepare isolated GPS-start comparisons using the latest tested speed logic."""
import argparse
from contextlib import redirect_stdout
import hashlib
import io
import json
import math
from pathlib import Path
import subprocess
import sys

import yaml

import run_wave_docking as runner
from predictive_tracking import DEFAULTS as PREDICTIVE_DEFAULTS

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
ALLOWED = {(0, 2000), (25, 2000), (25, 5000), (50, 2000), (50, 5000), (75, 2000), (75, 5000)}


def write_json(path, data):
    path.write_text(json.dumps(data, indent=2) + '\n')


def prepare(out, waves, max_size, force_cap_n=40.0, correction_cap_n=5.0, force_tau_s=4.0,
            controller='legacy'):
    if controller not in ('legacy', 'stsmc'):
        raise ValueError('Controller must be legacy or stsmc')
    if (waves, max_size) not in ALLOWED:
        raise ValueError('Supported comparisons: 0/2000, 25/2000, 25/5000, 50/2000, 50/5000, 75/2000, 75/5000')
    if force_cap_n not in (15.0, 40.0):
        raise ValueError('Supported per-motor force caps: 15 or 40 N')
    if not all(math.isfinite(value) and value > 0 for value in (correction_cap_n, force_tau_s)):
        raise ValueError('Corrective-force cap and filter time constant must be finite and positive')
    # Reserve once. Do not reuse previous evidence, even after failed startup.
    out.mkdir(parents=True, exist_ok=False)
    base_log = io.StringIO()
    with redirect_stdout(base_log):
        gps = runner.prepare(out, post_pair=True, close_range_stereo=True)
    (out / 'base_preparation.log').write_text(base_log.getvalue())
    cfg = json.loads((out / 'docking.json').read_text())
    for key in ('spawn_ned', 'spawn_heading_deg', 'gps_wait_pose_site_xy',
                'gps_trigger_distance_m', 'maximum_runtime_sim_s', 'maximum_runtime_wall_s'):
        cfg[key] = gps[key]
    cfg['no_gps_start'] = False
    cfg['gps_trigger_distance_m'] = 15.0
    cfg['goal_selection_distance_m'] = 7.0
    cfg['gps_end_at_selection_distance'] = True
    cfg['continue_with_last_map_correction'] = True
    cfg['freeze_entry_path_near_quay'] = True
    cfg['single_docking_route'] = True
    cfg['stored_map_entry_distance_m'] = 2.0
    cfg['stored_map_entry_reference'] = 'entrance_plane'
    cfg['pause_for_vo_loss_before_entry'] = True
    cfg['semantic_geometry_without_absolute_height'] = True
    cfg['wave_control']['free_motion'].update(near_quay_speed_mps=.25,
        final_stop_distance_m=.50, final_stop_speed_mps=.25,
        predictive_tracking=dict(PREDICTIVE_DEFAULTS), allocation_mode='fixed_diagonal')
    cfg['wave_control']['free_motion']['drift'].update(
        maximum_correction_force_n=correction_cap_n, force_tau_s=force_tau_s)
    if controller == 'stsmc':
        stsmc = json.loads((HERE / 'stsmc.json').read_text())
        cfg['wave_control']['free_motion'].update(tracking_controller='stsmc', stsmc=stsmc)
    cfg['label'] = (f'{waves}% waves: GPS-start Stereo/IMU docking; '
                    f'F2M MaxSize={max_size}; mapping from 15 m, GPS ends/selection at 7 m; '
                    f'{force_cap_n:g} N/motor cap; {correction_cap_n:g} N correction cap, '
                    f'{force_tau_s:g} s force filter; one locked complete docking route; '
                    'semantic stereo geometry without absolute map-height veto; '
                    'pause for VO loss outside 2 m; retained docking map with continuous stereo/IMU localisation inside 2 m; '
                    'predictive cross-track control; route retained during VO loss.')
    if controller == 'stsmc':
        cfg['label'] = cfg['label'].replace('predictive cross-track control',
            'decoupled berth-X/Y/yaw super-twisting inside 4 m, 0.10 m/s; legacy approach outside')
    for overrides in (cfg['motion_overrides'], cfg['wave_control']['motion_overrides']):
        overrides['maximum_force_per_thruster_n'] = force_cap_n
        overrides['gps_maximum_force_per_thruster_n'] = force_cap_n
    cfg['wave_control']['ocean_state'] = waves / 50.0
    cfg['wave_control']['note'] = cfg['wave_control']['note'].replace('50%', f'{waves}%')
    runtime = json.loads((out / 'runtime.json').read_text())
    # Quay underside: 0.50 m deck height - 0.30 m thickness - 0.05 m = 0.15 m.
    runtime.update(ocean_state=waves / 50.0, presentation_centre=[8., 10., -.5],
                   mean_water_level_rise_m=.05)
    semantic = json.loads((out / 'semantic.json').read_text())
    semantic['stored_map_entry_handover'] = True
    semantic['warm_ready_file'] = str(out / 'SEMANTIC_READY.json')
    # The unqualified retention candidate remains disabled in every comparison.
    semantic.pop('static_feature_retention', None)
    slam = yaml.safe_load((out / 'slam.yaml').read_text())
    slam['/selene/slam/stereo_odometry']['ros__parameters']['OdomF2M/MaxSize'] = str(max_size)
    for name, data in [('docking.json', cfg), ('runtime.json', runtime), ('semantic.json', semantic)]:
        write_json(out / name, data)
    (out / 'slam.yaml').write_text(yaml.safe_dump(slam, sort_keys=False))
    sources = json.loads((out / 'runtime_source_hashes.json').read_text())
    for name in ('slam_matrix.py', 'run_slam_matrix.sh'):
        path = HERE / name
        sources[str(path.relative_to(ROOT))] = hashlib.sha256(path.read_bytes()).hexdigest()
    if controller == 'stsmc':
        write_json(out / 'stsmc.json', stsmc)
        for name in ('stsmc.py', 'stsmc.json', 'drive_node.py'):
            path = HERE / name
            sources[str(path.relative_to(ROOT))] = hashlib.sha256(path.read_bytes()).hexdigest()
    write_json(out / 'runtime_source_hashes.json', sources)
    write_json(out / 'comparison_setup.json', dict(
        waves_percent=waves, odom_f2m_max_size=max_size, profile=str(ROOT / 'config'),
        gps_start=True, gps_trigger_distance_m=cfg['gps_trigger_distance_m'],
        goal_selection_distance_m=cfg['goal_selection_distance_m'],
        gps_end_at_selection_distance=True, continue_with_last_map_correction=True,
        freeze_entry_path_near_quay=True,
        single_docking_route=True,
        stored_map_entry_distance_m=cfg['stored_map_entry_distance_m'],
        stored_map_entry_reference=cfg['stored_map_entry_reference'],
        pause_for_vo_loss_before_entry=True,
        semantic_geometry_without_absolute_height=True,
        path_controller='regularized_stsmc' if controller == 'stsmc' else 'predictive_cross_track',
        controller=controller, allocation_mode='fixed_diagonal',
        stsmc=cfg['wave_control']['free_motion'].get('stsmc'),
        predictive_tracking=dict(PREDICTIVE_DEFAULTS),
        correction_force_cap_n=correction_cap_n, correction_force_tau_s=force_tau_s,
        tracking_loss_policy='neutral during VO loss outside 2 m until tracking returns; inside 2 m continue stored route; stereo/IMU remains active, genuine visual dropouts use EKF propagation',
        selection_distance_reference='GPS planar distance to coarse_region_site_xy; same reference as SLAM activation',
        local_force_cap_n=cfg['motion_overrides']['maximum_force_per_thruster_n'],
        gps_force_cap_n=cfg['motion_overrides']['gps_maximum_force_per_thruster_n'],
        gps_speed_mps=cfg['motion_overrides']['gps_cruise_speed_mps'],
        local_cruise_mps=cfg['motion_overrides']['cruise_speed_mps'],
        near_quay_speed_mps=cfg['wave_control']['free_motion']['near_quay_speed_mps'],
        near_quay_distance_m=cfg['wave_control']['free_motion']['near_quay_distance_m'],
        final_stop_distance_m=.50, final_stop_speed_mps=.25,
        realtime_factor=cfg['realtime_factor'], static_feature_retention=False,
        source_profile_sha256={name: hashlib.sha256((out / name).read_bytes()).hexdigest()
                              for name in ('docking.json', 'runtime.json', 'semantic.json', 'slam.yaml', 'fusion.yaml')}))
    (out / 'git_status_before.txt').write_text(subprocess.check_output(
        ['git', 'status', '--short'], cwd=ROOT, text=True))
    print(f'Prepared GPS start; {waves}% waves; F2M {max_size}; '
          f'{force_cap_n:g} N/motor cap in GPS and local control; '
          f'{correction_cap_n:g} N corrective-force cap, {force_tau_s:g} s force filter; '
          '0.30 m/s local cruise, '
          '0.25 m/s within 1.5 m of entrance; 0.25 m/s within 0.50 m of final stop; '
          'VO loss pauses thrust outside 2 m until tracking returns; inside 2 m the map/route stays fixed while Mobile WaSR-T and stereo/IMU localisation remain active; '
          'complete docking route locks before local control; RTF 0.10; mapping from 15 m, GPS ends/goal selection at 7 m. No simulator started.', flush=True)
    if controller == 'stsmc':
        print('STSMC overrides local tracking: final mode at 4 m, speed capped at 0.10 m/s; '
              'higher lambda blended over 0.5 s. GPS unchanged. Accuracy not yet validated live.', flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--waves', type=int, choices=(0, 25, 50, 75), required=True)
    p.add_argument('--max-size', type=int, choices=(2000, 5000), required=True)
    p.add_argument('--force-cap-n', type=float, choices=(15., 40.), default=40.,
                   help='Per-motor force cap in GPS and local control; speed settings unchanged')
    p.add_argument('--correction-cap-n', type=float, default=5.,
                   help='Vessel-level learned transverse corrective-force magnitude cap')
    p.add_argument('--force-tau-s', type=float, default=4.,
                   help='Learned corrective-force filter time constant in simulated seconds')
    p.add_argument('--controller', choices=('legacy', 'stsmc'), default='legacy')
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--prepare-only', action='store_true')
    args = p.parse_args()
    if (args.waves, args.max_size) not in ALLOWED:
        p.error('Choose 0/2000, 25/2000, 25/5000, 50/2000, 50/5000, 75/2000, or 75/5000')
    out = args.output.resolve()
    if args.prepare_only:
        return prepare(out, args.waves, args.max_size, args.force_cap_n,
                       args.correction_cap_n, args.force_tau_s, args.controller)
    setup = json.loads((out / 'comparison_setup.json').read_text())
    assert (setup['waves_percent'], setup['odom_f2m_max_size']) == (args.waves, args.max_size)
    assert setup['local_force_cap_n'] == setup['gps_force_cap_n'] == args.force_cap_n
    assert setup['correction_force_cap_n'] == args.correction_cap_n
    assert setup['correction_force_tau_s'] == args.force_tau_s
    assert setup.get('controller', 'legacy') == args.controller
    runner.LABEL = json.loads((out / 'docking.json').read_text())['label']
    runner.CURRENT_SLAM_FILES.update(str((HERE / name).relative_to(ROOT))
                                    for name in ('slam_matrix.py', 'run_slam_matrix.sh'))
    sys.argv = [sys.argv[0], '--output', str(out)]
    runner.main()


if __name__ == '__main__':
    main()
