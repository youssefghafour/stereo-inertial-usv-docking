#!/usr/bin/env python3
"""Prepare isolated GPS-start comparisons using the latest tested speed logic."""
import argparse
from contextlib import redirect_stdout
import hashlib
import io
import json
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


def prepare(out, waves, max_size, force_cap_n=15.):
    if (waves,max_size) not in ALLOWED:
        raise ValueError('Unsupported comparison')
    if force_cap_n not in (15., 40.):
        raise ValueError('Supported per-motor force caps: 15 or 40 N')
    out.mkdir(parents=True,exist_ok=False)
    cfg=runner.prepare(out)
    cfg.update(gps_trigger_distance_m=15., goal_selection_distance_m=7.,
        gps_end_at_selection_distance=True, continue_with_last_map_correction=True,
        freeze_entry_path_near_quay=True, single_docking_route=True)
    cfg['wave_control']['free_motion'].update(near_quay_speed_mps=.20,
        final_stop_distance_m=.50, final_stop_speed_mps=.10,
        predictive_tracking=dict(PREDICTIVE_DEFAULTS), allocation_mode='fixed_diagonal')
    for overrides in (cfg['motion_overrides'], cfg['wave_control']['motion_overrides']):
        overrides.update(maximum_force_per_thruster_n=force_cap_n,
                         gps_maximum_force_per_thruster_n=force_cap_n)
    cfg['label']=(f'{waves}% waves: GPS-start Stereo/IMU docking; F2M MaxSize={max_size}; '
        f'mapping at 15 m, selection/GPS handoff at 7 m; {force_cap_n:g} N/motor; '
        'locked route with predictive cross-track control; EKF propagation during VO loss.')
    cfg['wave_control']['ocean_state']=waves/50.
    runtime=json.loads((out/'runtime.json').read_text());runtime['ocean_state']=waves/50.
    for name,data in [('docking.json',cfg),('runtime.json',runtime)]:write_json(out/name,data)
    slam=yaml.safe_load((out/'slam.yaml').read_text())
    slam['/selene/slam/stereo_odometry']['ros__parameters']['OdomF2M/MaxSize']=str(max_size)
    (out/'slam.yaml').write_text(yaml.safe_dump(slam,sort_keys=False))
    write_json(out/'comparison_setup.json',dict(waves_percent=waves,odom_f2m_max_size=max_size,
        gps_start=True,gps_trigger_distance_m=15.,goal_selection_distance_m=7.,
        gps_end_at_selection_distance=True, continue_with_last_map_correction=True,
        single_docking_route=True, path_controller='predictive_cross_track',
        allocation_mode='fixed_diagonal', predictive_tracking=dict(PREDICTIVE_DEFAULTS),
        local_force_cap_n=force_cap_n,gps_force_cap_n=force_cap_n,local_cruise_mps=.30,
        near_quay_speed_mps=.20,near_quay_distance_m=1.5,realtime_factor=.10,
        final_stop_speed_mps=.10,final_stop_distance_m=.50,
        static_feature_retention=False))
    (out/'git_status_before.txt').write_text(subprocess.check_output(['git','status','--short'],cwd=ROOT,text=True))
    print(f'Prepared {waves}% / F2M {max_size}; GPS start, SLAM 15 m, GPS handoff/selection 7 m; '
          f'{force_cap_n:g} N cap; predictive tracking on one locked route. No simulator started.',flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--waves', type=int, choices=(0, 25, 50, 75), required=True)
    p.add_argument('--max-size', type=int, choices=(2000, 5000), required=True)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--prepare-only', action='store_true')
    p.add_argument('--force-cap-n', type=float, choices=(15., 40.), default=15.)
    args = p.parse_args()
    if (args.waves, args.max_size) not in ALLOWED:
        p.error('Choose 0/2000, 25/2000, 25/5000, 50/2000, 50/5000, 75/2000 or 75/5000')
    out = args.output.resolve()
    if args.prepare_only:
        return prepare(out, args.waves, args.max_size, args.force_cap_n)
    setup = json.loads((out / 'comparison_setup.json').read_text())
    assert (setup['waves_percent'], setup['odom_f2m_max_size']) == (args.waves, args.max_size)
    assert setup['local_force_cap_n'] == setup['gps_force_cap_n'] == args.force_cap_n
    runner.LABEL = json.loads((out / 'docking.json').read_text())['label']
    runner.CURRENT_SLAM_FILES.update(str((HERE / name).relative_to(ROOT))
                                    for name in ('slam_matrix.py', 'run_slam_matrix.sh'))
    sys.argv = [sys.argv[0], '--output', str(out)]
    runner.main()


if __name__ == '__main__':
    main()
