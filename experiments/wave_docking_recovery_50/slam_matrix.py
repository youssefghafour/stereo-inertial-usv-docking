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

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
ALLOWED = {(0, 2000), (25, 2000), (25, 5000), (50, 2000), (50, 5000), (75, 2000)}


def write_json(path, data):
    path.write_text(json.dumps(data, indent=2) + '\n')


def prepare(out, waves, max_size):
    if (waves,max_size) not in ALLOWED:
        raise ValueError('Unsupported comparison')
    out.mkdir(parents=True,exist_ok=False)
    cfg=runner.prepare(out)
    cfg['label']=f'{waves}% waves: GPS-start Stereo/IMU docking; F2M MaxSize={max_size}; goal selection at 7 m.'
    cfg['wave_control']['ocean_state']=waves/50.
    runtime=json.loads((out/'runtime.json').read_text());runtime['ocean_state']=waves/50.
    for name,data in [('docking.json',cfg),('runtime.json',runtime)]:write_json(out/name,data)
    slam=yaml.safe_load((out/'slam.yaml').read_text())
    slam['/selene/slam/stereo_odometry']['ros__parameters']['OdomF2M/MaxSize']=str(max_size)
    (out/'slam.yaml').write_text(yaml.safe_dump(slam,sort_keys=False))
    write_json(out/'comparison_setup.json',dict(waves_percent=waves,odom_f2m_max_size=max_size,
        gps_start=True,gps_trigger_distance_m=10.,goal_selection_distance_m=7.,
        local_force_cap_n=15.,gps_force_cap_n=15.,local_cruise_mps=.30,
        near_quay_speed_mps=.10,near_quay_distance_m=1.5,realtime_factor=.10,
        static_feature_retention=False))
    (out/'git_status_before.txt').write_text(subprocess.check_output(['git','status','--short'],cwd=ROOT,text=True))
    print(f'Prepared {waves}% / F2M {max_size}; GPS start, SLAM 10 m, selection 7 m; 15 N cap.',flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--waves', type=int, choices=(0, 25, 50, 75), required=True)
    p.add_argument('--max-size', type=int, choices=(2000, 5000), required=True)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--prepare-only', action='store_true')
    args = p.parse_args()
    if (args.waves, args.max_size) not in ALLOWED:
        p.error('Choose 0/2000, 25/2000, 25/5000, 50/2000, 50/5000, or 75/2000')
    out = args.output.resolve()
    if args.prepare_only:
        return prepare(out, args.waves, args.max_size)
    setup = json.loads((out / 'comparison_setup.json').read_text())
    assert (setup['waves_percent'], setup['odom_f2m_max_size']) == (args.waves, args.max_size)
    runner.LABEL = json.loads((out / 'docking.json').read_text())['label']
    runner.CURRENT_SLAM_FILES.update(str((HERE / name).relative_to(ROOT))
                                    for name in ('slam_matrix.py', 'run_slam_matrix.sh'))
    sys.argv = [sys.argv[0], '--output', str(out)]
    runner.main()


if __name__ == '__main__':
    main()
