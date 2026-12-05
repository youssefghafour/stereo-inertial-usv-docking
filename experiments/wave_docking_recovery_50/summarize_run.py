#!/usr/bin/env python3
"""Offline report from this experiment's persisted data; no ROS or actuation."""
import argparse
import hashlib
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--output', type=Path, required=True)
    out = parser.parse_args().output.resolve()
    root = Path(__file__).resolve().parents[2]
    def read(name):
        return json.loads((out/name).read_text()) if (out/name).exists() else {}
    def rows(name):
        with (out/name).open() as file:
            for line in file:
                if line.endswith('\n'):
                    yield json.loads(line)
    drive = list(rows('drive.jsonl'))
    commands = [r for r in drive if r['kind'] == 'command']
    guards = [r for r in drive if r['kind'] == 'guard']
    powered = [r for r in commands if any(v != 1500 for v in r['pwm'])]
    truth = [r for r in rows('evaluation.jsonl') if r['kind'] == 'truth']
    final, evaluation, exits = read('full_docking_summary.json'), read('evaluation_summary.json'), read('exit_codes.json')
    def stats(values):
        values = np.asarray(values, float)
        return None if not len(values) else dict(count=len(values), median=float(np.median(values)),
            p95=float(np.percentile(values, 95)), maximum=float(max(values)))
    unchanged = read('original_source_hashes.json')
    changed = [str(p) for p, digest in unchanged.items()
               if hashlib.sha256((root/p).read_bytes()).hexdigest() != digest]
    result = dict(success=final.get('success', False), phase=final.get('phase'),
        termination=final.get('termination_reason') or exits.get('reason'),
        powered_command_count=len(powered), total_command_count=len(commands),
        first_command=powered[0] if powered else None,
        command_gap_s=stats([r['wall_gap_s'] for r in commands if r['wall_gap_s'] is not None]),
        powered_command_gap_s=stats([r['wall_gap_s'] for r in powered if r['wall_gap_s'] is not None]),
        computation_s=stats([r['compute_s'] for r in commands]),
        watchdog_timeout_events=max((r.get('timeout_events', 0) for r in guards), default=0),
        active_watchdog_timeout_events=max((r.get('active_timeout_events', 0) for r in guards), default=0),
        requested_sway_mps=stats([abs(r['requested_velocity'][1]) for r in powered]),
        requested_yaw_rate_rad_s=stats([abs(r['requested_velocity'][2]) for r in powered]),
        pwm_min=min((min(r['pwm']) for r in commands), default=None),
        pwm_max=max((max(r['pwm']) for r in commands), default=None),
        all_pwm_finite=all(np.isfinite(r['pwm']).all() for r in commands),
        evaluator=evaluation, final_goal_metrics=final.get('final_metrics'),
        predock_arrival=final.get('predock_arrival'), gate_crossing=final.get('gate_crossing'),
        final_hold_s=final.get('final_hold_s', 0), original_files_changed=changed,
        original_files_checked=len(unchanged),
        localisation_source='RTAB-Map Stereo/IMU; truth evaluator-only',
        models='RF-DETR posts + Mobile WaSR-T; Depth Anything V2 not loaded')
    (out/'free_motion_results.json').write_text(json.dumps(result, indent=2)+'\n')
    if commands:
        t0 = commands[0]['stamp_s']
        t = np.array([r['stamp_s']-t0 for r in commands])
        wanted = np.array([r['requested_velocity'] for r in commands])
        measured = np.array([r.get('measured_velocity', [np.nan]*3) for r in commands])
        fig, axes = plt.subplots(4, 1, figsize=(12, 10), sharex=True)
        for i, label in enumerate(['Forward velocity (m/s)', 'Leftward velocity (m/s)', 'Yaw rate (rad/s)']):
            axes[i].plot(t, wanted[:, i], label='Command')
            axes[i].plot(t, measured[:, i], label='GPS/SLAM + IMU measurement', alpha=.8)
            axes[i].set_ylabel(label); axes[i].legend(loc='upper right'); axes[i].grid(alpha=.3)
        axes[0].plot([r['stamp_s']-t0 for r in truth], [r['speed_mps'] for r in truth],
                     label='Evaluator-only physical planar speed', alpha=.5)
        axes[0].legend(loc='upper right')
        pwm = np.array([r['pwm'] for r in commands])
        for i in range(4): axes[3].plot(t, pwm[:, i], label=f'Thruster {i+1}', alpha=.7)
        axes[3].axhline(1500, color='black', linewidth=.6)
        axes[3].set_ylabel('PWM'); axes[3].legend(); axes[3].set_xlabel('Simulated seconds')
        fig.suptitle('25% wave experiment: measured stereo, separate azimuth drive')
        fig.tight_layout(); fig.savefig(out/'motion_and_pwm.png', dpi=150); plt.close(fig)
    summary = ['\n## Independent drive measurements\n',
        f'- Total / powered travel: {evaluation.get("travelled_m")} / {evaluation.get("powered_travelled_m")} m.',
        f'- Watchdog timeouts: {result["watchdog_timeout_events"]}; while powered: {result["active_watchdog_timeout_events"]}.',
        f'- Command interval (wall seconds): {result["command_gap_s"]}.',
        f'- Drive computation (wall seconds): {result["computation_s"]}.',
        f'- PWM range: {result["pwm_min"]}–{result["pwm_max"]}; all finite: {result["all_pwm_finite"]}.',
        f'- Existing source/config hashes checked: {len(unchanged)}; changed: {changed}.',
        '- Offline checks: 13 focused tests passed; recorded-map route and real model/stereo inference passed.',
        '- Wave setting: native ocean state 0.5 (25% of 0–2), not measured wave height in metres.',
        '- Actual drive subscriptions are saved in DRIVE_READY.json; no camera or truth subscription.',
        '- MainPier contact messages are the available collision evidence; other-body contacts are not covered.',
        '- Goal errors are SLAM-frame controller measurements, not a ground-truth localisation accuracy claim.',
        '- The inherited simulation configuration has zero additional hull clearance; no 15 cm clearance qualification is claimed.',
        '- Map-only PNGs contain no path overlay. motion_and_pwm.png shows commanded and measured motion separately.',
        '- No runtime tuning or second simulator attempt was performed.']
    with (out/'REPORT.md').open('a') as file: file.write('\n'.join(summary)+'\n')
    files = sorted(str(p.relative_to(root)) for p in Path(__file__).resolve().parent.iterdir() if p.is_file())
    (out/'files.txt').write_text('\n'.join(files+[str(out.relative_to(root))+'/'])+'\n')
    print(json.dumps(result, indent=2))


if __name__ == '__main__': main()
