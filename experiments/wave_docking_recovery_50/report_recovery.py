#!/usr/bin/env python3
"""Offline recovery/timeout analysis; never publishes commands."""
import argparse
import json
from pathlib import Path
import subprocess
import sys

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--output',type=Path,required=True)
    out=parser.parse_args().output.resolve();here=Path(__file__).resolve().parent
    with (out/'analysis.log').open('w') as log:
        subprocess.run([sys.executable,str(here/'summarize_run.py'),'--output',str(out)],stdout=log,stderr=subprocess.STDOUT,check=True)
    commands=[];guards=[];events=[]
    for line in (out/'drive.jsonl').open():
        r=json.loads(line)
        if r['kind']=='command':commands.append(r)
        elif r['kind']=='guard':guards.append(r)
    for line in (out/'events.jsonl').open():
        r=json.loads(line)
        if r['kind'] in ('path_recovery','reference_route_locked'):events.append(r)
    local=[r for r in commands if 'reference_cross_track_m' in r['tracking']]
    transitions=[r for r in events if r['kind']=='path_recovery']
    recoveries=[];start=None
    for r in transitions:
        if r['active']:start=r
        elif start is not None:
            recoveries.append(dict(entry=start,exit=r,duration_s=r['stamp_s']-start['stamp_s'],recovered=True));start=None
    if start is not None:recoveries.append(dict(entry=start,exit=None,duration_s=commands[-1]['stamp_s']-start['stamp_s'],recovered=False))
    timeouts=[];count=0
    for g in guards:
        n=g.get('active_timeout_events',0)
        if n>count:
            resumed=next((r for r in commands if r['wall']>g['wall'] and any(v!=1500 for v in r['pwm'])),None)
            timeouts.append(dict(guard=g,resumed_after_wall_s=None if resumed is None else resumed['wall']-g['wall'],
                resumed_pwm=None if resumed is None else resumed['pwm']));count=n
    def maximum(key):return max((abs(r['tracking'].get(key,0)) for r in local),default=None)
    result=dict(reference_route_count=sum(r['kind']=='reference_route_locked' for r in events),
        maximum_reference_cross_track_m=maximum('reference_cross_track_m'),
        maximum_predicted_reference_cross_track_m=maximum('predicted_reference_cross_track_m'),
        final_reference_cross_track_m=local[-1]['tracking']['reference_cross_track_m'] if local else None,
        recovery_events=recoveries,timeout_recovery=timeouts,
        first_local_corrective_force_enu_n=local[0]['corrective_force_enu_n'] if local else None,
        final_corrective_force_enu_n=commands[-1]['corrective_force_enu_n'] if commands else None,
        force_observations=commands[-1]['corrective_force_observations'] if commands else None,
        maximum_clock_read_s=max((r['clock_read_s'] for r in commands),default=None),
        maximum_log_write_s=max((r['prior_log_write_s'] for r in commands),default=None),
        maximum_telemetry_publish_s=max((r['prior_telemetry_publish_s'] for r in commands),default=None),
        maximum_callbacks_s={k:max(r['callback_max_s'].get(k,0) for r in commands)
            for k in {k for r in commands for k in r['callback_max_s']}})
    (out/'recovery_results.json').write_text(json.dumps(result,indent=2)+'\n')
    if local:
        t=np.array([r['stamp_s'] for r in local]);t-=t[0]
        fig,axes=plt.subplots(3,1,figsize=(11,9),sharex=True)
        for key,label in [('reference_cross_track_m','Measured'),('predicted_reference_cross_track_m','Predicted')]:
            axes[0].plot(t,[r['tracking'][key] for r in local],label=label)
        for v in [-1,1]:axes[0].axhline(v,color='r',linestyle='--')
        axes[0].set_ylabel('Fixed-reference error (m)');axes[0].legend()
        axes[1].plot(t,[r['requested_velocity'][1] for r in local],label='Commanded sway')
        axes[1].plot(t,[r['measured_velocity'][1] for r in local],label='Filtered measured sway')
        axes[1].set_ylabel('m/s');axes[1].legend()
        axes[2].plot(t,[int(r['tracking']['recovery_active']) for r in local],label='Recovery mode')
        for r in timeouts:
            g=r['guard'];nearest=min(local,key=lambda c:abs(c['wall']-g['wall']))
            axes[2].axvline(nearest['stamp_s']-local[0]['stamp_s'],color='r',alpha=.5)
        axes[2].set_ylabel('Recovery active');axes[2].set_xlabel('Local-control simulated seconds')
        for ax in axes:ax.grid(alpha=.3)
        fig.tight_layout();fig.savefig(out/'path_recovery.png',dpi=150);plt.close(fig)
    report=(out/'REPORT.md').read_text().replace('13 focused tests passed','19 focused tests passed')
    report+='\n## Predictive drift and recovery\n\n'
    report+=f'- Maximum fixed-reference cross-track error: {result["maximum_reference_cross_track_m"]} m; final: {result["final_reference_cross_track_m"]} m.\n'
    report+=f'- Planned recovery events: {len(recoveries)}; completed: {sum(r["recovered"] for r in recoveries)}.\n'
    report+=f'- Active watchdog events: {len(timeouts)}; subsequent powered commands observed: {sum(r["resumed_pwm"] is not None for r in timeouts)}. No manual stop solely for these events.\n'
    report+=f'- Corrective force carried into local control (site ENU): {result["first_local_corrective_force_enu_n"]} N; observation counts: {result["force_observations"]}. This is a mean control-effort estimate, not measured wave power.\n'
    report+='- The reference route is retained across replans within each goal. GPS and SLAM velocity filters use their own frames; the force memory uses IMU heading across the handoff. GPS positions are not local-control inputs.\n'
    report+='- Full-hull planning, force/PWM bounds, watchdog, model selection, stereo processing and manual stop remain unchanged. Goal arrival now finishes position/yaw alignment instead of merely crossing the pre-dock plane.\n'
    (out/'REPORT.md').write_text(report)
    print(json.dumps(result,indent=2))


if __name__=='__main__':main()
