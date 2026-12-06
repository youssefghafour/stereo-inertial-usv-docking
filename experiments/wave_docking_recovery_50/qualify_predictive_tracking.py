"""Recorded command audit and explicit synthetic control comparison; no ROS."""
import argparse
import json
from pathlib import Path
import time

import numpy as np

from drift_recovery import DriftCompensator
from predictive_tracking import PredictiveDrift
from free_motion import AzimuthDrive, guidance, wrap

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
MOTION_FIXTURE = HERE/'fixtures/predictive_motion.json'


def synthetic_config():
    """Recorded configuration frozen with tests, not a movable run folder."""
    return json.loads(MOTION_FIXTURE.read_text())


def synthetic(kind, mass=65.7, disturbance_n=10., servo_rate=.7, duration=50.):
    """Unvalidated planar test plant: mass, drag, waves, measured servo lag.

    Does NOT reproduce Stonefish hydrodynamics or prove live path accuracy.
    All controllers see the same deterministic noisy velocity, never truth pose
    from a real recording. This is a mathematical unit simulation only.
    """
    cfg = synthetic_config()
    tracker = PredictiveDrift(cfg['drift']) if kind == 'predictive' else DriftCompensator(cfg['drift'])
    drive = AzimuthDrive(ROOT/'data/vehicle_assets/drones/selene.scn', cfg)
    drive.fixed_azimuth_active = kind != 'legacy'
    angles = (-drive.mount) % (2*np.pi)
    xy, v = np.array([0., .15]), np.array([.2, .12])
    path = np.array([[0., 0., 0.], [100., 0., 0.]])
    rows, times = [], []
    dt = .05
    for i in range(int(duration/dt)):
        t = dt*i
        noise = .01*np.array([np.sin(21*t), np.cos(17*t)])
        measured = np.r_[tracker.velocity_update(v+noise, 0., t, 'slam_map'), 0.]
        desired, _, _ = guidance(path, [*xy, 0.], 0, .2, cfg)
        start = time.perf_counter()
        desired, audit = tracker.correct(desired, [*xy, 0.], path, path, False, cfg)
        pwm, target, command = drive.step(desired, measured, angles, t, 15.)
        times.append(time.perf_counter()-start)
        angles = (angles+np.clip(wrap(np.asarray(target)-angles), -servo_rate*dt, servo_rate*dt)) % (2*np.pi)
        # Advance plant with force available at the measured axes at this tick.
        force = np.asarray(command['delivered_wrench'])[:2]
        disturbance = np.array([0., disturbance_n*(.35+np.sin(2*np.pi*t/5.))])
        acceleration = (force-80.*v*np.abs(v)+disturbance)/mass
        xy += dt*v+.5*dt*dt*acceleration
        v += dt*acceleration
        rows.append([t, *xy, *v, *desired[:2], audit['predicted_cross_track_m'],
                     max(abs(np.asarray(command['forces']))), max(abs(np.asarray(pwm)-1500))])
    rows = np.asarray(rows)
    e = rows[:, 2]
    return dict(rmse_m=float(np.sqrt(np.mean(e*e))), p95_m=float(np.percentile(abs(e), 95)),
                maximum_m=float(max(abs(e))), final_m=float(e[-1]),
                maximum_force_n=float(rows[:, -2].max()),
                compute_p95_ms=float(1000*np.percentile(times, 95))), rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--source', type=Path, required=True,
                        help='Recorded run containing drive.jsonl; may be archived anywhere')
    args = parser.parse_args()
    source = args.source.resolve()
    rows = [json.loads(s) for s in (source/'drive.jsonl').read_text().splitlines()]
    args.output.mkdir(exist_ok=True, parents=True)
    rows = [r for r in rows if r.get('mode') == 'path' and 'forces' in r]
    drive = AzimuthDrive(ROOT/'data/vehicle_assets/drones/selene.scn', {})
    e = np.array([r['tracking']['cross_track_m'] for r in rows])
    servo_errors = [np.degrees(wrap(np.asarray(r['commanded_servo_rad'])-
                                    r['measured_servo_rad'])) for r in rows]
    conditions = [np.linalg.cond(drive.matrix(r['measured_servo_rad'])) for r in rows[::10]]
    # Same requested wrenches, hypothetical already-aligned diagonal axes.
    # Static allocation comparison, NOT a new executed trajectory.
    residual_old, residual_new = [], []
    for r in rows[::10]:
        wanted = np.asarray(r['requested_wrench'])
        delivered = np.asarray(r['delivered_wrench'])
        _, _, hypothetical, _ = drive.allocate(wanted, drive.diagonal_angles, 15.)
        residual_old.append(abs(wanted[1]-delivered[1]))
        residual_new.append(abs(wanted[1]-hypothetical[1]))
    recorded = dict(source=str(source), path_commands=len(rows),
        vo_lost_commands=sum(r.get('vo_lost') is True for r in rows),
        cross_track_rmse_m=float(np.sqrt(np.mean(e*e))), cross_track_max_m=float(max(abs(e))),
        servo_error_p95_deg=float(np.percentile(abs(np.array(servo_errors)), 95)),
        allocator_condition_p95=float(np.percentile(conditions, 95)),
        fixed_diagonal_condition=float(np.linalg.cond(drive.matrix(drive.diagonal_angles))),
        at_least_one_motor_saturated_fraction=float(np.mean([max(abs(np.array(r['forces'])))>14.99 for r in rows])),
        recorded_sway_allocation_error_mean_n=float(np.mean(residual_old)),
        hypothetical_settled_diagonal_sway_error_mean_n=float(np.mean(residual_new)),
        interpretation='Command/estimated-pose audit; allocator force is predicted, not measured physical thrust.')
    results, trace = {}, {}
    for label, mass, wind, servo in [('calm',65.7,0.,.7),('waves',65.7,10.,.7),
                                    ('heavier_slower',98.55,10.,.35)]:
        results[label] = {}
        for kind in ('legacy', 'diagonal_only', 'predictive'):
            metrics, data = synthetic(kind, mass, wind, servo)
            results[label][kind] = metrics
            trace[label+'_'+kind] = data
    (args.output/'offline_metrics.json').write_text(json.dumps(dict(recorded=recorded,
        synthetic=results, live_validated=False), indent=2)+'\n')
    np.savez_compressed(args.output/'synthetic_traces.npz', **trace)
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(3, 1, figsize=(10, 8), sharex=True)
    for ax, label in zip(axes, results):
        for kind in results[label]:
            data = trace[label+'_'+kind]
            ax.plot(data[:, 0], data[:, 2], label=kind)
        ax.set_ylabel('Cross-track (m)');ax.set_title(label);ax.grid(alpha=.3)
    axes[0].legend();axes[-1].set_xlabel('Synthetic time (s)')
    fig.suptitle('Offline planar model only — not a Stonefish result')
    fig.tight_layout();fig.savefig(args.output/'synthetic_comparison.png', dpi=150);plt.close(fig)
    print(json.dumps(dict(recorded=recorded, synthetic=results), indent=2))


if __name__ == '__main__':
    main()
