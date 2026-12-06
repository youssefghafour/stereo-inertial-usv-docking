# Predictive path control and visual-tracking continuity

This update concerns path following and continuity of pose publication. It does
not repair RTAB-Map feature matching or prove accurate localisation during a
long visual-odometry dropout. No new live simulation was run for publication.

## What changed in path following

The old controller low-pass-filtered planar velocity with a 0.6 s time constant,
then predicted cross-track error as `e + 1 second * v_cross`. A velocity PI loop
converted the corrected velocity request to a force/moment request. Steering
angles changed with each requested wrench.

The matrix profile now uses:

1. **A short-horizon predictive controller.** It projects the estimated boat pose
   onto the frozen route and measures signed lateral error and lateral velocity.
   A first-order model, `dv/dt = (u - v)/tau + d`, represents the response of the
   inner velocity loop. The residual-acceleration estimate `d` uses only past
   velocity samples and previously requested velocity. It includes disturbances
   and model error, not just waves.
2. **A two-second prediction with ten sample points.** The controller chooses a
   constant lateral velocity request that minimizes predicted cross-track error,
   lateral velocity, effort and change from the previous request. The resulting
   body-frame demand is bounded by the existing axis limits. Only that first
   request is applied; subsequent measurements produce a new prediction. Logged
   predictions use the bounded request. This is a small one-move predictive
   controller, not nonlinear vessel MPC or wave-spectrum prediction.
3. **Earlier braking of sideways motion.** If the boat is still on the path but
   already moving sideways, the predicted error calls for opposing thrust before
   a large position error accumulates. The nominal response time is 1.03 s;
   residual acceleration is filtered and decays in the forecast. These are
   approximate model assumptions, not identified wave-response dynamics.
4. **Fixed diagonal thruster axes during local control.** Four independently
   controlled forces can generate surge, sway and yaw without repeatedly turning
   the azimuth servos to follow each new force vector. The allocator still uses
   measured servo angles, including the initial transition to diagonal steering.
   It never assumes instantaneous servo motion. GPS keeps its previous steering
   policy. The per-motor force cap remains 15 N by default; that is a cap, not
   a command to run every motor continuously at 15 N.
5. **Correct three-dimensional velocity projection.** Child-frame velocity is
   rotated with the full SLAM quaternion before taking horizontal components.
   Roll, pitch and heave therefore cannot be mixed into planar velocity merely
   by dropping the vertical component before rotation. IMU yaw rate remains the
   rotational feedback. No EKF parameters or velocity-PI gains were changed.

Filtering still exists: the local predictive velocity measurement filter uses
0.15 s, the residual filter/forecast decay uses 0.6 s, and the previous bounded
slow corrective-force memory remains. This is not a new EKF, nor a predictor of
the exact next wave. Its feedback depends on the localisation estimate being
meaningful.

## One route and unchanged speed during VO loss

Mapping starts at the GPS-estimated 15 m trigger. GPS guidance stops at the 7 m
selection trigger. One observed-map route is planned through pre-dock, the
entrance and the internal stop. Once accepted, its geometry and target remain
locked through entry; queued planning jobs cannot replace it near the quay.
Initial target/path acquisition and existing phase-neutral commands still apply.

RTAB-Map publishes the map-to-odom correction. The separate EKF publishes new
odom poses. With `continue_with_last_map_correction=true`, if a timestamped graph
correction is temporarily unavailable, the localisation bridge combines the
**last established correction with each new EKF pose**. It does not invent an
initial correction, republish an old pose with a fresh stamp, or accept older
poses. Timestamped corrections are used again when available.

The drive process records VO-loss status but does not use that flag to stop,
lower the speed request or change the route. It continues following the stored
route with advancing EKF poses. Speed still follows the ordinary schedule:
0.30 m/s local cruise, 0.20 m/s within 1.5 m of the entrance plane, and 0.10 m/s
within 0.50 m of the final stop. These are requested speeds, not guarantees of
actual motion under waves or force saturation.

**This is dropout continuation, not a solution to tracking loss itself.**
A stored map does not measure where the boat currently is. With no visual
correction, inertial/velocity propagation can drift. On recovery the map estimate
can change; this update does not add a dedicated jump-smoothing mechanism.
Ground truth remains evaluator-only. No GPS position is used after handoff.

## Evidence and limits

The inspected pre-update fixed-route recording had 4,991 path-control commands,
zero reported VO-lost commands, estimated cross-track RMSE 22.11 cm and maximum
56.88 cm. Those are estimated-pose tracking errors, not independent physical
path errors. Servo demand-versus-position error P95 was 68.32 degrees; at least
one motor reached 15 N on 64.40% of commands. This identified an allocation and
response issue even without a reported VO dropout.

For the same recorded requested wrenches, hypothetical already-settled diagonal
axes reduced mean sway allocation residual from 2.1165 N to 0.0185 N. These are
allocation calculations, not measured Stonefish forces; the initial steering
transition is excluded from that calculation.

| Simplified offline plant | Old controller RMSE | Diagonal only RMSE | Predictive + diagonal RMSE |
|---|---:|---:|---:|
| Calm with initial lateral motion | 7.04 cm | 3.65 cm | 4.32 cm |
| Oscillating lateral disturbance | 20.31 cm | 11.80 cm | 9.21 cm |
| 50% heavier, half servo rate | 26.33 cm | 12.08 cm | 11.03 cm |

These are deterministic mathematical plants, not live wave-docking results.
Predictive control did not beat diagonal-only control on every metric: calm
RMSE and some transient P95/maximum errors were worse. The combined change did
improve the tested metrics relative to the previous controller. No live docking
or long-dropout accuracy improvement is claimed.

Focused tests exercise prediction, actual ROS message conversion, motor/PWM
bounds, neutral output, route persistence, and identical motor commands with
VO-loss status toggled. Small recorded map/configuration fixtures are packaged
with tests; relocating a private results directory cannot break these checks.

## Run

```bash
bash run_demo.sh 50 2000 --force-cap-n 15
bash run_demo.sh 75 2000 --force-cap-n 15
```

Run separately. `run_demo.sh --check-only` does not start Stonefish.
Profiles without the predictive/allocation settings retain the old controller.
For an explicit archived command audit:

```bash
python experiments/wave_docking_recovery_50/qualify_predictive_tracking.py \
  --source /path/to/recorded/run --output /path/to/new/offline/results
```
