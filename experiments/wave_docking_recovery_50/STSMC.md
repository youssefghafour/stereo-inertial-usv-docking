# Super-twisting docking experiment

Enable with `--controller stsmc`. Omitting the flag retains the previous controller.
GPS control, localisation, route selection, map handling, actuator curves and
per-motor bounds are unchanged. Outside 4 m the previous path controller remains
active. On entering 4 m, three separate STSMC loops take over: berth-longitudinal X,
berth-lateral Y, and yaw. The old predictive correction and PI force controller
are not stacked on top of STSMC. This change also sets the mean water surface
15 cm below the quay underside; waves vary the instantaneous gap.

## Paper and implementation

The supplied `1955.pdf`, *Practical Predefined-Time Adaptive Sliding Mode Control
for Underactuated Surface Vehicles With Input Quantization* (Jiang, Yan and Yu),
defines a first-order adaptive sign controller in equation (14), an adaptive gain
in equation (15), and a time-varying sliding surface. It is **not** a super-twisting
controller. This implementation follows the user's explicit super-twisting request
for the fully actuated vessel; it does not reproduce the paper or its proof.

The controller projects the current estimated position onto the retained route.
It forms a nominal route velocity and subtracts `lambda * pose_error`, then applies
the existing forward/reverse/sway/yaw velocity limits independently per axis.
With velocities expressed in fixed berth axes (yaw rate remains scalar):

```
s = measured_velocity - bounded_reference_velocity
tau_berth = -k1 * sqrt(abs(s)) * sat(s / epsilon) + z
z_dot = -k2 * sat(s / epsilon)
```

Without velocity limiting, `s = error_velocity + lambda * position_error`.
`tau_berth` and the integral `z` use N, N and Nm; gains are force-domain controller
gains, not accelerations. Each component has its own gain and integral state,
retained in the berth frame across turns. The heading setpoint locks to the
inward berth centreline, so lateral error commands sway rather than changing
the desired heading. Body thrust is obtained by the explicit coordinate rotation.
Decoupled feedback loops do not remove physical hydrodynamic coupling or shared
motor saturation; the existing allocator still shares four motors across the axes.
The requested wrench is rotated to the vessel frame and sent through the existing
allocator using measured servo angles. Integration is inhibited when allocation
saturation would worsen windup. Neutral resets the integral. Simulated time is
used; duplicate time does not integrate and backwards time resets force memory.

The 5 N parameter still caps the GPS-learned transverse feedforward estimate.
That estimate is held during STSMC path control; STSMC integrates its own residual
disturbance correction. The 5 N value is **not** a total sway-thrust cap. Each motor
retains the requested 40 N cap and existing PWM limits.

## Final approach

At an estimated signed distance of 4 m or less to the locked entrance plane,
final mode latches. Over 0.5 simulated seconds, translational lambda increases
from 0.6 to 1.2 per second and heading lambda from 0.8 to 1.6 per second. The
forward reference speed reduces to at most 0.10 m/s. Route endpoints still taper
velocity, and the existing goal logic commands neutral. Mode changes do not
replace the route. Configurable values are in `stsmc.json`.

Outside 2 m from the locked entrance plane, local control commands neutral during
reported visual tracking loss, resuming when tracking returns. GPS control is
unchanged. At 2 m or less, docking-map updates pause and the handover latches,
retaining the map and route. Mobile WaSR-T feature selection and stereo/IMU
odometry continue supplying motion observations. Visual loss no longer pauses
thrust in this region; genuine dropouts use EKF propagation until VO recovers.
A stored map does not itself observe position. The earlier implementation
incorrectly stopped the complete semantic/VO pipeline at handover, causing
unbounded dead-reckoning drift. That behavior is removed. Route progress is
also retained when only the goal epoch changes on an identical route.

## Evidence and limitations

The public export's offline checks on 2026-12-11 passed: 99 tests, with one
recorded-run replay skipped because the private recording is not distributed.
See `docs/stsmc_export_tests.txt`. No simulator was started for this update.
Checks cover force signs, measured-azimuth allocation, bounds, smooth switching
near zero, integral anti-windup, time handling, reference preservation, final-mode
latching, neutral output, actual drive callback wiring, configuration isolation,
and the previous constructor-free fixture failures.

One test checks error reduction in a simple nominal planar plant with ideal pose,
linear drag and a synthetic lateral disturbance. It is not Stonefish validation.
No live run was performed. Boundary-layer regularization reduces sign-switching
chatter; it does not establish chatter-free physical actuators. Neither predefined
convergence time nor 1–2 cm actual path accuracy is established. The latter requires
timestamp-aligned evaluator-only ground truth, separate from controller/map-frame
tracking error. Existing docking/HOLD tolerances have not been tightened.

The new run records sliding surfaces, used/next integral forces, allocation
residuals, lambda, mode blend, pose errors and speed caps in `drive.jsonl`.
It also saves the controller configuration and source hashes in a new output
directory with `_stsmc` in its name, preserving earlier evidence.

## Run

Install the documented dependencies if absent:

```bash
bash scripts/setup_dependencies.sh
```

Then launch from the package directory:

```bash
bash experiments/wave_docking_recovery_50/run_slam_matrix.sh 50 5000 \
  --force-cap-n 40 --correction-cap-n 5 --force-tau-s 4 --controller stsmc
```

The repository commit and `FILES.txt` record the complete changed-file inventory.
