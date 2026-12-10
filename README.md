# Stereo-inertial USV docking

ROS 2 Jazzy / Stonefish research project for a small surface vessel in a custom
quay scene. GPS drives the initial approach. Stereo/IMU localisation and observed
mapping activate at 15 m; GPS guidance ends and individual quay posts are selected at approximately
7 m, paired, and their midpoint becomes the persistent entrance target. Local
planning and thruster control then attempt the pre-dock and internal approach.

The current pipeline uses RTAB-Map stereo F2M, a separate IMU/odometry EKF, measured
stereo depth, Mobile WaSR-T water/sky masks, and a custom trained post detector.
The planner receives accumulated camera observations, not the complete scene map.
Stonefish truth is recorded by a separate evaluator, not used as localisation.

## Install

Use **Ubuntu 24.04 with ROS 2 Jazzy**, a working graphical desktop, and OpenGL 4.3+
GPU support. Start in a new workspace; this does not replace another installation.

```bash
mkdir -p ~/usv_ws/src
cd ~/usv_ws/src
git clone https://github.com/youssefghafour/stereo-inertial-usv-docking.git docking_sim
cd docking_sim

sudo apt install git curl patch cmake build-essential python3-venv python3-pytest \
  python3-colcon-common-extensions python3-matplotlib python3-yaml python3-pyproj \
  libgl1-mesa-dev libsdl2-dev libfreetype6-dev \
  ros-jazzy-rtabmap-slam ros-jazzy-rtabmap-odom ros-jazzy-rtabmap-sync \
  ros-jazzy-robot-localization ros-jazzy-cv-bridge ros-jazzy-message-filters \
  ros-jazzy-tf-transformations ros-jazzy-rmw-cyclonedds-cpp \
  ros-jazzy-image-transport ros-jazzy-pcl-conversions ros-jazzy-rosbag2-storage-mcap ros-jazzy-rosbag2-py

bash scripts/setup_dependencies.sh
bash scripts/build.sh
```

Dependencies are fetched at documented revisions outside this repository. Vehicle
meshes/materials are copied into ignored `data/vehicle_assets/`; neural dependencies
and downloaded weights go to `~/.cache/usv-docking`. Our patches are applied during
setup. See [third-party attribution](THIRD_PARTY.md).

Supply the separately distributed **custom RF-DETR Large post detector**:

```bash
cp /path/to/your/weights.pt models/post_detector.pt
# Alternatively: export USV_DETECTOR_WEIGHTS=/absolute/path/to/weights.pt
bash run_demo.sh --check-only
```

The trained detector is required and is not bundled. A stock detector or the old
YOLO berth-box model is not interchangeable with it. See [model instructions](models/README.md).
The earlier Depth Anything V2/eWaSR prototypes remain documented; the active
matrix runs use Mobile WaSR-T and measured stereo, with Depth Anything disabled.

## Run

From the repository directory, use one command for one visible simulation:

```bash
bash run_demo.sh 0 2000    # calm water
bash run_demo.sh 25 2000   # 25% wave setting, F2M map size 2000
bash run_demo.sh 25 5000
bash run_demo.sh 50 2000
bash run_demo.sh 50 5000
bash run_demo.sh 75 2000
bash run_demo.sh 75 5000
```

Run these separately. Each invocation creates a new directory under
`validation/0/`, runs offline checks, then starts the custom scene in an 1100×700
window. Ctrl+C requests clean shutdown. Previous results are never overwritten.
The legacy command also works:

```bash
bash experiments/wave_docking_recovery_50/run_slam_matrix.sh 50 2000 --force-cap-n 15
```

The exported profile keeps the current 15 N per-motor command cap, 0.30 m/s local
cruise request, 0.20 m/s request within 1.5 m of the entrance, and 0.10 m/s request
within 0.50 m of the final stop, 0.10 real-time
factor, and 300 simulated-second limit. These are commands, not guaranteed speeds;
a full run may take about 50 wall-clock minutes. It uses azimuth control with
surge, sway and yaw; earlier car-like planner modules are retained as inherited
research code. The matrix profile now uses a two-second predictive cross-track
controller and fixed diagonal thruster steering during local control, retaining
the existing velocity-PI gains and force/PWM limits.

One complete route is locked before local control and retained through entry.
During visual-odometry loss, the controller continues at the normal requested
speed using new EKF poses with the last available map correction. This does not
repair lost visual tracking or prevent inertial drift. See
[control changes, tracking-loss behaviour and offline evidence](docs/PREDICTIVE_CONTROL.md).
The update is offline-qualified; live improvement has not yet been established.
Optional `--force-cap-n 40` selects a separate 40 N cap; the default remains 15 N.

Wave percentages are labels for Stonefish `ocean_state` values 0, 0.5, 1.0 and 1.5
on the tested 0–2 scale, with amplitude multiplier 0.76. They are **not wave heights
in metres**, nor a claim about typical Norwegian sea conditions.

## Maps and evidence

A run writes reports, numerical maps, PNG maps, trajectories, command/state logs,
SLAM databases and evaluator evidence. Unknown cells are grey, free cells white,
and occupied cells black. The close-range entry submap is saved separately.

Selected existing evidence from `validation/0` is in [results](results/README.md).
The calm-water result recorded a completed ten-second goal HOLD. The included
wave runs did not establish completed docking/HOLD. Goal tracking errors must not
be confused with localisation error against ground truth.

![Calm-water observed map](results/waves_0_f2m_2000_goal7m/map_only.png)

## Development

```bash
bash scripts/test.sh      # offline tests only; no simulation
```

[Architecture and limitations](docs/ARCHITECTURE.md) explain frame conventions,
models, inherited code and evidence. [Export validation](docs/EXPORT_VALIDATION.md)
records checks performed on this publication copy.

This is simulation research, not production autonomy or sim-to-real validation.
Upstream source, upstream vehicle assets, raw recordings and model weights are
not committed. The instructor's Ålesund environment is not included. Authored
filenames were neutralised; the upstream `selene/...` ROS topics and frame IDs are
preserved for compatibility.

## Optional decoupled 3-DOF STSMC (December 2026)

```bash
bash run_demo.sh 50 5000 --force-cap-n 40 --correction-cap-n 5 --force-tau-s 4 --controller stsmc
```

Within 4 m of the entrance, independent berth-longitudinal, lateral and yaw
super-twisting loops replace legacy tracking. The heading reference stays aligned
with the locked berth; sway is commanded directly. The mode latches once entered.
Approach speed is capped at 0.10 m/s in this mode. The matrix profile places the
mean water surface 15 cm below the quay underside; waves change the instantaneous gap.
Stereo/IMU visual correction continues while the terminal docking map is frozen.
Goal-stage transitions preserve progress on an unchanged route.

This is regularized super-twisting control, not a demonstrated predefined-time or
1–2 cm accuracy guarantee. No new live validation accompanies this update.
See [controller details](experiments/wave_docking_recovery_50/STSMC.md).
