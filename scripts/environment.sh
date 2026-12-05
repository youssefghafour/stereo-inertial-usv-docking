#!/usr/bin/env bash
# Source from launch/check wrappers; keeps installed dependencies out of Git.
USV_ROOT=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)
export USV_WORKSPACE=${USV_WORKSPACE:-$(cd "$USV_ROOT/../.." && pwd)}
export USV_MODEL_CACHE=${USV_MODEL_CACHE:-"$HOME/.cache/usv-docking"}
export USV_PYTHON=${USV_PYTHON:-"$USV_MODEL_CACHE/venv/bin/python"}
export USV_DETECTOR_WEIGHTS=${USV_DETECTOR_WEIGHTS:-"$USV_ROOT/models/post_detector.pt"}
source /opt/ros/jazzy/setup.bash
source "$USV_WORKSPACE/install/setup.bash"
export DISPLAY=${DISPLAY:-:0}
if [[ -z ${XAUTHORITY:-} ]]; then
    for auth_file in /run/user/"$(id -u)"/.mutter-Xwaylandauth.*; do
        if [[ -r "$auth_file" ]]; then export XAUTHORITY="$auth_file"; break; fi
    done
fi
export ROS_DOMAIN_ID=${ROS_DOMAIN_ID:-213} ROS_LOCALHOST_ONLY=1
export RMW_IMPLEMENTATION=rmw_cyclonedds_cpp OMP_NUM_THREADS=2 PYTHONDONTWRITEBYTECODE=1
export YOLO_CONFIG_DIR="$USV_MODEL_CACHE/yolo" MPLCONFIGDIR="$USV_MODEL_CACHE/matplotlib"
cd "$USV_ROOT"
