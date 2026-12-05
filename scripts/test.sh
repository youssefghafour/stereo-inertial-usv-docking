#!/usr/bin/env bash
set -eo pipefail
source "$(dirname -- "${BASH_SOURCE[0]}")/environment.sh"
export SELENE_FEATURE_TEST_LIBRARY="$(ros2 pkg prefix docking_sim)/lib/libvessel_semantic_features.so"
export SELENE_FEATURE_ROS_TEST_BINARY="$(ros2 pkg prefix docking_sim)/lib/docking_sim/feature_ros_conversion"
exec "$USV_PYTHON" -m pytest -q tests experiments/wave_docking_recovery_50/test_*.py \
    experiments/wave_docking/test_command_timing.py experiments/wave_docking/test_mobile_water.py \
    experiments/wave_docking/test_wave_mapping.py "$@"
