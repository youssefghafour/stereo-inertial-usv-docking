#!/usr/bin/env bash
set -eo pipefail
ROOT=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)
WORKSPACE=${USV_WORKSPACE:-$(cd "$ROOT/../.." && pwd)}
source /opt/ros/jazzy/setup.bash
PREFIX="$WORKSPACE/reference/stonefish_performance_install"
cmake -S "$WORKSPACE/reference/stonefish" -B "$WORKSPACE/reference/stonefish_build" \
    -DCMAKE_BUILD_TYPE=Release -DBUILD_TESTS=OFF -DCMAKE_INSTALL_PREFIX="$PREFIX"
cmake --build "$WORKSPACE/reference/stonefish_build" -j "${USV_BUILD_JOBS:-2}"
cmake --install "$WORKSPACE/reference/stonefish_build"
export CMAKE_PREFIX_PATH="$PREFIX:${CMAKE_PREFIX_PATH:-}"
export LD_LIBRARY_PATH="$PREFIX/lib:${LD_LIBRARY_PATH:-}"
cd "$WORKSPACE"
colcon build --packages-select stonefish_ros2 docking_sim --symlink-install \
    --cmake-args -DCMAKE_BUILD_TYPE=Release -DBUILD_TESTING=OFF -DPython3_EXECUTABLE=/usr/bin/python3 -DOpenCV_DIR=/usr/lib/x86_64-linux-gnu/cmake/opencv4
