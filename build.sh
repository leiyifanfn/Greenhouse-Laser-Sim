#!/usr/bin/env bash
set -eo pipefail
cd "$(dirname "$0")"
source /opt/ros/humble/setup.bash
export MAKEFLAGS="-j${JOBS:-1}" CMAKE_BUILD_PARALLEL_LEVEL="${JOBS:-1}"
colcon build --executor sequential --cmake-args -DBUILD_TESTING=OFF
