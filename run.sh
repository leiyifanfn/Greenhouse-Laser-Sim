#!/usr/bin/env bash
set -eo pipefail
cd "$(dirname "$0")"
source /opt/ros/humble/setup.bash
source /usr/share/gazebo/setup.sh
source install/setup.bash
if [[ -d .venv/lib/python3.10/site-packages ]]; then export PYTHONPATH="$PWD/.venv/lib/python3.10/site-packages:${PYTHONPATH:-}"; fi
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-2}" OPENBLAS_NUM_THREADS="${OPENBLAS_NUM_THREADS:-1}"
export ROS_LOCALHOST_ONLY=1 ROS_DOMAIN_ID="${SIM_DOMAIN:-87}"
export GAZEBO_MASTER_URI="http://127.0.0.1:${SIM_PORT:-11487}"
export YOLO_AUTOINSTALL=false YOLO_OFFLINE=true GAZEBO_MODEL_DATABASE_URI=""
unset ROS_DISCOVERY_SERVER ROS_STATIC_PEERS
mkdir -p runs
exec python3 simulate.py "$@"
