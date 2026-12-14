#!/usr/bin/env bash
# Isolated local software-only ROS controller for the existing CPU renderer.
set -eo pipefail
home_root="$(cd -- "$(dirname -- "$0")/.." && pwd)"
legacy_root="${VLA_LEGACY_ROOT:-$HOME/uav/Embodied-intelligent-behavior}"
args=("$@")
set --
source /opt/ros/noetic/setup.bash
source "$legacy_root/sim_ws/devel/setup.bash"
source "$legacy_root/.venv/bin/activate"
cd "$home_root"
export PYTHONPATH="$home_root/bridge:$home_root:${PYTHONPATH:-}"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 VLA_MODE=gazebo ROS_IP=127.0.0.1
export ROS_MASTER_URI=http://127.0.0.1:11962 GAZEBO_MASTER_URI=http://127.0.0.1:11963
if [[ "${args[0]}" == "row" ]]; then
    exec python3 -m scripts.flexed_v8_row "${args[@]:1}"
fi
if [[ "${args[0]}" == "transit" ]]; then
    exec python3 -m scripts.flexed_v8_mobile_transit "${args[@]:1}"
fi
if [[ "${args[0]}" == "transfer" ]]; then
    exec python3 -m scripts.flexed_v8_transfer "${args[@]:1}"
fi
exec python3 -m scripts.flexed_v8_cpu "${args[@]}"
