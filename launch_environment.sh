#!/usr/bin/env bash
set -eo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")"
seed=${1:-7}
gui=${2:-true}
[[ "$seed" =~ ^-?[0-9]+$ ]] || { echo "Seed must be an integer." >&2; exit 2; }
case "$gui" in true|false) ;; *) echo "GUI must be true or false." >&2; exit 2;; esac
export ROS_LOG_DIR="$PWD/runs/ros_logs"
export PYTHONDONTWRITEBYTECODE=1
export ROS_HOME="$PWD/runs/ros_home"
export GZ_HOMEDIR="$PWD/runs/gazebo"
mkdir -p "$ROS_LOG_DIR" "$ROS_HOME" "$GZ_HOMEDIR"
source /opt/ros/jazzy/setup.bash
if [[ ! -f nav2/install/local_setup.bash ]]; then
    echo "Build the DWB package with bash build_nav2.sh first." >&2
    exit 1
fi
source nav2/install/local_setup.bash
trap 'exit 130' INT
trap 'exit 143' TERM

while true; do
    run_dir=$(mktemp -d "$PWD/runs/environment-crowd-XXXXXXXX")
    python3 -m simulation.world "$run_dir/arena.sdf" "$seed"
    printf "scenario=crowd\nseed=%s\n" "$seed" > "$run_dir/settings.txt"
    export GZ_PARTITION="prob_rob_$(basename "$run_dir")"
    printf 'Environment files: %s\n' "$run_dir"
    status=0
    python3 -m simulation.environment_process ros2 launch "$PWD/simulation/environment.launch.py" "gui:=$gui" \
        "run_dir:=$run_dir" "seed:=$seed" || status=$?
    if [[ "$status" == 130 || "$status" == 143 || ! -s "$run_dir/collision.txt" ]]; then
        exit "$status"
    fi
    printf 'Collision with %s. Reloading seed %s. Start the planner again when ready.\n' \
        "$(cat "$run_dir/collision.txt")" "$seed"
done
