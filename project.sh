#!/usr/bin/env bash
# Standalone entry point. No sudo, downloads, or edits to shell startup files.
set -eo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")"
action=${1:-demo}
if (( $# )); then shift; fi
case "$action" in
    check|test|demo|baseline|crossing|direct|straight|replay) ;;
    *) echo 'Usage: bash project.sh [check|test|demo|baseline|crossing|direct|straight|replay] [options]' >&2; exit 2 ;;
esac

# Hide any course overlay or Conda interpreter in this process only.
unset AMENT_PREFIX_PATH COLCON_PREFIX_PATH CMAKE_PREFIX_PATH ROS_PACKAGE_PATH
unset ROS_DISTRO ROS_VERSION ROS_PYTHON_VERSION PYTHONPATH PYTHONHOME VIRTUAL_ENV
unset LD_LIBRARY_PATH PKG_CONFIG_PATH RMW_IMPLEMENTATION ROS_LOCALHOST_ONLY
unset GZ_SIM_RESOURCE_PATH GZ_SIM_SYSTEM_PLUGIN_PATH GZ_CONFIG_PATH
export PATH=/usr/bin:/bin:/usr/sbin:/sbin
export PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1
export ROS_AUTOMATIC_DISCOVERY_RANGE=LOCALHOST
export ROS_HOME="$PWD/runs/ros_home" ROS_LOG_DIR="$PWD/runs/ros_logs"
export COLCON_HOME="$PWD/runs/colcon" MPLCONFIGDIR="$PWD/runs/matplotlib"

if [[ ! -f /opt/ros/jazzy/setup.bash ]]; then
    echo 'ROS 2 Jazzy is missing from /opt/ros/jazzy. Use Ubuntu 24.04 with Jazzy.' >&2
    exit 1
fi
source /opt/ros/jazzy/setup.bash
missing=()
for pair in colcon:python3-colcon-common-extensions cmake:cmake g++:g++ make:make; do
    command -v "${pair%:*}" >/dev/null || missing+=("${pair#*:}")
done
for package in ament_cmake rosidl_default_generators pluginlib dwb_core dwb_plugins dwb_critics \
    nav2_controller nav2_lifecycle_manager nav2_msgs ros2bag rosbag2_storage_sqlite3 \
    ros2launch ros_gz_bridge ros_gz_sim ros_gz_interfaces turtlebot3_gazebo \
    robot_state_publisher tf2_ros_py message_filters gz_sim_vendor gz_transport_vendor gz_msgs_vendor; do
    [[ -f "/opt/ros/jazzy/share/$package/package.xml" ]] || missing+=("ros-jazzy-${package//_/-}")
done
for package in numpy scipy yaml matplotlib; do
    # Importing Matplotlib creates a cache even for the read-only check.
    python3 -c "import importlib.util, sys; sys.exit(importlib.util.find_spec('$package') is None)" \
        || missing+=("python3-$package")
done
if (( ${#missing[@]} )); then
    echo 'Missing dependencies. Review before installing on a Jazzy machine:' >&2
    printf 'sudo apt install %s\n' "${missing[*]}" >&2
    exit 1
fi
python3 -c 'import gz.transport13, gz.msgs10.pose_v_pb2, rclpy, message_filters, tf2_ros'
command -v gz >/dev/null || { echo 'Missing Gazebo CLI. Check ros-jazzy-ros-gz-sim.' >&2; exit 1; }
echo 'ROS 2 Jazzy, Gazebo Harmonic, Nav2 and Python dependencies found.'
if [[ "$action" == check ]]; then exit 0; fi

if [[ "$action" == replay ]]; then exec python3 -m evaluation.replay "$@"; fi

mkdir -p runs
# Incremental rebuild keeps C++ changes in sync after git pull.
bash build_nav2.sh
case "$action" in
    test)
        source nav2/install/local_setup.bash
        python3 -c 'from crowd_dwb.msg import TrackArray, TrajectoryCheck'
        python3 -m unittest discover -s tests -q
        ctest --test-dir nav2/build/crowd_dwb --output-on-failure
        ;;
    direct)
        source nav2/install/local_setup.bash
        exec python3 -m evaluation.direct_view "$@"
        ;;
    straight) exec bash run_straight.sh "$@" ;;
    demo) exec bash run_aisle.sh --corrected --align --filter-walls --map-boxes --local-goal "$@" ;;
    baseline) exec bash run_aisle.sh "$@" ;;
    crossing) exec bash run_crossing.sh "$@" ;;
esac
