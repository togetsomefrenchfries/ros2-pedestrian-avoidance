#!/usr/bin/env bash
set -eo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")"
source /opt/ros/jazzy/setup.bash
colcon --log-base nav2/log build --base-paths nav2/crowd_dwb \
    --build-base nav2/build --install-base nav2/install --merge-install
