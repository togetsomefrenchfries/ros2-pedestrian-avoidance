#!/usr/bin/env bash
set -eo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")"
source /opt/ros/jazzy/setup.bash
if [[ ! -f nav2/install/local_setup.bash ]]; then
    echo "Build the DWB package with bash build_nav2.sh first." >&2
    exit 1
fi
source nav2/install/local_setup.bash
export PYTHONDONTWRITEBYTECODE=1
exec python3 -m evaluation.crossing "$@"
