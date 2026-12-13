#!/usr/bin/env bash
# Straight centerline through the six mixed-motion lanes, at 0.22 m/s maximum.
set -eo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")"
exec bash run_aisle.sh --corrected --align --filter-walls --local-goal --scenario mixed6 "$@"
