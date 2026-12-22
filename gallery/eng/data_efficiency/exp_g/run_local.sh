#!/bin/bash
# Train a range of experiment G's runs one after another on this machine:
#   ./exp_g/run_local.sh 0 19     G-1's sparse runs
#   ./exp_g/run_local.sh 20 59    G-2
#   ./exp_g/run_local.sh 60 69    G-1's dense runs, retrained here (optional)
# Finished runs are skipped, so an interrupted range can be started again.
set -euo pipefail
cd "$(dirname "$0")/.."
FIRST=${1:?first run} LAST=${2:?last run}
export HF_HUB_OFFLINE=1
AWAKE=()
if command -v caffeinate >/dev/null; then AWAKE=(caffeinate -i); fi  # macOS: no idle sleep
for ((t = FIRST; t <= LAST; t++)); do
    ${AWAKE[@]+"${AWAKE[@]}"} uv run python -m exp_g.train_g --run "$t"
done
