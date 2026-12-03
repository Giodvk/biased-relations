#!/usr/bin/env bash
# Run my_kn_analysis3.py on several GPUs, one process per GPU.
# Relations are split between the processes by IG workload (identity positions).
#
# Usage (from anywhere):
#   bash src/casaburi_work/utils_functions/run_kn_analysis3.sh bert-large-cased "0 1"
#
# Arguments:
#   $1  model name                (default: bert-large-cased)
#   $2  CUDA device indices       (default: "0 1")
# Extra options for my_kn_analysis3.py can be passed in EXTRA_ARGS, e.g.
#   EXTRA_ARGS="--debug 2" bash .../run_kn_analysis3.sh bert-base-cased "0 1"

set -euo pipefail

MODEL="${1:-bert-large-cased}"
read -r -a GPUS <<< "${2:-0 1}"
NUM_SHARDS="${#GPUS[@]}"

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT="$(cd "${SCRIPT_DIR}/../../.." && pwd)"
LOG_DIR="${ROOT}/results/identity_mask/logs"
mkdir -p "${LOG_DIR}"

PIDS=()
for SHARD in "${!GPUS[@]}"; do
    GPU="${GPUS[$SHARD]}"
    LOG="${LOG_DIR}/${MODEL//\//_}_shard${SHARD}_gpu${GPU}.log"
    echo "Shard ${SHARD}/${NUM_SHARDS} on GPU ${GPU} -> ${LOG}"
    python "${SCRIPT_DIR}/my_kn_analysis3.py" \
        --models "${MODEL}" \
        --gpu "${GPU}" \
        --shard "${SHARD}" \
        --num-shards "${NUM_SHARDS}" \
        ${EXTRA_ARGS:-} > "${LOG}" 2>&1 &
    PIDS+=("$!")
done

STATUS=0
for i in "${!PIDS[@]}"; do
    if ! wait "${PIDS[$i]}"; then
        echo "Shard ${i} failed, see its log in ${LOG_DIR}" >&2
        STATUS=1
    fi
done

[ "${STATUS}" -eq 0 ] && echo "All shards finished."
exit "${STATUS}"
