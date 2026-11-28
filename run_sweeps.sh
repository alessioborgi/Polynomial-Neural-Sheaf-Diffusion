#!/usr/bin/env bash
# Run one W&B agent per visible GPU, or one CPU agent when CUDA_DEVICES=cpu.
set -euo pipefail

if [[ $# -ne 1 || "$1" != */*/* ]]; then
    echo "Usage: CUDA_DEVICES=0,1 bash run_sweeps.sh ENTITY/PROJECT/SWEEP_ID" >&2
    echo "Use CUDA_DEVICES=cpu for a single CPU agent." >&2
    exit 2
fi
command -v wandb >/dev/null || { echo "wandb is not on PATH; activate your environment." >&2; exit 1; }
cd "$(dirname "${BASH_SOURCE[0]}")"
IFS=',' read -r -a devices <<< "${CUDA_DEVICES:-${CUDA_VISIBLE_DEVICES:-0}}"
pids=()
cleanup() {
    for pid in "${pids[@]}"; do kill "$pid" 2>/dev/null || true; done
}
trap cleanup INT TERM EXIT
for device in "${devices[@]}"; do
    [[ "$device" != cpu ]] || device=""
    CUDA_VISIBLE_DEVICES="$device" wandb agent "$1" &
    pids+=("$!")
done
status=0
for pid in "${pids[@]}"; do wait "$pid" || status=1; done
trap - INT TERM EXIT
exit "$status"
