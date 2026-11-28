#!/usr/bin/env bash
#SBATCH --job-name=polynsd-sweep
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --time=24:00:00
#SBATCH --output=logs/polynsd_%j.out
#SBATCH --error=logs/polynsd_%j.err

# Before sbatch: activate your environment and run mkdir -p logs.
# Supply your cluster's account/partition with sbatch --account=... --partition=...
set -euo pipefail
if [[ $# -ne 1 || "$1" != */*/* ]]; then
    echo "Usage: sbatch exp/scripts/sweeps/run_sweep.sh ENTITY/PROJECT/SWEEP_ID" >&2
    exit 2
fi
cd "${SLURM_SUBMIT_DIR:-$(pwd)}"
command -v wandb >/dev/null || { echo "Activate the Python environment before submission." >&2; exit 1; }
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"
if [[ -n "${SLURM_JOB_ID:-}" ]]; then
    srun wandb agent "$1"
else
    exec wandb agent "$1"
fi
