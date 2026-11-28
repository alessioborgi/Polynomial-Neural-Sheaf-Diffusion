#!/usr/bin/env bash
#SBATCH --job-name=polynsd-sweep
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --time=24:00:00
#SBATCH --output=logs/polynsd_%j.out
#SBATCH --error=logs/polynsd_%j.err

# Compatibility entry point. Set the account/partition on the sbatch command.
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-$(pwd)}"
exec bash exp/scripts/sweeps/run_sweep.sh "$@"
