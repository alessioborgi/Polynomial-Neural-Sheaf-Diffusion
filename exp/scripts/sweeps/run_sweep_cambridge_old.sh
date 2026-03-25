#!/bin/bash
#SBATCH -J PolySheaf_Sweep
#SBATCH --account=lio-charm-sl2-gpu
#SBATCH -p ampere
#SBATCH --gres=gpu:1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --time=24:00:00
#SBATCH --output=/home/ab3352/Polynomial-Neural-Sheaf-Diffusion/logs/%x_%j.out
#SBATCH --error=/home/ab3352/Polynomial-Neural-Sheaf-Diffusion/logs/%x_%j.err

set -euo pipefail

echo "=== Job Start: $(date) ==="
echo "Node: $(hostname)"
echo "GPU: $(nvidia-smi --query-gpu=name --format=csv,noheader 2>/dev/null || echo N/A)"

module purge
module load rhel8/default-amp

REPO_DIR=/home/ab3352/Polynomial-Neural-Sheaf-Diffusion
mkdir -p "$REPO_DIR/logs"
cd "$REPO_DIR" || exit 1

if [ -f ".venv/bin/activate" ]; then
    source .venv/bin/activate
elif [ -n "${CONDA_BASE:-}" ]; then
    source "$CONDA_BASE/etc/profile.d/conda.sh"
    conda activate "${CONDA_ENV_NAME:-poly-nsd-mac}"
else
    DEFAULT_CONDA_BASE=/usr/local/software/archive/linux-scientific7-x86_64/gcc-9/miniconda3-4.7.12.1-rmuek6r3f6p3v6fdj7o2klyzta3qhslh
    source "$DEFAULT_CONDA_BASE/etc/profile.d/conda.sh" || { echo "ERROR: cannot source conda.sh"; exit 1; }
    conda activate "${CONDA_ENV_NAME:-poly-nsd-mac}" || { echo "ERROR: cannot activate env ${CONDA_ENV_NAME:-poly-nsd-mac}"; exit 1; }
fi

echo "Python: $(which python)"
echo "Wandb:  $(which wandb || echo NOT_FOUND)"
python --version
wandb --version || { echo "ERROR: wandb not available in this env"; exit 1; }

export WANDB_ENTITY="${WANDB_ENTITY:-sheaf-project-team}"
export ENTITY="${ENTITY:-$WANDB_ENTITY}"
export WANDB_PROJECT="${WANDB_PROJECT:-PolySD_Cambridge}"
export WANDB_MODE="${WANDB_MODE:-online}"

if [ -n "${WANDB_API_KEY:-}" ]; then
    wandb login --relogin "$WANDB_API_KEY"
elif [ ! -f "${HOME}/.netrc" ]; then
    echo "ERROR: WANDB_API_KEY is not set and ${HOME}/.netrc was not found."
    echo "Set WANDB_API_KEY before sbatch, or login once on the cluster so wandb agent can authenticate non-interactively."
    exit 1
fi

SWEEP_CONFIG="${1:-${SWEEP_CONFIG:-}}"
SWEEP_ID="${2:-${SWEEP_ID:-}}"

if [ -n "$SWEEP_CONFIG" ] && [ ! -f "$SWEEP_CONFIG" ]; then
    echo "ERROR: sweep config not found: $SWEEP_CONFIG"
    exit 1
fi

if [ -z "$SWEEP_ID" ] && [ -n "$SWEEP_CONFIG" ]; then
    echo "Creating W&B sweep from config: $SWEEP_CONFIG"
    SWEEP_CREATE_OUTPUT=$(wandb sweep --entity "$WANDB_ENTITY" --project "$WANDB_PROJECT" "$SWEEP_CONFIG")
    echo "$SWEEP_CREATE_OUTPUT"
    SWEEP_ID=$(echo "$SWEEP_CREATE_OUTPUT" | awk '/wandb agent /{print $3}' | tail -n 1)
fi

if [ -z "$SWEEP_ID" ]; then
    echo "ERROR: no sweep id provided."
    echo "Usage:"
    echo "  sbatch exp/scripts/sweeps/run_sweep_cambridge.sh path/to/sweep.yaml"
    echo "  sbatch exp/scripts/sweeps/run_sweep_cambridge.sh '' entity/project/sweep_id"
    exit 1
fi

echo "Launching W&B agent for: $SWEEP_ID"
srun wandb agent "$SWEEP_ID"

echo "=== Job End: $(date) ==="
