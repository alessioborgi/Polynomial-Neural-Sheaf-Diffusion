#!/bin/bash
#SBATCH -J PolySheaf_Sweep
#SBATCH --account=LIO-CHARM-SL2-GPU
#SBATCH -p ampere
#SBATCH --gres=gpu:1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --time=24:00:00
#SBATCH --output=/home/ab3352/Polynomial-Neural-Sheaf-Diffusion/logs/%x_%j.out
#SBATCH --error=/home/ab3352/Polynomial-Neural-Sheaf-Diffusion/logs/%x_%j.err

echo "=== Job Start: $(date) ==="
echo "Node: $(hostname)"
echo "GPU: $(nvidia-smi --query-gpu=name --format=csv,noheader 2>/dev/null || echo N/A)"

REPO_DIR=/home/ab3352/Polynomial-Neural-Sheaf-Diffusion
mkdir -p "$REPO_DIR/logs"
cd "$REPO_DIR" || exit 1

# ---- Conda (non-interactive) ----
CONDA_BASE=/usr/local/software/archive/linux-scientific7-x86_64/gcc-9/miniconda3-4.7.12.1-rmuek6r3f6p3v6fdj7o2klyzta3qhslh
source "$CONDA_BASE/etc/profile.d/conda.sh" || { echo "ERROR: cannot source conda.sh"; exit 1; }
conda activate poly-nsd-mac || { echo "ERROR: cannot activate env poly-nsd-mac"; exit 1; }

echo "Python: $(which python)"
echo "Wandb:  $(which wandb || echo NOT_FOUND)"
wandb --version || { echo "ERROR: wandb not available in this env"; exit 1; }

echo "Launching W&B Agent..."
# wandb agent adavit/ChebyshevT1SheafsDiag_AmazonRatings/ccpa7k78
# wandb agent adavit/ChebyshevT1SheafsBundle_RomanEmpire/7nh2ynsy
wandb agent adavit/ChebyshevT1SheafsDiag_Ogbn_Arxiv/6r725891
# wandb agent adavit/ChebyshevT1SheafsDiag_WikiCS/w8rhgfc7
# wandb agent adavit/JacobiSheafsGeneral_Squirrel/3f4er44t
# wandb agent adavit/ChebyshevT1SheafsDiag_WikiCS/wl7wretn
echo "=== Job End: $(date) ==="
