#!/usr/bin/env bash

set -euo pipefail

# Reviewer-style comparison:
# learn the restriction maps only once in the first layer (`--linear=True`)
# and then compare standard NSD against PolyNSD under the same shared-sheaf setup.
# You can swap among the heterophilous datasets with DATASET=...

ENTITY="${ENTITY:-}"
CUDA_DEVICE="${CUDA_DEVICE:-0}"
DATASET="${DATASET:-minesweeper}"
FOLDS="${FOLDS:-3}"
EPOCHS="${EPOCHS:-300}"
EARLY_STOPPING="${EARLY_STOPPING:-50}"
HIDDEN_CHANNELS="${HIDDEN_CHANNELS:-32}"
LAYERS="${LAYERS:-3}"
LR="${LR:-0.005}"
SEED="${SEED:-43}"
POLY_TYPE="${POLY_TYPE:-ChebyshevType1}"
POLY_K="${POLY_K:-4}"
WANDB_PROJECT="${WANDB_PROJECT:-${DATASET}_first_layer_maps_comparison}"

COMMON_ARGS=(
  --dataset="${DATASET}"
  --add_hp=False
  --add_lp=True
  --d=3
  --dropout=0.1
  --early_stopping="${EARLY_STOPPING}"
  --epochs="${EPOCHS}"
  --folds="${FOLDS}"
  --hidden_channels="${HIDDEN_CHANNELS}"
  --input_dropout=0.5
  --layers="${LAYERS}"
  --linear=True
  --lr="${LR}"
  --second_linear=True
  --sheaf_decay=0.0005
  --weight_decay=0.0003
  --left_weights=True
  --right_weights=True
  --use_act=True
  --normalised=True
  --edge_weights=True
  --stop_strategy=acc
  --seed="${SEED}"
  --cuda="${CUDA_DEVICE}"
  --entity="${ENTITY}"
  --wandb_project="${WANDB_PROJECT}"
)

python -m exp.run \
  "${COMMON_ARGS[@]}" \
  --model=DiagSheafPolynomial \
  --polynomial_type="${POLY_TYPE}" \
  --poly_layers_K="${POLY_K}" \
  --lambda_max_choice=analytic 
  
python -m exp.run \
  "${COMMON_ARGS[@]}" \
  --model=DiagSheaf


