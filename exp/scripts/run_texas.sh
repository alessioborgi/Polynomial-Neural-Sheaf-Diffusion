#!/bin/sh

 # Possible models: [ DiagSheaf, BundleSheaf, GeneralSheaf, DiagSheafChebyshev, BundleSheafChebyshev, GeneralSheafChebyshev, EquivariantDiagSheaf, EquivariantBundleSheaf, EquivariantGeneralSheaf, EquivariantDiagSheafChebyshev] 

python -m exp.run \
    --dataset=texas \
    --d=3 \
    --layers=4 \
    --hidden_channels=20 \
    --left_weights=True \
    --right_weights=True \
    --lr=0.02 \
    --maps_lr=0.005 \
    --input_dropout=0.0 \
    --dropout=0.7 \
    --use_act=True \
    --model=BundleSheafChebyshev \
    --normalised=True \
    --deg_normalised=False \
    --sparse_learner=True \
    --lambda_max_choice="iterative" \
    --chebyshev_layers_K=15 \
    --early_stopping=200 \
    --weight_decay=0.005 \
    --folds=10 \
    --entity="${ENTITY}"
    #### PARAMETERS USED FOR JOINT MODELS ####
    # --deg_normalised=False \
    # --dual_normalised=False \
    # --learn_first_maps=False \
    # --dual_linear=False \
    # --dual_left_linear=False \
    # --dual_right_linear=False \
    # --second_linear=False \
    # --node_edge_sims_time_dependent=True \
    # --rotation_invariant_sheaf_learner=True \