#!/bin/sh

python -m exp.run \
    --add_hp=False \
    --add_lp=True \
    --d=4 \
    --dataset=shanghai \
    --dropout=0.3 \
    --early_stopping=200 \
    --epochs=500 \
    --folds=1 \
    --hidden_channels=64 \
    --input_dropout=0.3 \
    --layers=16 \
    --lr=0.01 \
    --model=DiagSheafPolynomial \
    --poly_layers_K=16 \
    --lambda_max_choice=analytic \
    --second_linear=True \
    --sheaf_decay=0.0005 \
    --weight_decay=0.0005 \
    --left_weights=True \
    --right_weights=True \
    --use_act=True \
    --normalised=True \
    --edge_weights=True \
    --stop_strategy=acc \
    --entity="${ENTITY}"
