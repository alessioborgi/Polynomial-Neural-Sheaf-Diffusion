# Experiment guide

Run commands from the repository root after following the [installation instructions](../README.md#installation). Use `WANDB_MODE=disabled` for runs without W&B, or `WANDB_MODE=offline` to retain local logs. Dataset downloads may still require network access.

## Single runs

```bash
# General restriction maps with a Legendre filter
WANDB_MODE=disabled python -m exp.run \
  --dataset texas --model GeneralSheafPolynomial \
  --polynomial_type Legendre --poly_layers_K 8 --cuda 0

# Continuous-time diffusion; explicitly select the ODE solver
WANDB_MODE=disabled python -m exp.run \
  --dataset texas --model GeneralSheafODEPolynomial \
  --polynomial_type ChebyshevType1 --poly_layers_K 12 \
  --int_method rk4 --step_size 0.1 --max_t 1.0 --cuda 0

# Bundle maps and a Jacobi filter
WANDB_MODE=disabled python -m exp.run \
  --dataset texas --model BundleSheafPolynomial \
  --polynomial_type Jacobi --jacobi_alpha 0.0 --jacobi_beta 0.5 \
  --poly_layers_K 8 --cuda 0

# Graph prediction on Peptides-func
WANDB_MODE=disabled python -m exp.run \
  --dataset peptides_func --model DiagSheafPolynomial \
  --pooling mean --batch_size 16 --eval_batch_size 32 --cuda 0
```

Add `--epochs 5 --folds 1` for a short node-task smoke test. Full experiment settings are in `exp/scripts/run_*.sh`; these include both baseline and polynomial runs. Fixed splits are stored in `splits/`, and processed data is cached in `datasets/`.

## A minimal PolyNSD sweep

Save the following as a YAML file, then pass it to `wandb sweep --entity YOUR_ENTITY --project PolyNSD path/to/sweep.yaml`:

```yaml
program: exp/run.py
method: random
metric:
  name: val_acc
  goal: maximize
parameters:
  dataset:
    value: texas
  model:
    values: [DiagSheafPolynomial, BundleSheafPolynomial, GeneralSheafPolynomial]
  polynomial_type:
    value: ChebyshevType1
  poly_layers_K:
    values: [2, 4, 8, 16]
  d:
    values: [2, 3, 4]
  layers:
    values: [2, 4]
  hidden_channels:
    values: [16, 32]
  cuda:
    value: 0
  seed:
    value: 43
  folds:
    value: 10
command:
  - ${env}
  - python
  - ${program}
  - ${args}
```

`cuda: 0` addresses the first GPU visible to each agent, including agents launched by `run_sweeps.sh`. Use each task's validation metric and optimization direction when adapting the sweep. Keep the data split, seed, and selection rule fixed when comparing models. The repository does not include a single command that reproduces every paper table.

## Analysis and ablations

| Experiment | Entry point |
|---|---|
| PolyNSD versus NSD | `exp/run_polynsd_vs_nsd.py` |
| First-layer restriction maps | `exp/scripts/run_roman_empire_first_layer_maps_comparison.sh` |
| Spectral responses | `visualizations/plot_spectral_response.py` |
| Spectral band ablation | `visualizations/spectral_band_ablation.py` |
| Dirichlet energy | `visualizations/dirichlet.py` |
| Oversquashing / influence | `visualizations/oversquashing.py` |
| Tree-NeighborsMatch | `visualizations/tree_oversquashing.py` |
| Spectral GNN sweep | `models/tests_and_experiments/baseline/chebgnn_sweep.yaml` |
| CityNetwork long-range sweep | `models/tests_and_experiments/city_networks_long_range/long_range.yaml` |

```bash
# Collect and plot Dirichlet energy results
WANDB_MODE=disabled python -m visualizations.dirichlet collect --device cpu
python -m visualizations.dirichlet plot

# Tree-NeighborsMatch benchmark
WANDB_MODE=disabled python -m visualizations.tree_oversquashing \
  --out_dir visualizations/figures/tree_oversquashing --device cpu \
  --models diag_sheaf bundle_sheaf general_sheaf --depths 2 3 4 5 6

# Independent baseline and CityNetwork sweep definitions
wandb sweep models/tests_and_experiments/baseline/chebgnn_sweep.yaml
wandb sweep --project CityNetwork_Influence_RF \
  models/tests_and_experiments/city_networks_long_range/long_range.yaml
```

Use each script's `--help` for its own flags. Analysis runs can train many models; start with a small dataset/seed/depth selection. Result CSVs and published plot inputs in `visualizations/csv_files/` are retained; new generated figures belong in `visualizations/figures/`.

## Resource measurements

Add `--resource_analysis` to the main runner for timing and system/GPU memory logging. `--profile_flops` enables best-effort PyTorch FLOP profiling, and `--flops_profile_epochs` limits the profiled epochs. For optional GPU telemetry and MAC estimation, install `nvidia-ml-py` and `torchprofile`, respectively. Unsupported metrics may be absent; do not interpret missing FLOP/MAC measurements as zero cost.

## Historical branches

`main` is the maintained branch. The former experimental branch tips are preserved as `archive/PolynomialModels` and `archive/interpolation_efficient` tags. These retain historical work without adding active branches. The interpolation tag also retains its five commits that are absent from `main`.
