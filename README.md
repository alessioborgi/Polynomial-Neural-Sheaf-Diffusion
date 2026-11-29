<div align="center">

# Polynomial Neural Sheaf Diffusion
### A Spectral Filtering Approach on Cellular Sheaves

[Alessio Borgi](https://scholar.google.com/citations?user=Ds4ktdkAAAAJ)<sup>1,2,†</sup>,
[Fabrizio Silvestri](https://scholar.google.com/citations?user=pi985dQAAAAJ)<sup>2</sup>,
[Pietro Liò](https://scholar.google.com/citations?user=4YhNJBEAAAAJ)<sup>1</sup>

<sup>1</sup>University of Cambridge, United Kingdom · <sup>2</sup>Sapienza University, Italy

<p>
  <a href="mailto:alessio.borgi@uniroma1.it">alessio.borgi@uniroma1.it</a> ·
  <a href="mailto:ab3352@cam.ac.uk">ab3352@cam.ac.uk</a> ·
  <a href="mailto:fsilvestri@diag.uniroma1.it">fsilvestri@diag.uniroma1.it</a> ·
  <a href="mailto:pl219@cam.ac.uk">pl219@cam.ac.uk</a>
</p>

<p><sup>†</sup>Corresponding author</p>

#### Forthcoming in Transactions on Machine Learning Research (TMLR)
#### [Paper and reviews on OpenReview](https://openreview.net/forum?id=3pG3toq8vI)

</div>

<p align="center">
  <a href="https://openreview.net/forum?id=3pG3toq8vI"><img src="https://img.shields.io/badge/TMLR-Forthcoming-1D5B79" alt="Forthcoming in TMLR" height="25"></a>
  <a href="https://arxiv.org/abs/2512.00242"><img src="https://img.shields.io/badge/arXiv-2512.00242-B31B1B" alt="Paper on arXiv" height="25"></a>
  <a href="https://github.com/alessioborgi/Polynomial-Neural-Sheaf-Diffusion"><img src="https://img.shields.io/badge/Code-GitHub-181717?logo=github" alt="Code" height="25"></a>
  <a href="https://www.python.org/"><img src="https://img.shields.io/badge/Python-3.10-3776AB?logo=python&logoColor=white" alt="Python 3.10 environment" height="25"></a>
  <a href="https://pytorch.org/"><img src="https://img.shields.io/badge/PyTorch-2.8-EE4C2C?logo=pytorch&logoColor=white" alt="PyTorch 2.8 environment" height="25"></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-CC0%201.0-lightgrey" alt="License: CC0 1.0" height="25"></a>
</p>

---

## Overview

Official implementation of [*Polynomial Neural Sheaf Diffusion: A Spectral Filtering Approach on Cellular Sheaves*](https://openreview.net/forum?id=3pG3toq8vI), forthcoming in **Transactions on Machine Learning Research (TMLR)**.

**PolyNSD** learns a spectral polynomial filter on a cellular sheaf Laplacian. A degree-`K` filter propagates information across up to `K` hops within a diffusion layer, while learned restriction maps encode relationships between adjacent nodes. Polynomial bases are evaluated through recurrences on a spectrally rescaled operator.

The repository includes diagonal, orthogonal (bundle), and general restriction maps; discrete and continuous-time models; NSD and spectral GNN baselines; and experiments on node classification, graph prediction, and long-range propagation.

<p align="center">
  <img src="assets/fig1_polynsd_architecture.png" width="100%" alt="Figure 1: PolyNSD architecture, from lifted node features and learned restriction maps to a sheaf Laplacian, polynomial spectral filtering, and a residual diffusion update.">
</p>

*Figure 1 from the TMLR manuscript: the PolyNSD architecture.*

## Installation

Run commands from the repository root. The environment files bootstrap **Python 3.10 and PyTorch 2.8**; `requirements.txt` supplies the shared experiment dependencies.

```bash
git clone --branch main https://github.com/alessioborgi/Polynomial-Neural-Sheaf-Diffusion.git
cd Polynomial-Neural-Sheaf-Diffusion

# Linux/Windows CPU environment
conda env create -f environment_cpu.yaml
conda activate polynsd
python -m pip install --no-build-isolation -r requirements.txt -f https://data.pyg.org/whl/torch-2.8.0+cpu.html
```

For **NVIDIA GPUs**, use `environment_gpu.yaml` and the matching CUDA 12.8 extensions:

```bash
conda env create -f environment_gpu.yaml
conda activate polynsd
python -m pip install --no-build-isolation -r requirements.txt -f https://data.pyg.org/whl/torch-2.8.0+cu128.html
```

For **Apple Silicon**, use `environment_mac_arm.yaml`, activate `polynsd`, then run `python -m pip install --no-build-isolation -r requirements.txt`. Native extensions may require Xcode Command Line Tools and compilation from source. The experiment runner uses CPU on macOS; it does not select MPS.

The three environment files are alternatives and use the same environment name. When changing PyTorch or CUDA, install matching `torch-scatter` and `torch-sparse` builds as described in the [PyG installation guide](https://pytorch-geometric.readthedocs.io/en/2.7.0/install/installation.html). `torch-householder` also needs a C++ compiler when no wheel is available. Build isolation is disabled so native extensions can use the PyTorch already installed in the environment.

```bash
python -m pytest -q
```

Some model tests load benchmark data and may download missing files. For CLI and launcher checks, run `python -m pytest tests -q`.

## Quick start

Run a small Texas experiment without a W&B account:

```bash
WANDB_MODE=disabled python -m exp.run \
  --dataset texas --model DiagSheafPolynomial \
  --polynomial_type ChebyshevType1 --poly_layers_K 8 \
  --d 3 --layers 2 --hidden_channels 16 \
  --epochs 5 --folds 1 --cuda 0
```

For the longer configured Texas run:

```bash
WANDB_MODE=disabled sh exp/scripts/run_texas.sh
```

Enable W&B logging with `wandb login`, `export WANDB_ENTITY=your-account`, and `export WANDB_PROJECT=PolyNSD`. Omit `WANDB_MODE=disabled` when logging online, or use `WANDB_MODE=offline` to store runs locally. `--entity` and `--wandb_project` override the environment variables.

`--cuda` is an index into visible GPUs. Use `--cuda 0` when one GPU is visible; CPU is selected automatically when CUDA is unavailable. For an explicit CPU run on a CUDA machine, set `CUDA_VISIBLE_DEVICES=""`.

## Configuration

Single runs use `argparse`: pass `--flag value` and inspect all options with `python -m exp.run --help`. Boolean arguments accept `true/false`, `yes/no`, or `1/0`. W&B sweep configurations live in [`exp/scripts/sweeps/`](exp/scripts/sweeps/).

### Models: `--model`

| Restriction maps | Discrete PolyNSD | Continuous-time PolyNSD | NSD baseline |
|---|---|---|---|
| Diagonal | `DiagSheafPolynomial` | `DiagSheafODEPolynomial` | `DiagSheaf`, `DiagSheafODE` |
| Orthogonal (bundle) | `BundleSheafPolynomial` | `BundleSheafODEPolynomial` | `BundleSheaf`, `BundleSheafODE` |
| General | `GeneralSheafPolynomial` | `GeneralSheafODEPolynomial` | `GeneralSheaf`, `GeneralSheafODE` |

Spectral baselines: `ChebNet`, `ChebNetV2` (alias `ChebNetII`), `BernNet` (alias `BerNet`), and `PolySpecGNN`. Graph-level tasks currently support the discrete sheaf models and their polynomial variants.

### Polynomial filters: `--polynomial_type`

| Family | Value | Additional parameters |
|---|---|---|
| Chebyshev, types I–IV | `ChebyshevType1`, `ChebyshevType2`, `ChebyshevType3`, `ChebyshevType4` | `Chebyshev` aliases type I |
| Chebyshev interpolation | `ChebyshevInterpolation` | Interpolation parameterization |
| Legendre | `Legendre` | — |
| Gegenbauer | `Gegenbauer` | `--gegenbauer_lambda > 0` |
| Jacobi | `Jacobi` | `--jacobi_alpha > -1`, `--jacobi_beta > -1` |

`--poly_layers_K` sets the polynomial degree. Use it in new commands; `--chebyshev_layers_K` is a legacy option. `--lambda_max_choice analytic` uses the model's spectral bound, while `iterative` estimates the largest eigenvalue with power iteration.

### Main hyperparameters

| Flag | Default | Meaning |
|---|---|---|
| `--d`, `--hidden_channels` | `2`, `20` | Stalk dimension and channels per stalk |
| `--layers`, `--poly_layers_K` | `2`, `3` | Diffusion layers and polynomial degree |
| `--polynomial_type` | `ChebyshevType1` | Polynomial basis |
| `--input_dropout`, `--dropout` | `0`, `0` | Input and hidden dropout |
| `--lr`, `--weight_decay` | `0.01`, `0.0005` | Adam learning rate and weight decay |
| `--sheaf_decay` | Weight decay value | Separate decay for sheaf parameters |
| `--epochs`, `--early_stopping` | `1500`, `200` | Training limit and patience |
| `--stop_strategy` | `loss` | Validation-based selection: `loss` or `acc` |
| `--seed`, `--folds` | `43`, `10` | Random seed and number of data splits |
| `--normalised`, `--deg_normalised` | `true`, `false` | Laplacian normalization |
| `--orth` | `householder` | Orthogonal map: `householder`, `cayley`, `matrix_exp`, `euler` |
| `--pooling` | `mean` | Graph readout: `mean`, `max`, `add`, `attention`, `late_token` |
| `--batch_size`, `--eval_batch_size` | `16`, `32` | Graph-task batch sizes |

Continuous-time runs also need an integration method, for example `--int_method rk4 --step_size 0.1 --max_t 1.0`. Add `--resource_analysis` for runtime and memory logging; optional profiling packages are described in the [experiment guide](docs/experiments.md).

## Datasets

Select datasets with `--dataset`. Loaders and split handling are implemented in [`utils/heterophilic.py`](utils/heterophilic.py).

| Group | Dataset names | Task / metric |
|---|---|---|
| WebKB | `texas`, `wisconsin`, `cornell` | Node classification / accuracy |
| Citation networks | `cora`, `citeseer`, `pubmed`, `ogbn-arxiv` | Node classification / accuracy |
| Wikipedia and Actor | `chameleon`, `squirrel`, `chameleon_filtered`, `squirrel_filtered`, `film` (alias `actor`), `wiki_cs` | Node classification / accuracy |
| Heterophilous benchmarks | `roman_empire`, `amazon_ratings` | Node classification / accuracy |
| Binary benchmarks | `minesweeper`, `tolokers`, `questions` | Node classification / ROC AUC |
| Large graphs | `arxiv_year`, `snap_patents` | Node classification / accuracy |
| City networks | `paris`, `shanghai`, `la`, `london` | Node classification / accuracy |
| LRGB | `peptides_func`, `peptides_struct` | Graph prediction / AP or MAE |
| Synthetic | `synthetic_exp`, `barbell` | Node classification / accuracy; batched node regression / MSE |

Loaders download supported benchmarks into `datasets/` as needed. City networks use PyG's loader when available, with a fallback to local `.pt`, `.pth`, `.npz`, or dataset folders under `datasets/city_networks/`. Fixed splits in `splits/` are retained for reproducibility. The `texas_622`, `wisconsin_622`, `cornell_622`, and `film_622` aliases use random 60/20/20 splits.

## Experiments and sweeps

The YAML files are experiment configurations, not a guarantee of the paper's best settings. Inspect each file's `model`, dataset, polynomial family, and selection metric before launching; for example, `texas_sweep.yaml` currently sweeps spectral baselines. See the [experiment guide](docs/experiments.md) for PolyNSD sweeps, ablations, spectral plots, and long-range benchmarks.

```bash
wandb login
export WANDB_ENTITY=your-account
export WANDB_PROJECT=PolyNSD
wandb sweep --entity "$WANDB_ENTITY" --project "$WANDB_PROJECT" exp/scripts/sweeps/texas_sweep.yaml

# Use the complete path printed by wandb sweep:
wandb agent ENTITY/PROJECT/SWEEP_ID

# One agent per selected GPU (or CUDA_DEVICES=cpu for one CPU agent):
CUDA_DEVICES=0,1 bash run_sweeps.sh ENTITY/PROJECT/SWEEP_ID

# SLURM: activate the environment first, then supply your cluster settings.
mkdir -p logs
sbatch --account=YOUR_ACCOUNT --partition=YOUR_PARTITION \
  exp/scripts/sweeps/run_sweep.sh ENTITY/PROJECT/SWEEP_ID
```

Node runs report aggregate validation and test metrics across the requested folds; graph tasks use their official splits. The runner's `--seed` default is 43. W&B run files are stored under `wandb/`; figure scripts write to their configured output directories.

## Layout

```text
exp/
├── run.py                       Node and graph experiment runner
├── parser.py                    Shared command-line configuration
├── run_polynsd_vs_nsd.py         Comparison and map-learning ablations
└── scripts/                     Dataset launchers and W&B sweep definitions
models/
├── disc_models.py               Discrete sheaf models and spectral GNN baselines
├── cont_models.py               Continuous-time sheaf models
├── polynomial_sheaf_base.py     Polynomial bases and spectral scaling
├── laplacian_builders.py        Sheaf Laplacian construction
└── tests_and_experiments/       Model tests, spectral and CityNetwork benchmarks
graph_classification/            Graph classifiers and pooling
lib/                             Laplacian utilities and tests
utils/                           Data loaders, linear algebra, resource monitoring
datasets/                        Benchmark data and local caches
splits/                          Fixed train/validation/test splits
visualizations/                  Analysis scripts, result CSVs, and figures
tests/                           Lightweight CLI regression tests
docs/                            Experiment guide
assets/                          Paper Figure 1 and research reference material
```

## Citation

```bibtex
@article{borgi2026polynsd,
  title   = {Polynomial Neural Sheaf Diffusion: A Spectral Filtering Approach on Cellular Sheaves},
  author  = {Alessio Borgi and Fabrizio Silvestri and Pietro Li\`{o}},
  journal = {Transactions on Machine Learning Research},
  year    = {2026},
  note    = {Forthcoming},
  url     = {https://openreview.net/forum?id=3pG3toq8vI}
}
```

Builds on [Neural Sheaf Diffusion](https://github.com/twitter-research/neural-sheaf-diffusion) (Bodnar et al., 2022). Thanks to Leo-Minh Kustermann for his help cleaning the code.

## License

See [LICENSE](LICENSE) for the repository's CC0 1.0 terms. Source files adapted from Neural Sheaf Diffusion retain their original copyright and Apache-2.0 notices.
