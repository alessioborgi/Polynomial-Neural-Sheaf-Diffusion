# Polynomial Sheaf Diffusion (PolySD)

### Copyright © 2025 Alessio Borgi, Fabrizio Silvestri, Pietro Liò


**Polynomial Sheaf Diffusion (PolySD)** is an optimisation of **Neural Sheaf Diffusion**, obtained by replacing fixed spectral filters with **orthogonal-polynomial spectral filters**. This lets you shape diffusion dynamics with families like **Chebyshev (Types I–IV), Legendre, Gegenbauer, and Jacobi**, on both **discrete** and **ODE (continuous-time)** sheaf diffusion variants, and across **Diagonal / Bundle / General** sheaf maps.

This optimisation allows to reach new **state-of-the-art accuracy performances** in **both Homophilic** and **Heterophilic Benchmarks**, and using way **less number of parameters** with higher performances with respect to Neural Sheaf Diffusion, even with NSD having more layers or hidden channels.

<p align="center">
  <img width="605" height="952" alt="Screenshot 2025-11-04 at 22 39 36" src="https://github.com/user-attachments/assets/d9f3d7cb-adc4-477b-b144-fbeef52fe300" />
</p>

---

## Table of Contents

- [1. Highlights](#highlights)
- [2. Installation](#installation)
- [3. Quick Start](#quick-start)
- [4. Project Layout](#project-layout)
- [5. Model Families](#model-families)
- [6. Polynomial Filters](#polynomial-filters)
- [7. Configuration (YAML) and CLI](#configuration-yaml-and-cli)
- [8. Hyperparameter Sweeps with W&B](#hyperparameter-sweeps-with-wb)
- [9. Datasets](#datasets)
- [10. Reproducibility & Tips](#reproducibility--tips)
- [11. Troubleshooting](#troubleshooting)
- [12. Citing](#citing)
- [13. License](#license)

---

## 1. Highlights

- **Polynomial Spectral Filters**: Chebyshev Types I–IV, Legendre, Gegenbauer, Jacobi.
- **Discrete & ODE (Continuous-time)** versions of Sheaf Diffusion.
- **Three Sheaf-map Regimes**: Diagonal, Bundle, General.
- **Heterophily-Ready**: Plug-and-play on benchmarks like **Texas**.
- **W&B Sweeps**: Reproducible experiment management.
- **Unit Tests**: Quick sanity checks (`pytest -v .`).

---

## 2. Installation

We used `CUDA 10.2`. Create and activate the environment:

```bash
conda env create --file=environment_gpu.yaml
conda activate nsd
```

- To use a different CUDA version, edit `environment_gpu.yaml`.
- For **CPU-only**, use `environment_cpu.yaml` instead.

Validate your setup:

```bash
pytest -v .
```

---

## 3. Quick Start

### Local run (without W&B)

Disable W&B once:

```bash
wandb disabled
```

Run the provided **Texas** example:

```bash
sh ./exp/scripts/run_texas.sh
```

### With W&B (recommended)

1) Log in:

```bash
wandb online
wandb login
```

2) Run the example (Texas):

```bash
export ENTITY=<WANDB_ACCOUNT_ID>
sh ./exp/scripts/run_texas.sh
```

> Additional dataset scripts live in `exp/scripts/`.

---

## 4. Project Layout

```
exp/
  run.py                     # Entry point for single runs
  scripts/
    run_texas.sh             # Example run script
    sweeps/                  # W&B sweep YAMLs

models/
  disc_models.py             # Discrete *Polynomial* sheaf diffusion models
  cont_models.py             # ODE (continuous) *Polynomial* sheaf diffusion models

utils/
  ...                        # Datasets, logging, transforms, helpers, etc.
```

---

## 5. Model Families

Use the `--model` flag (or the `parameters.model.value` in sweeps) to select a variant.

**Discrete (layered):**
- `DiagSheafPolynomial` – Diagonal sheaf maps (fastest).
- `BundleSheafPolynomial` – Block-structured (edge bundle) transports.
- `GeneralSheafPolynomial` – Full general transports (most expressive).

**Continuous-time (ODE):**
- `DiagSheafODEPolynomial`  
- `BundleSheafODEPolynomial`  
- `GeneralSheafODEPolynomial`

> Baselines (NSD): `DiagSheaf`, `BundleSheaf`, `GeneralSheaf`, and their `*ODE` counterparts (non-polynomial).

---

## 6. Polynomial Filters

PolySD applies a polynomial filter of degree `K` to a rescaled Laplacian operator. Indeed, every Polynomial Shead Diffusion layer, gets in input the sheaf laplacian (in its normalised or non normalised version), together with `lambda-max`, which is the upper bound of the spectrum. Its value depends on the typology of sheaf laplacian:
- If `sheaf-laplacian=normalised`: The lambda max is set as:  `lambda-max = 2`, since the sepctrum is bounded in `[0,2]`.
- If `sheaf-laplacian=unnormalised`: The lambda max gets the value depending on the choice we we here: 
    - `lambda_max_choice=analytic` Uses a known bound (e.g., **2** for normalized Laplacians) or closed-form where available. It is based on the Gershgorin's Theorem. 
    - `lambda_max_choice=iterative` Estimates \(\lambda_{\max}\) via power iteration, being a safer solution for **non-standard / sheaf Laplacians**.

**Supported Orthogonal Families**

| `polynomial_type`  | Symbol                   | Interval | Constraints                         |
|--------------------|--------------------------|----------|-------------------------------------|
| `ChebyshevType1`   | \(T_k\)                  | \([-1,1]\) | –                                   |
| `ChebyshevType2`   | \(U_k\)                  | \([-1,1]\) | –                                   |
| `ChebyshevType3`   | \(V_k\)                  | \([-1,1]\) | –                                   |
| `ChebyshevType4`   | \(W_k\)                  | \([-1,1]\) | –                                   |
| `Legendre`         | \(P_k\)                  | \([-1,1]\) | –                                   |
| `Gegenbauer`       | \(C_k^{(\lambda)}\)      | \([-1,1]\) | `gegenbauer_lambda > 0`             |
| `Jacobi`           | \(P_k^{(\alpha,\beta)}\) | \([-1,1]\) | `jacobi_alpha > -1`, `jacobi_beta > -1` |

**Practical Tips**
- Begin with `K ∈ {4, 8, 12}`; higher `K` increases capacity **and** cost.
- Prefer `iterative` lambda for **General** sheaf Laplacians or custom operators.
- Gegenbauer/Jacobi add response-shape control — scan a few values (e.g., λ ∈ {0.5, 1.0, 1.5}).
- In `homophilic settings` prefer `smaller K`, while for `heterophilic settings` prefer `larger K`. 

---

## 7: Configuration (YAML) and CLI

The YAML configurations are already set and are **sweep-friendly**. The part that concerns the Polynomial Filters is shown here. Remember to comment/uncomment the gagenbauer and jacobi parameters when using their family.  

```yaml
name: texas
program: exp/run.py
method: random

metric:
  name: val_acc
  goal: maximize

parameters:
  dataset:
    value: texas
  model:
    value: GeneralSheafODEPolynomial     # Options:
                                         # [DiagSheaf, BundleSheaf, GeneralSheaf,
                                         #  DiagSheafPolynomial, BundleSheafPolynomial, GeneralSheafPolynomial,
                                         #  DiagSheafODE, BundleSheafODE, GeneralSheafODE,
                                         #  DiagSheafODEPolynomial, BundleSheafODEPolynomial, GeneralSheafODEPolynomial]

  ########## POLYNOMIAL-ONLY PARAMETERS ####################################
  polynomial_type:
    value: ChebyshevType1                # [ChebyshevType1, ChebyshevType2, ChebyshevType3,
                                         #  ChebyshevType4, Legendre, Gegenbauer, Jacobi]

  lambda_max_choice:
    value: analytic                      # ["iterative", "analytic"]

  poly_layers_K:                         # Filter degree
    distribution: categorical
    values: [2, 3, 4, 5, 8, 12, 16]

  # Enable these when using the respective families:
  # gegenbauer_lambda:                    # Must be > 0
  #   distribution: categorical
  #   values: [0.5, 1.0, 1.5]
  # jacobi_alpha:                         # Must be > -1
  #   distribution: categorical
  #   values: [-0.5, 0.0, 0.5, 1.0]
  # jacobi_beta:                          # Must be > -1
  #   distribution: categorical
  #   values: [-0.5, 0.0, 0.5, 1.0]
```

### CLI one-liners

**Discrete, General sheaf, Legendre K=8 on Texas**
```bash
python exp/run.py \
  --dataset texas \
  --model GeneralSheafPolynomial \
  --polynomial_type Legendre \
  --poly_layers_K 8 \
  --lambda_max_choice analytic
```

**ODE (continuous), General sheaf, Chebyshev Type I K=12 on Texas**
```bash
python exp/run.py \
  --dataset texas \
  --model GeneralSheafODEPolynomial \
  --polynomial_type ChebyshevType1 \
  --poly_layers_K 12 \
  --lambda_max_choice analytic
```

**Gegenbauer (λ=1.0)**
```bash
python exp/run.py \
  --dataset texas \
  --model DiagSheafPolynomial \
  --polynomial_type Gegenbauer \
  --gegenbauer_lambda 1.0 \
  --poly_layers_K 8 \
  --lambda_max_choice iterative
```

**Jacobi (α=0.0, β=0.5)**
```bash
python exp/run.py \
  --dataset texas \
  --model BundleSheafPolynomial \
  --polynomial_type Jacobi \
  --jacobi_alpha 0.0 \
  --jacobi_beta 0.5 \
  --poly_layers_K 8 \
  --lambda_max_choice iterative
```

---

## 8: Hyperparameter Sweeps with W&B

**Create a sweep** (example project name `PolySD_Texas`):

```bash
export ENTITY=<WANDB_ACCOUNT_ID>
wandb sweep --project PolySD_Texas exp/scripts/sweeps/texas_sweep.yaml
```

**Run on a single GPU:**

```bash
wandb agent <ENTITY>/<PROJECT>/<SWEEP_ID>
```

**Run on multiple GPUs:**

```bash
sh run_sweeps.sh <SWEEP_ID>
```

> **Note:** If W&B warns about `log_uniform` using `min/max`, switch to `log_uniform_values` in your YAML to specify limit values directly.

---

## 9: Datasets

- Common heterophily datasets (e.g., **Texas**) are prepared by the scripts under `exp/scripts/`.
- To generate synthetic data:

```bash
python exp/run.py --dataset synthetic_exp  [other flags...]
```

---

## 10: Reproducibility & Tips

- **λmax choice:**
  - Normalized Laplacians often allow `analytic` (upper bound ≈ **2**).
  - For **sheaf Laplacians** or non-standard operators, prefer `iterative`.
- **Filter degree \(K\):** Start with `K ≤ 12` for stability; increase if beneficial.
- **Fixed splits & seeds:** Use consistent seeds and dataset splits when comparing different polynomial families.
- **Monitoring:** Track train/val/test metrics and, if available, per-layer norms/energies for debugging oversmoothing or underfitting.

---

## 11: Troubleshooting

- **W&B Sweep warning** about `log_uniform`: replace `min/max` + `log_uniform` with `log_uniform_values`.
- **CUDA OOM**: lower batch size, reduce `K`, or switch to Diagonal/Bundle variants.
- **Divergence/Instability**: use `iterative` lambda, lower LR, or reduce `K`.
- **Slow training**: start from `DiagSheafPolynomial`, cache splits, and profile data loaders.

---

## 12: Citing
For citing the **Polynomial Sheaf Diffusion** paper:

```
@misc{polysd2025,
  title={Polynomial Sheaf Diffusion},
  author={Alessio Borgi and collaborators},
  year={2025},
  note={Code: https://github.com/<user>/Polynomial-Sheaf-Diffusion}
}
```

This repository is based in part on the **Neural Sheaf Diffusion** paper:

```
@inproceedings{bodnar2022neural,
  title={Neural Sheaf Diffusion: A Topological Perspective on Heterophily and Oversmoothing in {GNN}s},
  author={Cristian Bodnar and Francesco Di Giovanni and Benjamin Paul Chamberlain and Pietro Li{\`o} and Michael M. Bronstein},
  booktitle={Advances in Neural Information Processing Systems},
  year={2022},
  url={https://openreview.net/forum?id=vbPsD-BhOZ}
}
```

---

## License

See `LICENSE` for details.



























## Getting started

We used `CUDA 10.2` for this project. To set up the environment, run the following command:

```bash
conda env create --file=environment_gpu.yaml
conda activate nsd
```
For using another `CUDA` version, modify the version specified inside `environment_gpu.yaml`. If you like to run 
the code in a CPU-only environment, then use `environment_cpu`. 

To make sure that everything is set up correctly, you can run all the tests using:
```bash
pytest -v .
```

## Running experiments

To run the experiments without a Weights & Biases (wandb) account, first disable `wandb` by running `wandb disabled`. 
Then, for instance, to run the training procedure on `texas`, simply run the example script provided:
```commandline
sh ./exp/scripts/run_texas.sh
```

To run the experiments using `wandb`, first create a [Weights & Biases account](https://wandb.ai/site). Then run the following
commands to log in and follow the displayed instructions:
```bash
wandb online
wandb login
```
Then, you can run the example training procedure on `texas` via:
```bash
export ENTITY=<WANDB_ACCOUNT_ID>
sh ./exp/scripts/run_texas.sh
```
Scripts for the other heterophilic datasets are also provided in `exp/scripts`. 

### Hyperparameter Sweeps

To run a hyperparameter sweep, you will need a `wandb` account. Once you have an account, you can run an example
sweep as follows:
```bash
export ENTITY=<WANDB_ACCOUNT_ID>
wandb sweep --project sheaf config/orth_webkb_sweep.yaml
```
like, for example: 
```
wandb sweep --project ChebyshevSheafs exp/scripts/sweeps/texas_sweep.yaml
```
This will set up the sweep for a discrete bundle model on the WebKB datasets 
as described in the yaml config at `config/orth_webkb_sweep.yaml`.

To run the sweep on a single GPU, simply run the command displayed on screen after running the sweep command above. Like, for example, 
```
wandb agent adavit/ChebyshevSheafs/6yzx7gxe
```
If you like to run the sweep on multiple GPUs, then run the following command by typing in the `SWEEP_ID` received above.
```bash
sh run_sweeps.sh <SWEEP_ID>
```
### Datasets

All the necessary datasets are already downloaded in the repo. For the synthetic data to be generated you must run run.py with the option --dataset=synthetic_exp.

## Credits

For attribution in academic contexts, please use this bibtex entry for the original work:
```
@inproceedings{
 bodnar2022neural,
 title={Neural Sheaf Diffusion: A Topological Perspective on Heterophily and Oversmoothing in {GNN}s},
 author={Cristian Bodnar and Francesco Di Giovanni and Benjamin Paul Chamberlain and Pietro Li{\`o} and Michael M. Bronstein},
 booktitle={Advances in Neural Information Processing Systems},
 editor={Alice H. Oh and Alekh Agarwal and Danielle Belgrave and Kyunghyun Cho},
 year={2022},
 url={https://openreview.net/forum?id=vbPsD-BhOZ}
}
```
and this one for the work done on dual and joint diffusion:
```
coming soon!
```
