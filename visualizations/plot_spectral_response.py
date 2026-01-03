#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
    Train a (Polynomial) Neural Sheaf Diffusion model for a single run and plot the
    learned spectral response curve m(lambda).

    What the plot here will show:
    -------------------
    For (sheaf) Laplacian eigenpairs L u = lambda u, any polynomial filter p(L) acts as:
        p(L) u = p(lambda) u

    PolynomialSheafDiffusion implements a polynomial spectral filter over a rescaled eigenvalue variable xi in [-1, 1]: 
        xi(lambda) = 2*lambda/lambda_max - 1

    So the polynomial part has a scalar frequency response p(xi(lambda)). 

    Many of your models also add a "high-pass reinjection" skip with parameter hp_alpha. In our implementation, the HP term mixes the previous state x0 and the current
    state via (I - L/lambda_max). If you linearize a single step (or take x0 ≈ x for interpretability), the HP term contributes roughly:
        hp_alpha * (1 - lambda/lambda_max)

    Therefore this script visualizes:
        p(xi(lambda))                 (polynomial filter shape)
        hp_alpha*(1-lambda/lambda_max) (HP correction shape, approximate)
        m(lambda) = p + HP            (combined curve, approximate)

    Usage:
    ------------------------
    Example (Chameleon, discrete general polynomial model):

    
        python ./visualizations/plot_spectral_response.py \
            --dataset chameleon \
            --model GeneralSheafPolynomial \
            --polynomial_type ChebyshevType1 \
            --chebyshev_layers_K 3 \
            --out_png ./visualizations/figures/spectral_response.png \
            --d 3 \
            --layers 3 \
            --hidden_channels 20 \
            --left_weights True \
            --right_weights True \
            --lr 0.02 \
            --maps_lr 0.005 \
            --input_dropout 0.0 \
            --dropout 0.7 \
            --use_act True \
            --normalised True \
            --deg_normalised False \
            --sparse_learner True \
            --lambda_max_choice analytic \
            --early_stopping 200 \
            --weight_decay 0.005 \
            --folds 10 \
            --epochs 200 \
            --cuda 0 \
            

"""
import os
import sys
import pathlib
import random
import argparse
import numpy as np
import torch
import torch.nn.functional as F
import matplotlib.pyplot as plt

# Ensure repo root is on sys.path when running from the visualizations/ folder
REPO_ROOT = pathlib.Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

# --- Try to use your repo's parser / utilities; fallback to minimal args if unavailable.
USING_REPO = True
try:
    from exp.parser import get_parser
    from utils.heterophilic import get_dataset, get_fixed_splits
    from models.disc_models import (
        DiscreteDiagSheafDiffusionPolynomial,
        DiscreteBundleSheafDiffusionPolynomial,
        DiscreteGeneralSheafDiffusionPolynomial,
    )
except Exception as e:
    USING_REPO = False
    _IMPORT_ERR = e


# ----------------------------- polynomial bases on [-1,1] -----------------------------
def chebyshev_T(x, K):
    T0 = torch.ones_like(x)
    if K == 0:
        return [T0]
    T1 = x
    Ts = [T0, T1]
    for _ in range(1, K):
        Ts.append(2 * x * Ts[-1] - Ts[-2])
    return Ts

def chebyshev_U(x, K):
    U0 = torch.ones_like(x)
    if K == 0:
        return [U0]
    U1 = 2 * x
    Us = [U0, U1]
    for _ in range(1, K):
        Us.append(2 * x * Us[-1] - Us[-2])
    return Us

def chebyshev_V(x, K):
    V0 = torch.ones_like(x)
    if K == 0:
        return [V0]
    V1 = 2 * x - 1
    Vs = [V0, V1]
    for _ in range(1, K):
        Vs.append(2 * x * Vs[-1] - Vs[-2])
    return Vs

def chebyshev_W(x, K):
    W0 = torch.ones_like(x)
    if K == 0:
        return [W0]
    W1 = 2 * x + 1
    Ws = [W0, W1]
    for _ in range(1, K):
        Ws.append(2 * x * Ws[-1] - Ws[-2])
    return Ws

def legendre_P(x, K):
    P0 = torch.ones_like(x)
    if K == 0:
        return [P0]
    P1 = x
    Ps = [P0, P1]
    for n in range(1, K):
        # (n+1)P_{n+1} = (2n+1)x P_n - n P_{n-1}
        Ps.append(((2*n + 1) * x * Ps[-1] - n * Ps[-2]) / (n + 1))
    return Ps

def gegenbauer_C(x, K, lam):
    # lam > 0
    C0 = torch.ones_like(x)
    if K == 0:
        return [C0]
    C1 = 2 * lam * x
    Cs = [C0, C1]
    for n in range(2, K + 1):
        # n C_n = 2 (n+lam-1) x C_{n-1} - (n+2lam-2) C_{n-2}
        Cs.append((2*(n+lam-1)*x*Cs[-1] - (n+2*lam-2)*Cs[-2]) / n)
    return Cs

def jacobi_P(x, K, alpha, beta):
    # alpha, beta > -1
    P0 = torch.ones_like(x)
    if K == 0:
        return [P0]
    P1 = 0.5 * ((2 + alpha + beta) * x + (alpha - beta))
    Ps = [P0, P1]
    for n in range(1, K):
        # Recurrence: P_{n+1} = ((B + C x) P_n - D P_{n-1}) / A
        nn = float(n)
        A = 2*(nn+1)*(nn+alpha+beta+1)*(2*nn+alpha+beta)
        B = (2*nn+alpha+beta+1)*(alpha**2 - beta**2)
        C = (2*nn+alpha+beta)*(2*nn+alpha+beta+1)*(2*nn+alpha+beta+2)
        D = 2*(nn+alpha)*(nn+beta)*(2*nn+alpha+beta+2)
        Ps.append(((B + C * x) * Ps[-1] - D * Ps[-2]) / A)
    return Ps

def eval_basis(polynomial_type, x, K, gegenbauer_lambda=1.0, jacobi_alpha=0.0, jacobi_beta=0.0):
    pt = (polynomial_type or "ChebyshevType1").lower()
    if pt in ("chebyshev", "chebyshevtype1", "chebyshev_type1", "t1"):
        return chebyshev_T(x, K)
    if pt in ("chebyshevtype2", "chebyshev_type2", "t2", "u"):
        return chebyshev_U(x, K)
    if pt in ("chebyshevtype3", "chebyshev_type3", "t3", "v"):
        return chebyshev_V(x, K)
    if pt in ("chebyshevtype4", "chebyshev_type4", "t4", "w"):
        return chebyshev_W(x, K)
    if pt in ("legendre",):
        return legendre_P(x, K)
    if pt in ("gegenbauer",):
        return gegenbauer_C(x, K, float(gegenbauer_lambda))
    if pt in ("jacobi",):
        return jacobi_P(x, K, float(jacobi_alpha), float(jacobi_beta))
    raise ValueError(f"Unknown polynomial_type={polynomial_type}")


# ----------------------------- plotting the response -----------------------------
@torch.no_grad()
def compute_response_curve(model, num_points=400, device="cpu"):
    # lambda grid
    lam_max = float(getattr(model, "lambda_max", 2.0))
    lam = torch.linspace(0.0, lam_max, steps=int(num_points), device=device)
    xi = 2.0 * lam / lam_max - 1.0  # map to [-1, 1]

    # Pick polynomial config
    polynomial_type = getattr(model, "polynomial_type", None)

    # K: prefer model.K if present
    K = int(getattr(model, "K", 15))

    # Mixture weights: prefer poly_logits (softmax); otherwise try poly_coeffs; else fallback to uniform
    if hasattr(model, "poly_logits"):
        alpha = torch.softmax(model.poly_logits.detach(), dim=0)
        K = int(alpha.numel() - 1)  # align with parameters
    elif hasattr(model, "poly_coeffs"):
        alpha = model.poly_coeffs.detach()
        K = int(alpha.numel() - 1)
    else:
        alpha = torch.ones(K + 1, device=device) / float(K + 1)

    # Extra params
    gc_lambda = float(getattr(model, "gc_lambda", getattr(model, "gegenbauer_lambda", 1.0)))
    jac_a = float(getattr(model, "jac_alpha", getattr(model, "jacobi_alpha", 0.0)))
    jac_b = float(getattr(model, "jac_beta", getattr(model, "jacobi_beta", 0.0)))

    # Evaluate basis
    basis = eval_basis(polynomial_type, xi, K, gegenbauer_lambda=gc_lambda, jacobi_alpha=jac_a, jacobi_beta=jac_b)

    # Polynomial response
    p = torch.zeros_like(xi)
    for k in range(K + 1):
        p = p + alpha[k] * basis[k]

    # HP correction (approximate)
    if hasattr(model, "hp_alpha"):
        hp_alpha = float(model.hp_alpha.detach().cpu().item())
    else:
        hp_alpha = 0.0
    hp = hp_alpha * (1.0 - lam / lam_max)

    m = p + hp

    info = dict(
        lambda_max=lam_max,
        K=K,
        polynomial_type=polynomial_type,
        hp_alpha=hp_alpha,
        alpha=alpha.detach().cpu().numpy().tolist(),
        gc_lambda=gc_lambda,
        jacobi_alpha=jac_a,
        jacobi_beta=jac_b,
    )

    return lam.detach().cpu(), m.detach().cpu(), p.detach().cpu(), hp.detach().cpu(), info


def plot_and_save(lam, m, p, hp, out_png, info):
    plt.figure()
    plt.plot(lam.numpy(), m.numpy(), label="m(lambda) = polynomial + HP (approx.)")
    plt.plot(lam.numpy(), p.numpy(), label="polynomial part p(xi(lambda))")
    plt.plot(lam.numpy(), hp.numpy(), label="HP part hp_alpha*(1-lambda/lambda_max) (approx.)")
    plt.xlabel("Laplacian eigenvalue lambda")
    plt.ylabel("gain / multiplier")
    title = (
        f"Spectral response (type={info.get('polynomial_type')}, "
        f"K={info.get('K')}, lambda_max={info.get('lambda_max'):.3g}, "
        f"hp_alpha={info.get('hp_alpha'):.3g})"
    )
    plt.title(title)
    plt.legend()
    plt.tight_layout()
    plt.savefig(out_png, dpi=200)
    plt.close()


# ----------------------------- training utils -----------------------------
def train_one_epoch(model, optimizer, data):
    model.train()
    optimizer.zero_grad()
    out = model(data.x)[data.train_mask]
    loss = F.nll_loss(out, data.y[data.train_mask])
    loss.backward()
    optimizer.step()
    return float(loss.detach().cpu().item())

@torch.no_grad()
def eval_acc(model, data, mask):
    model.eval()
    logits = model(data.x)
    pred = logits[mask].max(1)[1]
    acc = pred.eq(data.y[mask]).sum().item() / mask.sum().item()
    return float(acc)


def main():
    if not USING_REPO:
        raise RuntimeError(
            "Could not import your repo modules. Run this script from within your repo.\n"
            f"Import error was: {_IMPORT_ERR}"
        )

    # Let your repo parser handle core args (dataset/model/epochs/lr/etc.).
    repo_parser = get_parser()
    repo_args, _ = repo_parser.parse_known_args()

    # Additional plotting args (kept minimal to avoid conflicts)
    extra = argparse.ArgumentParser()
    extra.add_argument("--out_png", type=str, default="spectral_response.png")
    extra.add_argument("--num_points", type=int, default=400)
    extra.add_argument("--single_fold", type=int, default=0)
    extra.add_argument("--no_train", action="store_true", help="Skip training; just plot initial curve.")
    extra.add_argument("--quiet", action="store_true")
    extra_args, _ = extra.parse_known_args()

    # Reproducibility
    seed = int(getattr(repo_args, "seed", 0))
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    np.random.seed(seed)
    random.seed(seed)

    device = torch.device(f"cuda:{repo_args.cuda}" if torch.cuda.is_available() else "cpu")

    # Dataset
    dataset = get_dataset(repo_args.dataset)
    data = dataset[0]
    data = get_fixed_splits(data, repo_args.dataset, int(extra_args.single_fold))
    data = data.to(device)

    # Model routing (discrete polynomial models)
    if repo_args.model in ("DiagSheafPolynomial", "DiscreteDiagSheafDiffusionPolynomial"):
        model_cls = DiscreteDiagSheafDiffusionPolynomial
    elif repo_args.model in ("BundleSheafPolynomial", "DiscreteBundleSheafDiffusionPolynomial"):
        model_cls = DiscreteBundleSheafDiffusionPolynomial
    elif repo_args.model in ("GeneralSheafPolynomial", "DiscreteGeneralSheafDiffusionPolynomial"):
        model_cls = DiscreteGeneralSheafDiffusionPolynomial
    else:
        raise ValueError(
            f"Unsupported model for this example: {repo_args.model}\n"
            "Use one of: DiagSheafPolynomial, BundleSheafPolynomial, GeneralSheafPolynomial"
        )

    # Model expects a dict-like args (similar to wandb.config in your run.py).
    args_dict = vars(repo_args)
    # Fill inferred dims (as your run.py does)
    args_dict["graph_size"] = int(data.x.size(0))
    args_dict["input_dim"] = int(data.x.size(1))
    try:
        args_dict["output_dim"] = int(dataset.num_classes)
    except Exception:
        args_dict["output_dim"] = int(torch.unique(data.y).numel())
    args_dict["device"] = device

    model = model_cls(data.edge_index, args_dict).to(device)

    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=float(getattr(repo_args, "lr", 0.01)),
        weight_decay=float(getattr(repo_args, "weight_decay", 0.0)),
    )

    if not extra_args.no_train:
        epochs = int(getattr(repo_args, "epochs", 200))
        for ep in range(epochs):
            loss = train_one_epoch(model, optimizer, data)
            if (ep % 20 == 0 or ep == epochs - 1) and (not extra_args.quiet):
                tr = eval_acc(model, data, data.train_mask)
                va = eval_acc(model, data, data.val_mask)
                te = eval_acc(model, data, data.test_mask)
                print(f"epoch {ep:04d} | loss {loss:.4f} | acc train/val/test {tr:.3f}/{va:.3f}/{te:.3f}")

    # Compute + plot
    lam, m, p, hp, info = compute_response_curve(model, num_points=extra_args.num_points, device=device)
    plot_and_save(lam, m, p, hp, extra_args.out_png, info)

    print("\nSaved spectral response plot to:", extra_args.out_png)
    print("polynomial_type:", info.get("polynomial_type"))
    print("K:", info.get("K"), "lambda_max:", info.get("lambda_max"), "hp_alpha:", info.get("hp_alpha"))
    if "alpha" in info:
        head = info["alpha"][: min(10, len(info["alpha"])) ]
        print("alpha (mixture weights) head:", head)


if __name__ == "__main__":
    main()
