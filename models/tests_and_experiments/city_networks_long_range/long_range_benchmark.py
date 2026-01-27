# -*- coding: utf-8 -*-
"""
City-Networks Influence-Weighted Receptive Field (R) Benchmark Runner
(NSD vs PolyNSD) on: paris, shanghai, la, london

Key paper-aligned choices:
- City-Networks naming uses "la" (alias "los_angeles" is accepted and mapped to "la").
- Influence probe defaults: max_hops=16, num_targets=10000, target_split="all".
- Logs both raw per-hop influence barT and normalized barT_norm = barT/(barT[0]+eps).
- Supports W&B sweep/agent mode: ONE run == ONE dataset+model+config.
- Supports local multi-run mode: loops over datasets/models/folds/base_seeds.

IMPORTANT:
- Getting paper-comparable R typically requires probing PRE-SOFTMAX logits.
  This file offers probe_output:
    - "auto" (try to fetch logits if model exposes them; else uses model(x))
    - "logits" (assume model(x) are logits)
    - "log_probs" (assume model(x) are log-probabilities)
"""

import os
import sys
import time
import json
import random
import argparse
from dataclasses import dataclass, asdict
from typing import Dict, Any, List, Tuple, Optional

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

# Ensure repo root is on PYTHONPATH when running this file from a subfolder (wandb agent does this).
REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", ".."))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

# ---- repo imports ----
from utils.heterophilic import get_dataset, get_fixed_splits

from models.disc_models import (
    DiscreteDiagSheafDiffusion,
    DiscreteBundleSheafDiffusion,
    DiscreteGeneralSheafDiffusion,
    DiscreteDiagSheafDiffusionPolynomial,
    DiscreteBundleSheafDiffusionPolynomial,
    DiscreteGeneralSheafDiffusionPolynomial,
)

from torch_geometric.utils import to_undirected, remove_self_loops
from torch_sparse import coalesce


# --------------------------
# Allowed datasets/models
# --------------------------
CITY_DATASETS = ["paris", "shanghai", "la", "london"]
DATASET_ALIASES = {"los_angeles": "la", "Los_Angeles": "la", "LA": "la"}

MODEL_TABLE = {
    # NSD
    "DiagSheaf": DiscreteDiagSheafDiffusion,
    "BundleSheaf": DiscreteBundleSheafDiffusion,
    "GeneralSheaf": DiscreteGeneralSheafDiffusion,
    # PolyNSD
    "DiagSheafPolynomial": DiscreteDiagSheafDiffusionPolynomial,
    "BundleSheafPolynomial": DiscreteBundleSheafDiffusionPolynomial,
    "GeneralSheafPolynomial": DiscreteGeneralSheafDiffusionPolynomial,
}
ALL_MODELS = list(MODEL_TABLE.keys())


# --------------------------
# Reproducibility
# --------------------------
def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def fold_seed(base_seed: int, fold: int) -> int:
    return int(base_seed + 1000 * int(fold))


# --------------------------
# Graph helpers
# --------------------------
def make_undirected_clean(edge_index: torch.Tensor, num_nodes: int) -> torch.Tensor:
    ei, _ = remove_self_loops(edge_index)
    ei = to_undirected(ei)
    ei, _ = coalesce(ei, None, num_nodes, num_nodes)
    return ei


def build_adj_list(edge_index: torch.Tensor, num_nodes: int) -> List[List[int]]:
    ei = edge_index.detach().cpu().numpy()
    src = ei[0].tolist()
    dst = ei[1].tolist()
    adj = [[] for _ in range(num_nodes)]
    for u, v in zip(src, dst):
        adj[u].append(v)
    for i in range(num_nodes):
        if adj[i]:
            # de-dup
            adj[i] = list(set(adj[i]))
    return adj


def bfs_dists(adj: List[List[int]], src: int, max_hops: int) -> np.ndarray:
    n = len(adj)
    dist = -np.ones(n, dtype=np.int32)
    dist[src] = 0
    q = [src]
    qi = 0
    while qi < len(q):
        u = q[qi]
        qi += 1
        du = dist[u]
        if du >= max_hops:
            continue
        for v in adj[u]:
            if dist[v] == -1:
                dist[v] = du + 1
                q.append(v)
    return dist


def canonical_dataset_name(name: str) -> str:
    name = str(name).strip()
    return DATASET_ALIASES.get(name, name)


def sample_targets(data, split: str, num_targets: int, seed: int) -> torch.Tensor:
    """
    split:
      - "train" / "val" / "test"  -> sample only from that mask
      - "all"                     -> sample uniformly over ALL nodes (paper-style)
    """
    split = str(split).lower()
    if split == "all":
        idx = np.arange(int(data.num_nodes), dtype=np.int64)
    else:
        if split == "train":
            mask = data.train_mask
        elif split == "val":
            mask = data.val_mask
        elif split == "test":
            mask = data.test_mask
        else:
            raise ValueError("target_split must be one of: train, val, test, all")
        idx = torch.where(mask)[0].detach().cpu().numpy().astype(np.int64)

    if idx.size == 0:
        return torch.empty((0,), dtype=torch.long)

    rng = np.random.default_rng(seed)
    rng.shuffle(idx)
    idx = idx[: min(idx.size, int(num_targets))]
    return torch.tensor(idx, dtype=torch.long)


def num_classes_from_y(y: torch.Tensor) -> int:
    return int(torch.unique(y).numel())


# --------------------------
# Probe output utilities (logits vs log_probs)
# --------------------------
def _looks_like_log_probs(z: torch.Tensor, tol: float = 1e-3) -> bool:
    """
    Heuristic: exp(z) sums to ~1 on average across nodes.
    """
    with torch.no_grad():
        p = z.detach().float().exp()
        s = p.sum(dim=-1).mean().item()
    return abs(s - 1.0) < tol


def forward_for_probe(model: nn.Module, x: torch.Tensor, mode: str = "auto") -> torch.Tensor:
    """
    Returns a tensor of shape [N, C] to differentiate.
    mode:
      - "auto": try to get logits if model exposes them; else return model(x)
      - "logits": assume model(x) are logits
      - "log_probs": assume model(x) are log-probs
    """
    mode = str(mode).lower()

    # Try common "logits" access patterns if auto.
    if mode == "auto":
        # (1) dedicated methods
        for attr in ["forward_logits", "logits", "get_logits"]:
            if hasattr(model, attr) and callable(getattr(model, attr)):
                try:
                    out = getattr(model, attr)(x)
                    if isinstance(out, torch.Tensor):
                        return out
                except Exception:
                    pass

        # (2) allow signature model(x, return_logits=True)
        try:
            out = model(x, return_logits=True)  # type: ignore
            if isinstance(out, torch.Tensor):
                return out
        except Exception:
            pass

        # fallback
        out = model(x)
        return out

    # Explicit modes
    return model(x)


# --------------------------
# Config
# --------------------------
@dataclass
class Config:
    # identity
    dataset: str = "paris"
    model: str = "DiagSheafPolynomial"
    base_seed: int = 0
    fold: int = 0
    device: str = "cuda:0"

    # training (optional)
    train: bool = True
    epochs: int = 300
    early_stopping: int = 50
    stop_strategy: str = "acc"  # acc | loss
    lr: float = 0.01
    weight_decay: float = 5e-4
    maps_lr: Optional[float] = None
    sheaf_decay: Optional[float] = None

    # model common hparams (must match your models expectations)
    d: int = 4
    layers: int = 6
    hidden_channels: int = 32
    dropout: float = 0.3
    linear: bool = False
    normalised: bool = True
    deg_normalised: bool = False
    use_epsilons: bool = True

    # PolyNSD hparams (used by Polynomial models)
    poly_layers_K: int = 16
    polynomial_type: str = "ChebyshevType1"
    lambda_max_choice: str = "analytic"

    # Influence probe (paper-style defaults)
    num_targets: int = 10000
    target_split: str = "all"  # train/val/test/all
    max_hops: int = 16
    probe_output: str = "auto"  # auto/logits/log_probs

    # Logging
    log_train_curves: bool = True
    log_probe_curve: bool = True


def cfg_from_sources(wb: Dict[str, Any], args) -> Config:
    # Read-only: do NOT update wandb.config in sweeps (locked).
    dataset = canonical_dataset_name(str(wb.get("dataset", args.dataset)))
    model = str(wb.get("model", args.model))

    if dataset not in CITY_DATASETS:
        raise ValueError(f"dataset must be one of {CITY_DATASETS} (alias los_angeles->la), got {dataset}")
    if model not in MODEL_TABLE:
        raise ValueError(f"model must be one of {ALL_MODELS}, got {model}")

    return Config(
        dataset=dataset,
        model=model,
        base_seed=int(wb.get("base_seed", getattr(args, "base_seed", getattr(args, "seed", 0)))),
        fold=int(wb.get("fold", args.fold)),
        device=str(wb.get("device", args.device)),

        train=bool(wb.get("train", args.train)),
        epochs=int(wb.get("epochs", args.epochs)),
        early_stopping=int(wb.get("early_stopping", args.early_stopping)),
        stop_strategy=str(wb.get("stop_strategy", args.stop_strategy)),
        lr=float(wb.get("lr", args.lr)),
        weight_decay=float(wb.get("weight_decay", args.weight_decay)),
        maps_lr=(None if wb.get("maps_lr", args.maps_lr) is None else float(wb.get("maps_lr", args.maps_lr))),
        sheaf_decay=(None if wb.get("sheaf_decay", args.sheaf_decay) is None else float(wb.get("sheaf_decay", args.sheaf_decay))),

        d=int(wb.get("d", args.d)),
        layers=int(wb.get("layers", args.layers)),
        hidden_channels=int(wb.get("hidden_channels", args.hidden_channels)),
        dropout=float(wb.get("dropout", args.dropout)),
        linear=bool(wb.get("linear", args.linear)),
        normalised=bool(wb.get("normalised", args.normalised)),
        deg_normalised=bool(wb.get("deg_normalised", args.deg_normalised)),
        use_epsilons=bool(wb.get("use_epsilons", args.use_epsilons)),

        poly_layers_K=int(wb.get("poly_layers_K", args.poly_layers_K)),
        polynomial_type=str(wb.get("polynomial_type", args.polynomial_type)),
        lambda_max_choice=str(wb.get("lambda_max_choice", args.lambda_max_choice)),

        num_targets=int(wb.get("num_targets", args.num_targets)),
        target_split=str(wb.get("target_split", args.target_split)),
        max_hops=int(wb.get("max_hops", args.max_hops)),
        probe_output=str(wb.get("probe_output", args.probe_output)),

        log_train_curves=bool(wb.get("log_train_curves", args.log_train_curves)),
        log_probe_curve=bool(wb.get("log_probe_curve", args.log_probe_curve)),
    )


def short_run_name(cfg: Config) -> str:
    poly = "PolyNSD" if "Polynomial" in cfg.model else "NSD"
    K = cfg.poly_layers_K if "Polynomial" in cfg.model else 1
    return f"{cfg.dataset}-{cfg.model}-{poly}-L{cfg.layers}-K{K}-d{cfg.d}-seed{cfg.base_seed}-fold{cfg.fold}"


# --------------------------
# Training
# --------------------------
def grouped_params_or_all(model: nn.Module):
    if hasattr(model, "grouped_parameters"):
        try:
            return model.grouped_parameters()
        except Exception:
            pass
    return [], list(model.parameters())


def fit_model(model: nn.Module, data, args_dict: Dict[str, Any], wandb_module=None, log_curves: bool = False):
    """
    Trains with NLLLoss (as in your current setup) and early stopping.
    Assumes model(data.x) returns log-probabilities.
    """
    epochs = int(args_dict.get("epochs", 300))
    early = int(args_dict.get("early_stopping", 50))
    stop_strategy = str(args_dict.get("stop_strategy", "acc")).lower()

    sheaf_params, other_params = grouped_params_or_all(model)

    lr = float(args_dict.get("lr", 0.01))
    wd = float(args_dict.get("weight_decay", 5e-4))
    sheaf_wd = float(args_dict.get("sheaf_decay", wd))
    maps_lr = args_dict.get("maps_lr", None)
    maps_lr = float(maps_lr) if maps_lr is not None else lr

    groups = []
    if len(sheaf_params) > 0:
        groups.append({"params": sheaf_params, "lr": maps_lr, "weight_decay": sheaf_wd})
    groups.append({"params": other_params, "lr": lr, "weight_decay": wd})
    opt = torch.optim.Adam(groups)

    best_val_acc = 0.0
    best_val_loss = float("inf")
    best_epoch = 0
    bad = 0
    best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}

    def eval_acc_loss():
        out = model(data.x)  # expects log-probs
        def acc_loss(mask):
            pred = out[mask].argmax(dim=1)
            acc = (pred == data.y[mask]).float().mean().item()
            loss = F.nll_loss(out[mask], data.y[mask]).item()
            return acc, loss
        tr_acc, tr_l = acc_loss(data.train_mask)
        va_acc, va_l = acc_loss(data.val_mask)
        te_acc, te_l = acc_loss(data.test_mask)
        return tr_acc, tr_l, va_acc, va_l, te_acc, te_l

    for ep in range(1, epochs + 1):
        t0 = time.perf_counter()

        model.train()
        opt.zero_grad(set_to_none=True)
        out = model(data.x)[data.train_mask]
        loss = F.nll_loss(out, data.y[data.train_mask])
        loss.backward()
        opt.step()

        model.eval()
        with torch.no_grad():
            tr_acc, tr_l, va_acc, va_l, te_acc, te_l = eval_acc_loss()
        dt = time.perf_counter() - t0

        if wandb_module is not None and log_curves:
            wandb_module.log({
                "epoch": int(ep),
                "curve/train_acc": float(tr_acc) * 100.0,
                "curve/val_acc": float(va_acc) * 100.0,
                "curve/test_acc": float(te_acc) * 100.0,
                "curve/train_loss": float(tr_l),
                "curve/val_loss": float(va_l),
                "curve/time_epoch_s": float(dt),
            }, step=int(ep))

        improved = (va_acc > best_val_acc) if stop_strategy == "acc" else (va_l < best_val_loss)
        if improved:
            best_val_acc = float(va_acc)
            best_val_loss = float(va_l)
            best_epoch = int(ep)
            best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
            bad = 0
        else:
            bad += 1
            if bad >= early:
                break

    model.load_state_dict(best_state)
    return {"best_epoch": int(best_epoch), "best_val_acc": float(best_val_acc), "best_val_loss": float(best_val_loss)}


# --------------------------
# Influence probe (R)
# --------------------------
@torch.no_grad()
def _infer_output_type(model: nn.Module, data, probe_output: str) -> str:
    if probe_output in ["logits", "log_probs"]:
        return probe_output
    # auto heuristic
    z = model(data.x)
    return "log_probs" if _looks_like_log_probs(z) else "logits"


def compute_R_and_curve(
    model: nn.Module,
    data,
    max_hops: int,
    num_targets: int,
    target_split: str,
    seed: int,
    probe_output: str = "auto",
    eps: float = 1e-12,
) -> Tuple[float, float, np.ndarray, np.ndarray, np.ndarray, int, str]:
    """
    Returns:
      R_mean, R_std (over target nodes)
      hops: [0..H]
      barT: mean over targets of T_h(v)
      barT_norm: barT/(barT[0]+eps)
      n_used: how many targets used
      output_kind: "logits" or "log_probs" (heuristic if auto)
    """
    model.eval()
    N = int(data.num_nodes)
    C = num_classes_from_y(data.y)

    edge_index = make_undirected_clean(data.edge_index, N)
    adj = build_adj_list(edge_index, N)

    targets = sample_targets(data, target_split, num_targets, seed).tolist()
    hops = np.arange(max_hops + 1, dtype=np.int32)
    if len(targets) == 0:
        nan = np.full_like(hops, np.nan, dtype=np.float64)
        return float("nan"), float("nan"), hops, nan, nan, 0, "unknown"

    # Determine what model(x) likely is (for logging/debug)
    output_kind = _infer_output_type(model, data, probe_output)

    T_accum = np.zeros(max_hops + 1, dtype=np.float64)
    R_vals: List[float] = []

    for v in targets:
        # Need gradients, so we cannot keep no_grad here
        x = data.x.detach().clone().requires_grad_(True)

        z = forward_for_probe(model, x, mode=probe_output)

        infl_u = torch.zeros(N, device=x.device, dtype=torch.float32)
        for c in range(C):
            g = z[v, c]
            grad_x = torch.autograd.grad(
                g, x, retain_graph=(c != C - 1), create_graph=False, allow_unused=False
            )[0]  # (N,F)
            infl_u += grad_x.abs().sum(dim=1)

        infl = infl_u.detach().cpu().numpy()
        dist = bfs_dists(adj, src=v, max_hops=max_hops)

        T_h = np.zeros(max_hops + 1, dtype=np.float64)
        for h in range(max_hops + 1):
            mask = (dist == h)
            if mask.any():
                T_h[h] = float(infl[mask].sum())

        denom = float(T_h.sum())
        if denom > 0:
            Rv = float((hops * T_h).sum() / denom)
            R_vals.append(Rv)
            T_accum += T_h

    if len(R_vals) == 0:
        nan = np.full_like(hops, np.nan, dtype=np.float64)
        return float("nan"), float("nan"), hops, nan, nan, 0, output_kind

    barT = T_accum / float(len(R_vals))
    barT_norm = barT / float(barT[0] + eps)

    R_mean = float(np.mean(R_vals))
    R_std = float(np.std(R_vals, ddof=0)) if len(R_vals) > 1 else 0.0
    return R_mean, R_std, hops, barT, barT_norm, len(R_vals), output_kind


# --------------------------
# One run == one dataset+model+config
# --------------------------
def run_one(cfg: Config, wandb_module=None) -> Dict[str, Any]:
    dataset_name = canonical_dataset_name(cfg.dataset)

    seed_eff = fold_seed(cfg.base_seed, cfg.fold)
    set_seed(seed_eff)

    # dataset (CityNetwork)
    dataset = get_dataset(dataset_name)
    data = dataset[0]
    data = get_fixed_splits(data, dataset_name, cfg.fold)

    device = torch.device(cfg.device if torch.cuda.is_available() else "cpu")
    data = data.to(device)

    # args dict for model constructors
    args_dict = asdict(cfg)
    args_dict["dataset"] = dataset_name
    args_dict["graph_size"] = int(data.num_nodes)
    args_dict["input_dim"] = int(data.x.size(-1))
    args_dict["output_dim"] = int(torch.unique(data.y).numel())

    # ensure some normalisation flag is on
    if not (bool(args_dict["normalised"]) or bool(args_dict["deg_normalised"])):
        args_dict["normalised"] = True

    # default sheaf_decay
    if args_dict.get("sheaf_decay", None) is None:
        args_dict["sheaf_decay"] = float(args_dict["weight_decay"])

    # build model
    model_cls = MODEL_TABLE[cfg.model]
    model = model_cls(data.edge_index, args_dict).to(device)

    # only log curves for fold0/seed0
    is_curve_run = (cfg.fold == 0) and (cfg.base_seed == 0)

    train_summary = {}
    if cfg.train:
        train_summary = fit_model(
            model, data, args_dict,
            wandb_module=wandb_module,
            log_curves=(wandb_module is not None and cfg.log_train_curves and is_curve_run),
        )

    # probe
    t0 = time.perf_counter()
    R_mean, R_std, hops, barT, barT_norm, n_used, output_kind = compute_R_and_curve(
        model=model,
        data=data,
        max_hops=int(cfg.max_hops),
        num_targets=int(cfg.num_targets),
        target_split=str(cfg.target_split),
        seed=int(seed_eff + 12345),
        probe_output=str(cfg.probe_output),
    )
    probe_time_s = float(time.perf_counter() - t0)

    # probe curve logging (paper-style plot uses barT_norm)
    if wandb_module is not None and cfg.log_probe_curve and is_curve_run:
        try:
            wandb_module.define_metric("R_curve/hop")
            wandb_module.define_metric("R_curve/*", step_metric="R_curve/hop")
        except Exception:
            pass
        for h, rawv, nv in zip(hops.tolist(), barT.tolist(), barT_norm.tolist()):
            wandb_module.log({
                "R_curve/hop": int(h),
                "R_curve/barT": float(rawv),
                "R_curve/barT_norm": float(nv),
            })

    summary = {
        "dataset": dataset_name,
        "model": cfg.model,
        "fold": int(cfg.fold),
        "base_seed": int(cfg.base_seed),
        "seed_effective": int(seed_eff),
        "num_nodes": int(data.num_nodes),
        "num_edges": int(data.edge_index.size(1)),
        "num_features": int(data.x.size(-1)),
        "num_classes": int(torch.unique(data.y).numel()),
        "R_mean": float(R_mean),
        "R_std": float(R_std),
        "R_num_targets": int(n_used),
        "R_max_hops": int(cfg.max_hops),
        "R_target_split": str(cfg.target_split),
        "probe_output": str(cfg.probe_output),
        "probe_output_kind_detected": str(output_kind),
        "probe_time_s": float(probe_time_s),
        **{f"train/{k}": v for k, v in train_summary.items()},
    }

    if wandb_module is not None:
        # log once
        wandb_module.log({
            "dataset_name": dataset_name,
            "model_name": cfg.model,
            "R_mean": float(R_mean),
            "R_std": float(R_std),
            "R_num_targets": int(n_used),
            "R_max_hops": int(cfg.max_hops),
            "probe_time_s": float(probe_time_s),
            "probe_output_kind_detected": str(output_kind),
        })

        # push into run summary (so it's visible in runs table)
        try:
            wandb_module.run.summary["dataset"] = dataset_name
            wandb_module.run.summary["model"] = cfg.model
            wandb_module.run.summary["R_mean"] = float(R_mean)
            wandb_module.run.summary["R_std"] = float(R_std)
            wandb_module.run.summary["R_num_targets"] = int(n_used)
            wandb_module.run.summary["R_max_hops"] = int(cfg.max_hops)
            wandb_module.run.summary["probe_time_s"] = float(probe_time_s)
            wandb_module.run.summary["probe_output_kind_detected"] = str(output_kind)
            if "best_epoch" in train_summary:
                wandb_module.run.summary["best_epoch"] = int(train_summary["best_epoch"])
            if "best_val_acc" in train_summary:
                wandb_module.run.summary["best_val_acc"] = float(train_summary["best_val_acc"]) * 100.0
        except Exception:
            pass

    return summary


# --------------------------
# Main
# --------------------------
def main():
    p = argparse.ArgumentParser()

    # W&B
    p.add_argument("--wandb", action="store_true")
    p.add_argument("--wandb_agent", action="store_true")
    p.add_argument("--entity", type=str, default=None)
    p.add_argument("--project", type=str, default="CityNetwork_Influence_RF")

    # agent mode expects ONE dataset & ONE model from sweep config.
    # local mode can loop.
    p.add_argument("--dataset", type=str, default="paris")
    p.add_argument("--model", type=str, default="DiagSheafPolynomial", choices=ALL_MODELS)

    p.add_argument("--datasets", nargs="*", default=["paris", "shanghai", "la", "london"])
    p.add_argument("--models", nargs="*", default=ALL_MODELS)
    p.add_argument("--fold", type=int, default=0)  # used by wandb agent runs

    # multiple runs settings (local mode)
    p.add_argument("--folds", type=int, nargs="*", default=[0])
    p.add_argument("--base_seeds", type=int, nargs="*", default=[0])

    # device
    p.add_argument("--device", type=str, default="cuda:0" if torch.cuda.is_available() else "cpu")

    # train
    p.add_argument("--train", type=int, default=1)
    p.add_argument("--epochs", type=int, default=300)
    p.add_argument("--early_stopping", type=int, default=50)
    p.add_argument("--stop_strategy", type=str, default="acc", choices=["acc", "loss"])
    p.add_argument("--lr", type=float, default=0.01)
    p.add_argument("--weight_decay", type=float, default=5e-4)
    p.add_argument("--maps_lr", type=float, default=None)
    p.add_argument("--sheaf_decay", type=float, default=None)

    # model
    p.add_argument("--d", type=int, default=4)
    p.add_argument("--layers", type=int, default=6)
    p.add_argument("--hidden_channels", type=int, default=32)
    p.add_argument("--dropout", type=float, default=0.3)
    p.add_argument("--linear", type=int, default=0)
    p.add_argument("--normalised", type=int, default=1)
    p.add_argument("--deg_normalised", type=int, default=0)
    p.add_argument("--use_epsilons", type=int, default=1)

    # PolyNSD params
    p.add_argument("--poly_layers_K", type=int, default=16)
    p.add_argument("--polynomial_type", type=str, default="ChebyshevType1")
    p.add_argument("--lambda_max_choice", type=str, default="analytic")

    # probe (paper-style defaults)
    p.add_argument("--num_targets", type=int, default=10000)
    p.add_argument("--target_split", type=str, default="all", choices=["train", "val", "test", "all"])
    p.add_argument("--max_hops", type=int, default=16)
    p.add_argument("--probe_output", type=str, default="auto", choices=["auto", "logits", "log_probs"])

    # logging
    p.add_argument("--log_train_curves", type=int, default=1)
    p.add_argument("--log_probe_curve", type=int, default=1)

    args = p.parse_args()

    # Canonicalize dataset (allows los_angeles alias)
    args.dataset = canonical_dataset_name(args.dataset)
    args.datasets = [canonical_dataset_name(d) for d in (args.datasets or [])]

    wandb_mod = None
    if args.wandb or args.wandb_agent:
        import wandb  # type: ignore
        wandb_mod = wandb

    # --------------------------
    # Agent mode: ONE run == ONE dataset+model+config
    # --------------------------
    if args.wandb_agent:
        run = wandb_mod.init(entity=args.entity)  # sweep controls project
        try:
            wandb_mod.define_metric("epoch")
            wandb_mod.define_metric("curve/*", step_metric="epoch")
            wandb_mod.define_metric("R_curve/hop")
            wandb_mod.define_metric("R_curve/*", step_metric="R_curve/hop")
        except Exception:
            pass

        wb = dict(wandb_mod.config)
        cfg = cfg_from_sources(wb, args)

        try:
            wandb_mod.run.name = short_run_name(cfg)
        except Exception:
            pass

        summary = run_one(cfg, wandb_module=wandb_mod)
        print(f"\n[{cfg.dataset} | {cfg.model}] R={summary['R_mean']:.4f} ± {summary['R_std']:.4f} (n={summary['R_num_targets']})")
        wandb_mod.finish()
        return

    # --------------------------
    # Local multi-run mode:
    # loops datasets x models x folds x base_seeds
    # Each combination => separate W&B run (if --wandb)
    # --------------------------
    datasets = list(args.datasets) if args.datasets else CITY_DATASETS
    models = list(args.models) if args.models else ALL_MODELS

    # safety filter
    datasets = [d for d in datasets if d in CITY_DATASETS]
    models = [m for m in models if m in ALL_MODELS]

    for dname in datasets:
        for mname in models:
            for fold in args.folds:
                for bseed in args.base_seeds:
                    cfg = Config(
                        dataset=dname,
                        model=mname,
                        base_seed=int(bseed),
                        fold=int(fold),
                        device=str(args.device),

                        train=bool(int(args.train)),
                        epochs=int(args.epochs),
                        early_stopping=int(args.early_stopping),
                        stop_strategy=str(args.stop_strategy),
                        lr=float(args.lr),
                        weight_decay=float(args.weight_decay),
                        maps_lr=args.maps_lr,
                        sheaf_decay=args.sheaf_decay,

                        d=int(args.d),
                        layers=int(args.layers),
                        hidden_channels=int(args.hidden_channels),
                        dropout=float(args.dropout),
                        normalised=bool(int(args.normalised)),
                        deg_normalised=bool(int(args.deg_normalised)),
                        use_epsilons=bool(int(args.use_epsilons)),

                        poly_layers_K=int(args.poly_layers_K),
                        polynomial_type=str(args.polynomial_type),
                        lambda_max_choice=str(args.lambda_max_choice),

                        num_targets=int(args.num_targets),
                        target_split=str(args.target_split),
                        max_hops=int(args.max_hops),
                        probe_output=str(args.probe_output),

                        log_train_curves=bool(int(args.log_train_curves)),
                        log_probe_curve=bool(int(args.log_probe_curve)),
                    )

                    if args.wandb:
                        run = wandb_mod.init(
                            entity=args.entity,
                            project=args.project,
                            config=asdict(cfg),
                            name=short_run_name(cfg),
                        )
                        try:
                            wandb_mod.define_metric("epoch")
                            wandb_mod.define_metric("curve/*", step_metric="epoch")
                            wandb_mod.define_metric("R_curve/hop")
                            wandb_mod.define_metric("R_curve/*", step_metric="R_curve/hop")
                        except Exception:
                            pass

                    summary = run_one(cfg, wandb_module=wandb_mod if args.wandb else None)
                    print(f"[{dname} | {mname} | fold={fold} | seed={bseed}] R={summary['R_mean']:.4f} ± {summary['R_std']:.4f} (n={summary['R_num_targets']})")

                    if args.wandb:
                        wandb_mod.finish()


if __name__ == "__main__":
    main()
