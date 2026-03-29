import sys
import os
import random
import time
from typing import List, Dict, Any, Tuple, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F
import git
import numpy as np
import wandb
from sklearn.metrics import average_precision_score, roc_auc_score
from tqdm import tqdm
from torch_geometric.data import Data
from torch_geometric.loader import DataLoader

# This is required here by wandb sweeps.
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from exp.parser import get_parser
from models.positional_encodings import append_top_k_evectors
from models.cont_models import (
    DiagSheafDiffusion, BundleSheafDiffusion, GeneralSheafDiffusion,
    DiagSheafDiffusion_Polynomial, BundleSheafDiffusion_Polynomial, GeneralSheafDiffusion_Polynomial
)
from models.disc_models import (
    DiscreteDiagSheafDiffusion, DiscreteBundleSheafDiffusion, DiscreteGeneralSheafDiffusion,
    DiscreteDiagSheafDiffusionPolynomial, DiscreteBundleSheafDiffusionPolynomial, DiscreteGeneralSheafDiffusionPolynomial,
    ChebNet, ChebNetV2, BernNet, PolySpecGNN
)
from graph_classification.classifier import SheafGraphClassifier
from utils.heterophilic import GraphDatasetBundle, get_dataset, get_synthetic_dataset, get_fixed_splits

# reproducibility utilities (we will use them ONLY in resource_analysis mode)
from utils.reproducibility import set_reproducible, fold_seed, truthy

# resource analysis utilities (only used when resource_analysis=True)
from utils.resource_analysis import (
    ResourceMonitor,
    device_cuda_index,
    profiler_available,
    train_step_with_optional_flops,
    maybe_profile_macs_torchprofile,
)

ROC_AUC_DATASETS = {"minesweeper", "tolokers", "questions"}
NODE_REGRESSION_DATASETS = {"barbell"}


# ----------------------------- helpers -----------------------------
def aget(args, key, default=None):
    # works with dict, argparse.Namespace, wandb.Config
    if isinstance(args, dict):
        return args.get(key, default)
    try:
        return args[key]
    except Exception:
        return getattr(args, key, default)


def normalize_device(dev):
    if isinstance(dev, torch.device):
        return dev
    return torch.device(str(dev))


def normalized_dataset_name(name: str) -> str:
    return str(name).lower().replace(" ", "_").replace("-", "_")


def metric_name_for_dataset(dataset_name: str) -> str:
    dataset_key = normalized_dataset_name(dataset_name)
    if dataset_key in ROC_AUC_DATASETS:
        return "roc_auc"
    if dataset_key in NODE_REGRESSION_DATASETS:
        return "mse"
    return "acc"


def metric_label(metric_name: str) -> str:
    if metric_name == "roc_auc":
        return "ROC AUC"
    if metric_name == "average_precision":
        return "AP"
    if metric_name == "mae":
        return "MAE"
    if metric_name == "mse":
        return "MSE"
    return "acc"


def compute_metric_from_logits(logits: torch.Tensor, labels: torch.Tensor, mask: torch.Tensor, metric_name: str) -> float:
    if metric_name == "mse":
        return float(F.mse_loss(logits[mask], labels[mask].float()).item())
    if metric_name != "roc_auc":
        pred = logits[mask].max(1)[1]
        return pred.eq(labels[mask]).sum().item() / mask.sum().item()

    probs = logits[mask].exp().detach().cpu()
    y_true = labels[mask].detach().cpu().numpy()
    if np.unique(y_true).size < 2:
        return 0.5
    y_score = probs[:, 1].numpy() if probs.size(1) == 2 else probs.numpy()
    if probs.size(1) == 2:
        return float(roc_auc_score(y_true, y_score))
    return float(roc_auc_score(y_true, y_score, multi_class="ovr", labels=np.arange(probs.size(1))))


GRAPH_CLASSIFICATION_MODELS = {
    DiscreteDiagSheafDiffusion,
    DiscreteBundleSheafDiffusion,
    DiscreteGeneralSheafDiffusion,
    DiscreteDiagSheafDiffusionPolynomial,
    DiscreteBundleSheafDiffusionPolynomial,
    DiscreteGeneralSheafDiffusionPolynomial,
}


def is_graph_task_dataset(dataset) -> bool:
    return getattr(dataset, "task_level", None) == "graph"


def is_batched_node_task_dataset(dataset) -> bool:
    return getattr(dataset, "task_level", None) == "node_batch"


def graph_model_task_type(args, dataset: GraphDatasetBundle) -> str:
    requested = str(aget(args, "graph_task_type", "auto"))
    return dataset.task_type if requested == "auto" else requested


def build_graph_classifier(args, dataset: GraphDatasetBundle, model_cls, device: torch.device):
    if model_cls not in GRAPH_CLASSIFICATION_MODELS:
        raise ValueError("Graph classification currently supports the discrete sheaf models and their polynomial variants.")

    encoder = model_cls(dataset.train[0].edge_index, args).to(device)
    encoder.task = "graph_classification"
    return SheafGraphClassifier(
        model=encoder,
        out_channels=dataset.out_channels,
        pooling=aget(args, "pooling", "mean"),
        transport_eps_whiten=float(aget(args, "transport_eps_whiten", 1e-4)),
        transport_eps_eigh=float(aget(args, "transport_eps_eigh", 1e-6)),
        transport_proper_rot=bool(aget(args, "transport_proper_rot", True)),
        transport_hidden_dim=aget(args, "transport_hidden_dim", None),
    ).to(device)


def graph_loss(task_type: str, logits: torch.Tensor, y: torch.Tensor):
    if task_type == "binary":
        return F.binary_cross_entropy_with_logits(logits.view(-1), y.float().view(-1))
    if task_type == "multilabel":
        return F.binary_cross_entropy_with_logits(logits, y.float())
    if task_type == "regression":
        return F.l1_loss(logits, y.float())
    return F.cross_entropy(logits, y.view(-1).long())


def graph_predictions(task_type: str, logits: torch.Tensor) -> torch.Tensor:
    if task_type in {"binary", "multilabel"}:
        return torch.sigmoid(logits)
    if task_type == "regression":
        return logits
    return torch.softmax(logits, dim=-1)


def average_precision_multilabel(y_true: np.ndarray, y_score: np.ndarray) -> float:
    ap_scores = []
    for idx in range(y_true.shape[1]):
        labels = y_true[:, idx]
        if np.unique(labels).size < 2:
            continue
        ap_scores.append(average_precision_score(labels, y_score[:, idx]))
    return float(np.mean(ap_scores)) if ap_scores else 0.0


def evaluate_graph_loader(model, loader, task_type: str, metric_name: str, device: torch.device):
    model.eval()
    total_loss = 0.0
    total_graphs = 0
    all_y, all_pred = [], []

    with torch.no_grad():
        for batch in loader:
            batch = batch.to(device)
            logits, _ = model(batch)
            y = batch.y
            if task_type in {"binary", "multiclass"} and y.dim() > 1:
                y = y.view(-1)
            loss = graph_loss(task_type, logits, y)
            probs = graph_predictions(task_type, logits)

            total_loss += float(loss.item()) * int(batch.num_graphs)
            total_graphs += int(batch.num_graphs)
            all_y.append(y.detach().cpu())
            all_pred.append(probs.detach().cpu())

    y_true = torch.cat(all_y, dim=0)
    y_pred = torch.cat(all_pred, dim=0)

    if metric_name == "average_precision":
        metric = average_precision_multilabel(y_true.numpy(), y_pred.numpy())
    elif metric_name == "mae":
        metric = float(torch.mean(torch.abs(y_pred - y_true.float())).item())
    elif task_type == "binary":
        metric = float(((y_pred.view(-1) >= 0.5).long() == y_true.view(-1).long()).float().mean().item())
    else:
        metric = float((y_pred.argmax(dim=-1) == y_true.view(-1).long()).float().mean().item())

    avg_loss = total_loss / max(total_graphs, 1)
    return avg_loss, metric


def train_graph_epoch(model, optimizer, loader, task_type: str, device: torch.device):
    model.train()
    total_loss = 0.0
    total_graphs = 0
    for batch in loader:
        batch = batch.to(device)
        optimizer.zero_grad()
        logits, _ = model(batch)
        y = batch.y
        if task_type in {"binary", "multiclass"} and y.dim() > 1:
            y = y.view(-1)
        loss = graph_loss(task_type, logits, y)
        loss.backward()
        optimizer.step()
        total_loss += float(loss.item()) * int(batch.num_graphs)
        total_graphs += int(batch.num_graphs)
    return total_loss / max(total_graphs, 1)


def node_batch_loss(task_type: str, logits: torch.Tensor, y: torch.Tensor):
    if task_type == "mse_regression":
        return F.mse_loss(logits, y.float())
    if task_type == "regression":
        return F.l1_loss(logits, y.float())
    raise NotImplementedError(f"Unsupported node-batch task type '{task_type}'.")


def evaluate_node_batch_loader(model, loader, task_type: str, metric_name: str, device: torch.device):
    model.eval()
    total_loss = 0.0
    total_batches = 0
    preds, targets = [], []

    with torch.no_grad():
        for batch in loader:
            batch = batch.to(device)
            logits = model(batch)
            loss = node_batch_loss(task_type, logits, batch.y)
            total_loss += float(loss.item())
            total_batches += 1
            preds.append(logits.detach().cpu())
            targets.append(batch.y.detach().cpu())

    y_pred = torch.cat(preds, dim=0)
    y_true = torch.cat(targets, dim=0)
    if metric_name == "mse":
        metric = float(F.mse_loss(y_pred, y_true.float()).item())
    elif metric_name == "mae":
        metric = float(F.l1_loss(y_pred, y_true.float()).item())
    else:
        raise NotImplementedError(f"Unsupported node-batch metric '{metric_name}'.")
    avg_loss = total_loss / max(total_batches, 1)
    return avg_loss, metric


def train_node_batch_epoch(model, optimizer, loader, task_type: str, device: torch.device):
    model.train()
    total_loss = 0.0
    total_batches = 0
    for batch in loader:
        batch = batch.to(device)
        optimizer.zero_grad()
        logits = model(batch)
        loss = node_batch_loss(task_type, logits, batch.y)
        loss.backward()
        optimizer.step()
        total_loss += float(loss.item())
        total_batches += 1
    return total_loss / max(total_batches, 1)


# ----------------------------- train / eval -----------------------------
def train(model, optimizer, data):
    model.train()
    optimizer.zero_grad()
    out = model(data)[data.train_mask]
    if metric_name_for_dataset(getattr(data, "dataset_name", "")) == "mse":
        loss = F.mse_loss(out, data.y[data.train_mask].float())
    else:
        loss = F.nll_loss(out, data.y[data.train_mask])
    loss.backward()
    optimizer.step()
    del out


def test(model, data):
    model.eval()
    with torch.no_grad():
        logits = model(data)
        dataset_metric = metric_name_for_dataset(getattr(data, "dataset_name", ""))
        if not torch.isfinite(logits).all():
            print("[warn] non-finite logits detected during evaluation; marking this epoch as unstable.")
            if dataset_metric == "mse":
                bad_metric = float("inf")
            else:
                bad_metric = 0.0
            bad_loss = torch.tensor(float("inf"))
            bad_preds = []
            for _, mask in data("train_mask", "val_mask", "test_mask"):
                bad_preds.append(torch.zeros(int(mask.sum().item()), dtype=torch.long))
            return [bad_metric, bad_metric, bad_metric], bad_preds, [bad_loss, bad_loss, bad_loss]
        accs, losses, preds = [], [], []
        for _, mask in data("train_mask", "val_mask", "test_mask"):
            acc = compute_metric_from_logits(logits, data.y, mask, dataset_metric)
            if dataset_metric == "mse":
                pred = logits[mask]
                loss = F.mse_loss(logits[mask], data.y[mask].float())
            else:
                pred = logits[mask].max(1)[1]
                loss = F.nll_loss(logits[mask], data.y[mask])
            preds.append(pred.detach().cpu())
            accs.append(acc)
            losses.append(loss.detach().cpu())
        return accs, preds, losses


# =====================================================================
#  CLASSIC FOLD RUN (matches your old behavior when resource_analysis=False)
# =====================================================================
def run_exp_classic(args, dataset, model_cls, fold: int) -> Tuple[float, float, bool]:
    """
    This is intentionally kept as close as possible to your original script:
      - no per-fold reproducibility changes here (relies on global seeding in main)
      - only fold 0 logs per-epoch with step=epoch
      - discrete debug prints identical pattern
      - fold summary logs: best_test_acc/best_val_acc/best_epoch (same keys)
    """
    data = dataset[0]
    data = get_fixed_splits(data, aget(args, "dataset"), fold)
    data.dataset_name = aget(args, "dataset")
    data = data.to(aget(args, "device"))
    primary_metric = metric_name_for_dataset(aget(args, "dataset"))
    primary_label = metric_label(primary_metric)

    model = model_cls(data.edge_index, args).to(aget(args, "device"))
    if primary_metric == "mse":
        model.task = "regression"

    sheaf_learner_params, other_params = model.grouped_parameters()
    optimizer = torch.optim.Adam([
        {
            "params": sheaf_learner_params,
            "weight_decay": aget(args, "sheaf_decay"),
            "lr": aget(args, "maps_lr") if aget(args, "maps_lr") is not None else aget(args, "lr"),
        },
        {
            "params": other_params,
            "weight_decay": aget(args, "weight_decay"),
            "lr": aget(args, "lr"),
        }
    ])

    metric_higher_is_better = primary_metric not in {"mse", "mae"}
    best_val_acc = float("-inf") if metric_higher_is_better else float("inf")
    best_val_loss = float("inf")
    test_acc = float("-inf") if metric_higher_is_better else float("inf")
    best_epoch = 0
    bad_counter = 0

    epochs = int(aget(args, "epochs", 200))
    early_stopping = int(aget(args, "early_stopping", 50))
    stop_strategy = str(aget(args, "stop_strategy", "acc"))

    for epoch in range(epochs):
        train(model, optimizer, data)
        [train_acc, val_acc, tmp_test_acc], preds, [train_loss, val_loss, tmp_test_loss] = test(model, data)

        if not np.isfinite(val_acc) or not np.isfinite(float(val_loss)):
            print(f"[warn] stopping fold {fold} early at epoch {epoch} because evaluation became non-finite.")
            break

        # EXACTLY AS BEFORE: only fold 0, and with step=epoch
        if fold == 0:
            wandb.log({
                f"fold{fold}_train_acc": float(train_acc),
                f"fold{fold}_train_{primary_metric}": float(train_acc),
                f"fold{fold}_train_loss": float(train_loss),
                f"fold{fold}_val_acc": float(val_acc),
                f"fold{fold}_val_{primary_metric}": float(val_acc),
                f"fold{fold}_val_loss": float(val_loss),
                f"fold{fold}_tmp_test_acc": float(tmp_test_acc),
                f"fold{fold}_tmp_test_{primary_metric}": float(tmp_test_acc),
                f"fold{fold}_tmp_test_loss": float(tmp_test_loss),
            }, step=epoch)

        new_best = ((val_acc > best_val_acc) if metric_higher_is_better else (val_acc < best_val_acc)) if (stop_strategy == "acc") else (val_loss < best_val_loss)
        if new_best:
            best_val_acc = float(val_acc)
            best_val_loss = float(val_loss)
            test_acc = float(tmp_test_acc)
            best_epoch = int(epoch)
            bad_counter = 0
        else:
            bad_counter += 1

        if bad_counter == early_stopping:
            break

    print(f"Fold {fold} | Epochs: {epoch} | Best epoch: {best_epoch}")
    print(f"Test {primary_label}: {test_acc:.4f}")
    print(f"Best val {primary_label}: {best_val_acc:.4f}")

    # Debugging for discrete models (same spirit as your old script)
    if "ODE" not in str(aget(args, "model", "")):
        try:
            for i in range(len(model.sheaf_learners)):
                L_max = model.sheaf_learners[i].L.detach().max().item()
                L_min = model.sheaf_learners[i].L.detach().min().item()
                L_avg = model.sheaf_learners[i].L.detach().mean().item()
                L_abs_avg = model.sheaf_learners[i].L.detach().abs().mean().item()
                print(f"Laplacian {i}: Max: {L_max:.4f}, Min: {L_min:.4f}, Avg: {L_avg:.4f}, Abs avg: {L_abs_avg:.4f}")

            with np.printoptions(precision=3, suppress=True):
                for i in range(0, int(aget(args, "layers", 0))):
                    print(f"Epsilons {i}: {model.epsilons[i].detach().cpu().numpy().flatten()}")
        except Exception as e:
            print(f"[warn] discrete debug failed: {e}")

    # EXACTLY AS BEFORE: same keys (no fold prefix)
    wandb.log({
        "best_test_acc": float(test_acc),
        "best_val_acc": float(best_val_acc),
        f"best_test_{primary_metric}": float(test_acc),
        f"best_val_{primary_metric}": float(best_val_acc),
        "best_epoch": int(best_epoch),
    })

    keep_running = True if not metric_higher_is_better else (float(test_acc) >= float(aget(args, "min_acc", 0.0)))
    return float(test_acc), float(best_val_acc), keep_running


# =====================================================================
#  RESOURCE-ANALYSIS FOLD RUN (single run, global_step, fold aggregates)
# =====================================================================
def run_exp_resource(args, dataset, model_cls, fold: int) -> Tuple[float, float, bool, Dict[str, Any]]:
    # reproducibility (per fold)
    base_seed = int(aget(args, "seed", 0))
    fseed = fold_seed(base_seed, fold)

    deterministic = bool(aget(args, "deterministic", True))
    strict = truthy(os.environ.get("STRICT_DETERMINISM", "0")) or bool(aget(args, "strict_determinism", False))
    set_reproducible(fseed, deterministic=deterministic, strict=strict)

    # data
    data = dataset[0]
    data = get_fixed_splits(data, aget(args, "dataset"), fold)
    data.dataset_name = aget(args, "dataset")

    device = normalize_device(aget(args, "device", "cpu"))
    data = data.to(device)
    primary_metric = metric_name_for_dataset(aget(args, "dataset"))
    primary_label = metric_label(primary_metric)

    max_epochs = int(aget(args, "epochs", 0))
    fold_step_base = int(fold) * int(max_epochs)

    mon = None
    try:
        # monitoring
        cuda_idx = device_cuda_index(device)
        log_every_s = float(aget(args, "sys_log_every_s", 1.0))
        mon = ResourceMonitor(
            cuda_index=cuda_idx,
            log_every_s=log_every_s,
            disk_path=".",
            prefix=f"fold{fold}_sys",
        )
        mon.start()

        if torch.cuda.is_available() and str(device).startswith("cuda"):
            try:
                torch.cuda.reset_peak_memory_stats()
            except Exception:
                pass

        # model
        model = model_cls(data.edge_index, args).to(device)
        if primary_metric == "mse":
            model.task = "regression"

        # One-shot MACs proxy
        macs = maybe_profile_macs_torchprofile(model, data.x)
        if macs is not None:
            wandb.log({
                "global_step": fold_step_base,
                "fold": int(fold),
                "epoch": 0,
                f"fold{fold}_macs_forward_torchprofile": float(macs),
                f"fold{fold}_flops_forward_from_macs": float(2.0 * macs),
            })

        sheaf_learner_params, other_params = model.grouped_parameters()
        optimizer = torch.optim.Adam([
            {
                "params": sheaf_learner_params,
                "weight_decay": float(aget(args, "sheaf_decay")),
                "lr": float(aget(args, "maps_lr")) if aget(args, "maps_lr") is not None else float(aget(args, "lr")),
            },
            {
                "params": other_params,
                "weight_decay": float(aget(args, "weight_decay")),
                "lr": float(aget(args, "lr")),
            }
        ])

        metric_higher_is_better = primary_metric not in {"mse", "mae"}
        best_val_acc = float("-inf") if metric_higher_is_better else float("inf")
        best_val_loss = float("inf")
        test_acc = float("-inf") if metric_higher_is_better else float("inf")
        best_epoch = 0
        bad_counter = 0

        epochs = int(aget(args, "epochs", 200))
        early_stopping = int(aget(args, "early_stopping", 50))
        stop_strategy = str(aget(args, "stop_strategy", "acc")).lower()

        # buffers
        t_fold0 = time.perf_counter()
        t_best = None
        val_acc_hist: List[float] = []
        val_loss_hist: List[float] = []
        step_times: List[float] = []
        flops_samples: List[float] = []

        # profile_flops may or may not exist; default True in this mode
        profile_flops_flag = bool(aget(args, "profile_flops", True))
        profile_flops = profile_flops_flag and profiler_available()
        flops_profile_epochs = int(aget(args, "flops_profile_epochs", 1))

        for epoch in range(epochs):
            global_step = fold_step_base + int(epoch)

            do_profile_now = profile_flops and (epoch < flops_profile_epochs)
            flops, step_time_s = train_step_with_optional_flops(
                enabled=profile_flops,
                device=device,
                do_profile_now=do_profile_now,
                train_fn=train,
                model=model,
                optimizer=optimizer,
                data=data,
            )
            step_times.append(float(step_time_s))
            if flops is not None:
                flops_samples.append(float(flops))

            [train_acc, val_acc, tmp_test_acc], preds, [train_loss, val_loss, tmp_test_loss] = test(model, data)

            # Per-epoch curves only for fold 0
            if fold == 0:
                wandb.log({
                    "global_step": global_step,
                    "fold": int(fold),
                    "epoch": int(epoch),
                    f"fold{fold}_train_acc": float(train_acc),
                    f"fold{fold}_train_{primary_metric}": float(train_acc),
                    f"fold{fold}_train_loss": float(train_loss),
                    f"fold{fold}_val_acc": float(val_acc),
                    f"fold{fold}_val_{primary_metric}": float(val_acc),
                    f"fold{fold}_val_loss": float(val_loss),
                    f"fold{fold}_tmp_test_acc": float(tmp_test_acc),
                    f"fold{fold}_tmp_test_{primary_metric}": float(tmp_test_acc),
                    f"fold{fold}_tmp_test_loss": float(tmp_test_loss),
                })

            val_acc_hist.append(float(val_acc))
            val_loss_hist.append(float(val_loss))

            alloc_gb = reserv_gb = max_alloc_gb = max_reserv_gb = None
            if torch.cuda.is_available() and str(device).startswith("cuda"):
                try:
                    torch.cuda.synchronize()
                    alloc_gb = torch.cuda.memory_allocated() / 1e9
                    reserv_gb = torch.cuda.memory_reserved() / 1e9
                    max_alloc_gb = torch.cuda.max_memory_allocated() / 1e9
                    max_reserv_gb = torch.cuda.max_memory_reserved() / 1e9
                except Exception:
                    pass

            wandb.log({
                "global_step": global_step,
                "fold": int(fold),
                "epoch": int(epoch),
                f"fold{fold}_time_epoch_s": float(step_time_s) if step_time_s is not None else None,
                f"fold{fold}_flops_epoch_profiler": float(flops) if flops is not None else None,
                f"fold{fold}_torch_mem_alloc_gb": alloc_gb,
                f"fold{fold}_torch_mem_reserved_gb": reserv_gb,
                f"fold{fold}_torch_max_mem_alloc_gb": max_alloc_gb,
                f"fold{fold}_torch_max_mem_reserved_gb": max_reserv_gb,
            })

            improved = ((val_acc > best_val_acc) if metric_higher_is_better else (val_acc < best_val_acc)) if (stop_strategy == "acc") else (val_loss < best_val_loss)
            if improved:
                best_val_acc = float(val_acc)
                best_val_loss = float(val_loss)
                test_acc = float(tmp_test_acc)
                best_epoch = int(epoch)
                bad_counter = 0
                t_best = time.perf_counter()
            else:
                bad_counter += 1

            if bad_counter >= early_stopping:
                break

        print(f"Fold {fold} | Best epoch: {best_epoch} | Best val {primary_label}: {best_val_acc:.4f} | Test {primary_label}: {test_acc:.4f}")

        fold_summary: Dict[str, Any] = {
            "fold": int(fold),
            "fold_seed": int(fseed),
            f"fold{fold}_best_test_acc": float(test_acc),
            f"fold{fold}_best_val_acc": float(best_val_acc),
            f"fold{fold}_best_test_{primary_metric}": float(test_acc),
            f"fold{fold}_best_val_{primary_metric}": float(best_val_acc),
            f"fold{fold}_best_epoch": int(best_epoch),
            "deterministic_enabled": bool(deterministic),
            "strict_determinism_enabled": bool(strict),
        }

        fold_time_s = time.perf_counter() - t_fold0
        sys_agg = mon.aggregates() if mon is not None else {}

        avg_step_time_s = float(np.mean(step_times)) if step_times else None
        avg_step_time_ms = (1000.0 * avg_step_time_s) if avg_step_time_s is not None else None

        avg_flops_per_epoch = float(np.mean(flops_samples)) if flops_samples else None
        avg_gflops_per_epoch = (avg_flops_per_epoch / 1e9) if avg_flops_per_epoch is not None else None

        fold_summary.update({
            f"fold{fold}_fold_time_s": float(fold_time_s),
            f"fold{fold}_time_to_best_s": float((t_best - t_fold0) if t_best is not None else fold_time_s),
            f"fold{fold}_avg_step_time_ms": avg_step_time_ms,
            f"fold{fold}_avg_flops_per_epoch_profiler": avg_flops_per_epoch,
            f"fold{fold}_avg_gflops_per_epoch_profiler": avg_gflops_per_epoch,
            **sys_agg,
        })

        wandb.log(fold_summary)

        keep_running = True if not metric_higher_is_better else (float(test_acc) >= float(aget(args, "min_acc", 0.0)))
        return float(test_acc), float(best_val_acc), keep_running, fold_summary

    finally:
        if mon is not None:
            try:
                mon.stop()
            except Exception:
                pass


def run_exp_graph(args, dataset: GraphDatasetBundle, model_cls, fold: int) -> Tuple[float, float, bool]:
    device = normalize_device(aget(args, "device", "cpu"))
    task_type = graph_model_task_type(args, dataset)
    metric_name = getattr(dataset, "eval_metric", "acc")
    metric_higher_is_better = metric_name != "mae"

    run_seed = int(aget(args, "seed", 0)) + int(fold)
    torch.manual_seed(run_seed)
    np.random.seed(run_seed)
    random.seed(run_seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(run_seed)
        torch.cuda.manual_seed_all(run_seed)

    train_loader = DataLoader(
        dataset.train,
        batch_size=int(aget(args, "batch_size", 16)),
        shuffle=True,
        num_workers=int(aget(args, "num_workers", 0)),
    )
    val_loader = DataLoader(
        dataset.val,
        batch_size=int(aget(args, "eval_batch_size", aget(args, "batch_size", 16))),
        shuffle=False,
        num_workers=int(aget(args, "num_workers", 0)),
    )
    test_loader = DataLoader(
        dataset.test,
        batch_size=int(aget(args, "eval_batch_size", aget(args, "batch_size", 16))),
        shuffle=False,
        num_workers=int(aget(args, "num_workers", 0)),
    )

    model = build_graph_classifier(args, dataset, model_cls, device)
    sheaf_learner_params, other_params = model.grouped_parameters()
    optimizer = torch.optim.Adam([
        {
            "params": sheaf_learner_params,
            "weight_decay": aget(args, "sheaf_decay"),
            "lr": aget(args, "maps_lr") if aget(args, "maps_lr") is not None else aget(args, "lr"),
        },
        {
            "params": other_params,
            "weight_decay": aget(args, "weight_decay"),
            "lr": aget(args, "lr"),
        }
    ])

    best_val_metric = -float("inf") if metric_higher_is_better else float("inf")
    best_test_metric = -float("inf") if metric_higher_is_better else float("inf")
    best_val_loss = float("inf")
    best_epoch = 0
    bad_counter = 0

    epochs = int(aget(args, "epochs", 200))
    early_stopping = int(aget(args, "early_stopping", 50))
    stop_strategy = str(aget(args, "stop_strategy", "acc")).lower()
    use_metric_for_selection = (metric_higher_is_better and stop_strategy == "acc") or metric_name == "mae"

    for epoch in range(epochs):
        train_loss = train_graph_epoch(model, optimizer, train_loader, task_type, device)
        val_loss, val_metric = evaluate_graph_loader(model, val_loader, task_type, metric_name, device)
        test_loss, test_metric = evaluate_graph_loader(model, test_loader, task_type, metric_name, device)

        if fold == 0:
            wandb.log({
                f"fold{fold}_train_loss": float(train_loss),
                f"fold{fold}_val_loss": float(val_loss),
                f"fold{fold}_test_loss": float(test_loss),
                f"fold{fold}_val_{metric_name}": float(val_metric),
                f"fold{fold}_test_{metric_name}": float(test_metric),
            }, step=epoch)

        if use_metric_for_selection:
            improved = (val_metric > best_val_metric) if metric_higher_is_better else (val_metric < best_val_metric)
        else:
            improved = val_loss < best_val_loss

        if improved:
            best_val_metric = float(val_metric)
            best_test_metric = float(test_metric)
            best_val_loss = float(val_loss)
            best_epoch = int(epoch)
            bad_counter = 0
        else:
            bad_counter += 1

        if bad_counter >= early_stopping:
            break

    wandb.log({
        f"best_test_{metric_name}": float(best_test_metric),
        f"best_val_{metric_name}": float(best_val_metric),
        "best_epoch": int(best_epoch),
    })

    keep_running = True
    return float(best_test_metric), float(best_val_metric), keep_running


def run_exp_node_batch(args, dataset: GraphDatasetBundle, model_cls, fold: int) -> Tuple[float, float, bool]:
    device = normalize_device(aget(args, "device", "cpu"))
    task_type = getattr(dataset, "task_type", "mse_regression")
    metric_name = getattr(dataset, "eval_metric", "mse")
    metric_higher_is_better = metric_name not in {"mse", "mae"}

    run_seed = int(aget(args, "seed", 58)) + int(fold)
    torch.manual_seed(run_seed)
    np.random.seed(run_seed)
    random.seed(run_seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(run_seed)
        torch.cuda.manual_seed_all(run_seed)

    train_loader = DataLoader(
        dataset.train,
        batch_size=int(aget(args, "batch_size", 64)),
        shuffle=True,
        num_workers=int(aget(args, "num_workers", 0)),
    )
    val_loader = DataLoader(
        dataset.val,
        batch_size=int(aget(args, "eval_batch_size", aget(args, "batch_size", 64))),
        shuffle=False,
        num_workers=int(aget(args, "num_workers", 0)),
    )
    test_loader = DataLoader(
        dataset.test,
        batch_size=int(aget(args, "eval_batch_size", aget(args, "batch_size", 64))),
        shuffle=False,
        num_workers=int(aget(args, "num_workers", 0)),
    )

    sample = dataset.train[0]
    model = model_cls(sample.edge_index, args).to(device)
    model.task = "regression"

    sheaf_learner_params, other_params = model.grouped_parameters()
    optimizer = torch.optim.Adam([
        {
            "params": sheaf_learner_params,
            "weight_decay": aget(args, "sheaf_decay"),
            "lr": aget(args, "maps_lr") if aget(args, "maps_lr") is not None else aget(args, "lr"),
        },
        {
            "params": other_params,
            "weight_decay": aget(args, "weight_decay"),
            "lr": aget(args, "lr"),
        }
    ])

    best_val_metric = float("inf") if not metric_higher_is_better else float("-inf")
    best_test_metric = float("inf") if not metric_higher_is_better else float("-inf")
    best_val_loss = float("inf")
    best_epoch = 0
    bad_counter = 0

    epochs = int(aget(args, "epochs", 600))
    early_stopping = int(aget(args, "early_stopping", 200))
    stop_strategy = str(aget(args, "stop_strategy", "loss")).lower()
    use_metric_for_selection = stop_strategy == "acc"

    for epoch in range(epochs):
        train_loss = train_node_batch_epoch(model, optimizer, train_loader, task_type, device)
        val_loss, val_metric = evaluate_node_batch_loader(model, val_loader, task_type, metric_name, device)
        test_loss, test_metric = evaluate_node_batch_loader(model, test_loader, task_type, metric_name, device)

        if fold == 0:
            wandb.log({
                f"fold{fold}_train_loss": float(train_loss),
                f"fold{fold}_val_loss": float(val_loss),
                f"fold{fold}_test_loss": float(test_loss),
                f"fold{fold}_val_{metric_name}": float(val_metric),
                f"fold{fold}_test_{metric_name}": float(test_metric),
            }, step=epoch)

        if use_metric_for_selection:
            improved = (val_metric > best_val_metric) if metric_higher_is_better else (val_metric < best_val_metric)
        else:
            improved = val_loss < best_val_loss

        if improved:
            best_val_metric = float(val_metric)
            best_test_metric = float(test_metric)
            best_val_loss = float(val_loss)
            best_epoch = int(epoch)
            bad_counter = 0
        else:
            bad_counter += 1

        if bad_counter >= early_stopping:
            break

    wandb.log({
        f"best_test_{metric_name}": float(best_test_metric),
        f"best_val_{metric_name}": float(best_val_metric),
        "best_epoch": int(best_epoch),
    })

    return float(best_test_metric), float(best_val_metric), True


# ----------------------------- main -----------------------------
if __name__ == "__main__":
    parser = get_parser()
    args = parser.parse_args()

    repo = git.Repo(search_parent_directories=True)
    sha = repo.head.object.hexsha

    # ---------------- Model routing ----------------
    if args.model == "DiagSheafODE":
        model_cls = DiagSheafDiffusion
    elif args.model == "BundleSheafODE":
        model_cls = BundleSheafDiffusion
    elif args.model == "GeneralSheafODE":
        model_cls = GeneralSheafDiffusion
    elif args.model in ("DiagSheafODEPolynomial", "DiagSheafODEPoly"):
        model_cls = DiagSheafDiffusion_Polynomial
    elif args.model in ("BundleSheafODEPolynomial", "BundleSheafODEPoly"):
        model_cls = BundleSheafDiffusion_Polynomial
    elif args.model in ("GeneralSheafODEPolynomial", "GeneralSheafODEPoly"):
        model_cls = GeneralSheafDiffusion_Polynomial
    elif args.model == "DiagSheaf":
        model_cls = DiscreteDiagSheafDiffusion
    elif args.model == "BundleSheaf":
        model_cls = DiscreteBundleSheafDiffusion
    elif args.model == "GeneralSheaf":
        model_cls = DiscreteGeneralSheafDiffusion
    elif args.model == "ChebNet":
        model_cls = ChebNet
    elif args.model in ("ChebNetV2", "ChebNetII"):
        model_cls = ChebNetV2
    elif args.model in ("BernNet", "BerNet"):
        model_cls = BernNet
    elif args.model == "PolySpecGNN":
        model_cls = PolySpecGNN
    elif args.model in ("DiagSheafPolynomial", "PolyDiagSheaf"):
        model_cls = DiscreteDiagSheafDiffusionPolynomial
    elif args.model in ("BundleSheafPolynomial", "PolyBundleSheaf"):
        model_cls = DiscreteBundleSheafDiffusionPolynomial
    elif args.model in ("GeneralSheafPolynomial", "PolyGeneralSheaf"):
        model_cls = DiscreteGeneralSheafDiffusionPolynomial
    else:
        raise ValueError(f"Unknown model {args.model}")

    # ---------------- Dataset ----------------
    if args.dataset in {"synthetic_exp", "barbell"}:
        dataset = get_synthetic_dataset(args.dataset, args)
    else:
        dataset = get_dataset(args.dataset)

    if args.evectors > 0 and not is_graph_task_dataset(dataset):
        dataset = append_top_k_evectors(dataset, args.evectors)
    elif args.evectors > 0 and is_graph_task_dataset(dataset):
        raise ValueError("Graph-level LRGB datasets are not yet wired to append_top_k_evectors.")

    # ---------------- Enrich args ----------------
    args.sha = sha
    if is_graph_task_dataset(dataset) or is_batched_node_task_dataset(dataset):
        args.graph_size = dataset.train[0].x.size(0)
        args.input_dim = dataset.num_features
        args.output_dim = dataset.out_channels
        args.primary_metric = dataset.eval_metric
    else:
        args.graph_size = dataset[0].x.size(0)
        args.input_dim = dataset[0].x.shape[1]
        if normalized_dataset_name(args.dataset) in NODE_REGRESSION_DATASETS:
            args.output_dim = 1
        else:
            try:
                args.output_dim = dataset.num_classes
            except Exception:
                args.output_dim = torch.unique(dataset[0].y).shape[0]
        args.primary_metric = metric_name_for_dataset(args.dataset)
    args.device = torch.device(f"cuda:{args.cuda}" if torch.cuda.is_available() else "cpu")

    assert args.normalised or args.deg_normalised
    if args.sheaf_decay is None:
        args.sheaf_decay = args.weight_decay

    # ---------------- mode switch ----------------
    resource_analysis = bool(getattr(args, "resource_analysis", False))

    # If resource_analysis is OFF, you want the behavior EXACTLY as before:
    # use classic seeding, classic wandb step=epoch logging, etc.
    if not resource_analysis:
        torch.manual_seed(args.seed)
        torch.cuda.manual_seed(args.seed)
        torch.cuda.manual_seed_all(args.seed)
        np.random.seed(args.seed)
        random.seed(args.seed)
    else:
        # Resource mode: keep your reproducibility utilities
        strict = truthy(os.environ.get("STRICT_DETERMINISM", "0")) or bool(getattr(args, "strict_determinism", False))
        set_reproducible(int(args.seed), deterministic=bool(getattr(args, "deterministic", True)), strict=bool(strict))

    print(f"Running with wandb account: {args.entity}")
    print(args)

    # Use different default project names per mode if you want “exactly as before”
    default_project = "Chameleon_BestResults_PolySD_vs_Standard" if not resource_analysis else "Convergence_Ablation_Chameleon"
    project_name = getattr(args, "wandb_project", None) or default_project

    # ---------------- SINGLE W&B RUN ----------------
    wandb.init(
        project=project_name,
        entity=args.entity,
        config={**vars(args), "sha": sha},
        name=f"{args.model}-{args.dataset}-seed{args.seed}",
    )

    # Only define global_step metrics in resource mode (classic mode stays identical)
    if resource_analysis:
        wandb.define_metric("global_step")
        wandb.define_metric("*", step_metric="global_step")

        try:
            wandb.config.update({
                "torch_version": torch.__version__,
                "cuda_available": torch.cuda.is_available(),
                "cudnn_version": torch.backends.cudnn.version(),
                "resource_analysis": True,
                "profiler_available": bool(profiler_available()),
            }, allow_val_change=True)
        except Exception:
            pass

    results: List[List[float]] = []
    fold_summaries: List[Dict[str, Any]] = []

    if is_graph_task_dataset(dataset):
        if resource_analysis:
            raise ValueError("resource_analysis is not yet implemented for graph-level training.")
        for fold in tqdm(range(int(args.folds))):
            test_acc, best_val_acc, keep_running = run_exp_graph(wandb.config, dataset, model_cls, fold)
            results.append([test_acc, best_val_acc])
            if not keep_running:
                break
    elif is_batched_node_task_dataset(dataset):
        if resource_analysis:
            raise ValueError("resource_analysis is not yet implemented for batched node-level training.")
        for fold in tqdm(range(int(args.folds))):
            test_acc, best_val_acc, keep_running = run_exp_node_batch(wandb.config, dataset, model_cls, fold)
            results.append([test_acc, best_val_acc])
            if not keep_running:
                break
    else:
        for fold in tqdm(range(int(args.folds))):
            if not resource_analysis:
                test_acc, best_val_acc, keep_running = run_exp_classic(wandb.config, dataset, model_cls, fold)
                results.append([test_acc, best_val_acc])
                if not keep_running:
                    break
            else:
                test_acc, best_val_acc, keep_running, fold_summary = run_exp_resource(wandb.config, dataset, model_cls, fold)
                results.append([test_acc, best_val_acc])
                fold_summaries.append(fold_summary)
                if not keep_running:
                    break

    result_scale = 1.0 if args.primary_metric in {"mae", "mse"} else 100.0
    test_acc_mean, val_acc_mean = np.mean(results, axis=0) * result_scale
    test_acc_std = np.sqrt(np.var(results, axis=0)[0]) * result_scale

    wandb_results = {"test_acc": float(test_acc_mean), "val_acc": float(val_acc_mean), "test_acc_std": float(test_acc_std)}
    if args.primary_metric == "roc_auc":
        wandb_results.update({
            "test_roc_auc": float(test_acc_mean),
            "val_roc_auc": float(val_acc_mean),
            "test_roc_auc_std": float(test_acc_std),
        })
    elif args.primary_metric == "average_precision":
        wandb_results.update({
            "test_average_precision": float(test_acc_mean),
            "val_average_precision": float(val_acc_mean),
            "test_average_precision_std": float(test_acc_std),
        })
    elif args.primary_metric == "mae":
        wandb_results.update({
            "test_mae": float(test_acc_mean),
            "val_mae": float(val_acc_mean),
            "test_mae_std": float(test_acc_std),
        })
    elif args.primary_metric == "mse":
        wandb_results.update({
            "test_mse": float(test_acc_mean),
            "val_mse": float(val_acc_mean),
            "test_mse_std": float(test_acc_std),
        })
    wandb.log(wandb_results)

    # In resource mode, also log cross-fold FLOPs/time aggregates (extra keys)
    if resource_analysis:
        gflops_vals = []
        time_ms_vals = []
        for fs in fold_summaries:
            for k, v in fs.items():
                if k.endswith("_avg_gflops_per_epoch_profiler") and v is not None:
                    gflops_vals.append(float(v))
                if k.endswith("_avg_step_time_ms") and v is not None:
                    time_ms_vals.append(float(v))

        avg_gflops_10fold = float(np.mean(gflops_vals)) if len(gflops_vals) else None
        std_gflops_10fold = float(np.std(gflops_vals)) if len(gflops_vals) else None
        avg_time_ms_10fold = float(np.mean(time_ms_vals)) if len(time_ms_vals) else None
        std_time_ms_10fold = float(np.std(time_ms_vals)) if len(time_ms_vals) else None

        wandb.log({
            "cv/avg_gflops_per_epoch_profiler_mean": avg_gflops_10fold,
            "cv/avg_gflops_per_epoch_profiler_std": std_gflops_10fold,
            "cv/avg_step_time_ms_mean": avg_time_ms_10fold,
            "cv/avg_step_time_ms_std": std_time_ms_10fold,
        })

        # store in summary too (nice in tables)
        wandb.run.summary["cv/avg_gflops_per_epoch_profiler_mean"] = avg_gflops_10fold
        wandb.run.summary["cv/avg_gflops_per_epoch_profiler_std"] = std_gflops_10fold
        wandb.run.summary["cv/avg_step_time_ms_mean"] = avg_time_ms_10fold
        wandb.run.summary["cv/avg_step_time_ms_std"] = std_time_ms_10fold

    wandb.finish()

    model_name = args.model if args.evectors == 0 else f"{args.model}+LP{args.evectors}"
    print(f"{model_name} on {args.dataset} | SHA: {sha}")
    metric_text = metric_label(args.primary_metric)
    print(f"Test {metric_text}: {test_acc_mean:.4f} +/- {test_acc_std:.4f} | Val {metric_text}: {val_acc_mean:.4f}")
