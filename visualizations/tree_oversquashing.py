#!/usr/bin/env python3
"""
Tree-NeighborsMatch oversquashing benchmark.

This script reproduces the synthetic binary-tree task from:
  "On the Bottleneck of Graph Neural Networks and its Practical Implications"
and makes it easy to run the same task on the sheaf models in this repository.

The task setup mirrors the original `tech-srl/bottleneck` repository:
  - complete binary tree of depth r
  - root node stores a queried key
  - each leaf stores a (key, value) pair
  - the graph label is the value paired with the queried key
  - self-loops are added

By default, the script runs the three discrete sheaf families already present
in this repo and plots test accuracy as a function of tree depth.
"""

from __future__ import annotations

import argparse
import csv
import itertools
import math
import os
import random
import sys
from dataclasses import dataclass
from typing import Dict, Iterable, List, Sequence, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.optim.lr_scheduler import ReduceLROnPlateau
from torch_geometric.data import Data
from torch_geometric.loader import DataLoader
from torch_geometric.nn import GATConv, GCNConv, GINConv, GatedGraphConv
from torch_geometric.utils import add_remaining_self_loops, to_undirected

THIS_DIR = os.path.dirname(os.path.abspath(__file__))
REPO_ROOT = os.path.abspath(os.path.join(THIS_DIR, ".."))
if REPO_ROOT not in sys.path:
    sys.path.append(REPO_ROOT)

from models.disc_models import (  # noqa: E402
    BernNet,
    ChebNet,
    ChebNetV2,
    DiscreteBundleSheafDiffusion,
    DiscreteBundleSheafDiffusionPolynomial,
    DiscreteDiagSheafDiffusion,
    DiscreteDiagSheafDiffusionPolynomial,
    DiscreteGeneralSheafDiffusion,
    DiscreteGeneralSheafDiffusionPolynomial,
    PolySpecGNN,
)


MODEL_LABELS = {
    "gcn": "GCN",
    "gat": "GAT",
    "gin": "GIN",
    "ggnn": "GGNN",
    "diag_sheaf": "DiagSheaf",
    "bundle_sheaf": "BundleSheaf",
    "general_sheaf": "GeneralSheaf",
    "diag_poly": "DiagPolySheaf",
    "bundle_poly": "BundlePolySheaf",
    "general_poly": "GeneralPolySheaf",
    "ChebNet": "ChebNet",
    "ChebNetV2": "ChebNetV2",
    "BerNet": "BerNet",
    "PolySpecGNN": "PolySpecGNN",
    "DiagSheaf": "DiagSheaf",
    "BundleSheaf": "BundleSheaf",
    "GeneralSheaf": "GeneralSheaf",
    "PolyDiagSheaf": "PolyDiagSheaf",
    "PolyBundleSheaf": "PolyBundleSheaf",
    "PolyGeneralSheaf": "PolyGeneralSheaf",
}

MODEL_ALIASES = {
    "DiagSheaf": "diag_sheaf",
    "BundleSheaf": "bundle_sheaf",
    "GeneralSheaf": "general_sheaf",
    "PolyDiagSheaf": "diag_poly",
    "PolyBundleSheaf": "bundle_poly",
    "PolyGeneralSheaf": "general_poly",
}

CLASSIC_BATCH_SIZE_OVERRIDES = {
    "gcn": {2: 64, 3: 64, 4: 1024, 5: 1024, 6: 1024, 7: 2048, 8: 1024},
    "gat": {2: 64, 3: 64, 4: 1024, 5: 1024, 6: 1024, 7: 1024, 8: 1024},
    "gin": {2: 64, 3: 64, 4: 1024, 5: 1024, 6: 1024, 7: 1024, 8: 1024},
    "ggnn": {2: 64, 3: 64, 4: 1024, 5: 1024, 6: 1024, 7: 1024, 8: 512},
}

CLASSIC_ACCUM_GRAD_OVERRIDES = {
    "gcn": {8: 2},
    "ggnn": {7: 2, 8: 4},
}


def set_seed(seed: int) -> None:
    random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def ensure_dir(path: str) -> str:
    os.makedirs(path, exist_ok=True)
    return path


class TreeDatasetBuilder:
    def __init__(self, depth: int):
        self.depth = int(depth)
        self.num_nodes, self.edges, self.leaf_indices = self._create_blank_tree()

    def _add_child_edges(self, cur_node: int, max_node: int) -> Tuple[List[List[int]], List[int]]:
        edges: List[List[int]] = []
        leaf_indices: List[int] = []
        stack = [(cur_node, max_node)]
        while stack:
            cur_node, max_node = stack.pop()
            if cur_node == max_node:
                leaf_indices.append(cur_node)
                continue
            left_child = cur_node + 1
            right_child = cur_node + 1 + ((max_node - cur_node) // 2)
            edges.append([left_child, cur_node])
            edges.append([right_child, cur_node])
            stack.append((right_child, max_node))
            stack.append((left_child, right_child - 1))
        return edges, leaf_indices

    def _create_blank_tree(self) -> Tuple[int, List[List[int]], List[int]]:
        max_node_id = (2 ** (self.depth + 1)) - 2
        edges, leaf_indices = self._add_child_edges(cur_node=0, max_node=max_node_id)
        return max_node_id + 1, edges, leaf_indices

    def create_edge_index(self, add_self_loops_flag: bool = True) -> torch.Tensor:
        edge_index = torch.tensor(self.edges, dtype=torch.long).t().contiguous()
        edge_index = to_undirected(edge_index, num_nodes=self.num_nodes)
        if add_self_loops_flag:
            edge_index, _ = add_remaining_self_loops(edge_index)
        return edge_index


class DictionaryLookupDataset(TreeDatasetBuilder):
    def __init__(self, depth: int, seed: int, num_permutations: int = 1000, max_examples: int = 32000):
        super().__init__(depth)
        self.seed = int(seed)
        self.num_permutations = int(num_permutations)
        self.max_examples = int(max_examples)
        self.num_leaves = len(self.leaf_indices)

    def get_combinations(self) -> Iterable[Tuple[int, Sequence[int]]]:
        num_leaves = self.num_leaves
        per_depth_num_permutations = min(
            self.num_permutations,
            math.factorial(num_leaves),
            self.max_examples // max(num_leaves, 1),
        )

        py_rng = random.Random(self.seed)

        if self.depth > 3:
            permutations = [
                tuple(py_rng.sample(range(1, num_leaves + 1), k=num_leaves))
                for _ in range(per_depth_num_permutations)
            ]
        else:
            all_perms = list(itertools.permutations(range(1, num_leaves + 1)))
            sample_size = min(self.num_permutations, math.factorial(num_leaves))
            permutations = py_rng.sample(all_perms, sample_size)

        return itertools.chain.from_iterable(
            zip(range(1, num_leaves + 1), itertools.repeat(perm))
            for perm in permutations
        )

    def get_nodes_features(self, combination: Tuple[int, Sequence[int]]) -> List[Tuple[int, int]]:
        selected_key, values = combination
        nodes: List[Tuple[int, int]] = [(selected_key, 0)]
        for node_id in range(1, self.num_nodes):
            if node_id in self.leaf_indices:
                leaf_num = self.leaf_indices.index(node_id)
                nodes.append((leaf_num + 1, int(values[leaf_num])))
            else:
                nodes.append((0, 0))
        return nodes

    def label(self, combination: Tuple[int, Sequence[int]]) -> int:
        selected_key, values = combination
        return int(values[selected_key - 1])

    def dims(self) -> Tuple[int, int]:
        return self.num_leaves, self.num_leaves

    def generate_data(self, train_fraction: float, add_self_loops_flag: bool = True) -> Tuple[List[Data], List[Data], int, int]:
        data_list: List[Data] = []
        edge_index = self.create_edge_index(add_self_loops_flag=add_self_loops_flag)
        root_mask = torch.tensor([True] + [False] * (self.num_nodes - 1), dtype=torch.bool)
        for combination in self.get_combinations():
            nodes = torch.tensor(self.get_nodes_features(combination), dtype=torch.long)
            label = self.label(combination)
            data_list.append(
                Data(
                    x=nodes,
                    edge_index=edge_index,
                    root_mask=root_mask,
                    y=torch.tensor(label, dtype=torch.long),
                )
            )

        dim0, out_dim = self.dims()
        grouped: Dict[int, List[Data]] = {}
        for data in data_list:
            grouped.setdefault(int(data.y.item()), []).append(data)

        py_rng = random.Random(self.seed)
        train_data: List[Data] = []
        test_data: List[Data] = []
        for label_examples in grouped.values():
            label_examples = list(label_examples)
            py_rng.shuffle(label_examples)
            num_train = int(round(train_fraction * len(label_examples)))
            num_train = min(max(num_train, 1), len(label_examples) - 1)
            train_data.extend(label_examples[:num_train])
            test_data.extend(label_examples[num_train:])

        py_rng.shuffle(train_data)
        py_rng.shuffle(test_data)
        return train_data, test_data, dim0, out_dim


class RootTaskClassicModel(nn.Module):
    def __init__(self, model_name: str, dim0: int, hidden_dim: int, out_dim: int, num_layers: int):
        super().__init__()
        self.model_name = model_name
        self.hidden_dim = int(hidden_dim)
        self.num_layers = int(num_layers)
        self.key_embed = nn.Embedding(num_embeddings=dim0 + 1, embedding_dim=hidden_dim)
        self.value_embed = nn.Embedding(num_embeddings=dim0 + 1, embedding_dim=hidden_dim)
        self.layers = nn.ModuleList()

        for layer_idx in range(self.num_layers):
            in_dim = hidden_dim
            if model_name == "gcn":
                layer = GCNConv(in_dim, hidden_dim)
            elif model_name == "gat":
                layer = GATConv(in_dim, hidden_dim // 4, heads=4)
            elif model_name == "gin":
                layer = GINConv(
                    nn.Sequential(
                        nn.Linear(in_dim, hidden_dim),
                        nn.BatchNorm1d(hidden_dim),
                        nn.ReLU(),
                        nn.Linear(hidden_dim, hidden_dim),
                        nn.BatchNorm1d(hidden_dim),
                        nn.ReLU(),
                    )
                )
            elif model_name == "ggnn":
                layer = GatedGraphConv(out_channels=hidden_dim, num_layers=1)
            else:
                raise ValueError(f"Unsupported classic model '{model_name}'.")
            self.layers.append(layer)
        self.out_layer = nn.Linear(hidden_dim, out_dim + 1, bias=False)

    def forward(self, batch: Data) -> torch.Tensor:
        x_long = batch.x.long()
        x = self.key_embed(x_long[:, 0]) + self.value_embed(x_long[:, 1])
        for layer in self.layers:
            new_x = layer(x, batch.edge_index)
            x = x + F.relu(new_x)
        return self.out_layer(x[batch.root_mask])

    @staticmethod
    def loss_fn(logits: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        return F.cross_entropy(logits, target)


class RootTaskSheafModel(nn.Module):
    def __init__(
        self,
        model_name: str,
        edge_index: torch.Tensor,
        dim0: int,
        out_dim: int,
        hidden_channels: int,
        layers: int,
        d: int,
        dropout: float,
        device: torch.device,
        poly_layers_k: int,
        polynomial_type: str,
        lambda_max_choice: str,
        orth: str,
    ):
        super().__init__()
        add_hp = False
        add_lp = False
        final_d = int(d) + int(add_hp) + int(add_lp)
        input_dim = final_d * int(hidden_channels)

        self.key_embed = nn.Embedding(num_embeddings=dim0 + 1, embedding_dim=input_dim)
        self.value_embed = nn.Embedding(num_embeddings=dim0 + 1, embedding_dim=input_dim)

        model_table = {
            "diag_sheaf": DiscreteDiagSheafDiffusion,
            "bundle_sheaf": DiscreteBundleSheafDiffusion,
            "general_sheaf": DiscreteGeneralSheafDiffusion,
            "diag_poly": DiscreteDiagSheafDiffusionPolynomial,
            "bundle_poly": DiscreteBundleSheafDiffusionPolynomial,
            "general_poly": DiscreteGeneralSheafDiffusionPolynomial,
        }
        model_cls = model_table[model_name]

        cfg = dict(
            d=int(d),
            layers=int(layers),
            hidden_channels=int(hidden_channels),
            input_dim=input_dim,
            output_dim=int(out_dim) + 1,
            graph_size=int(edge_index.max().item()) + 1 if edge_index.numel() else 0,
            use_embedding=False,
            use_act=True,
            second_linear=False,
            nonlinear=True,
            linear=False,
            sparse_learner=False,
            rotation_learner=False,
            time_dep=False,
            input_dropout=0.0,
            dropout=float(dropout),
            sheaf_dropout=float(dropout),
            normalised=True,
            deg_normalised=False,
            add_hp=add_hp,
            add_lp=add_lp,
            left_weights=True,
            right_weights=True,
            edge_weights=True,
            use_edge_weights=True,
            orth=orth,
            orth_trans=orth,
            use_epsilons=True,
            lr=0.001,
            maps_lr=None,
            weight_decay=0.0,
            sheaf_decay=0.0,
            polynomial_type=polynomial_type,
            poly_layers_K=int(poly_layers_k),
            gegenbauer_lambda=1.0,
            jacobi_alpha=0.0,
            jacobi_beta=0.0,
            lambda_max_choice=lambda_max_choice,
            sheaf_act="tanh",
            task="node_classification",
            cuda=0,
            device=str(device),
        )
        self.sheaf = model_cls(edge_index, cfg)

    def forward(self, batch: Data) -> torch.Tensor:
        x_long = batch.x.long()
        x = self.key_embed(x_long[:, 0]) + self.value_embed(x_long[:, 1])
        embedded_batch = batch.clone()
        embedded_batch.x = x
        return self.sheaf(embedded_batch)[embedded_batch.root_mask]

    @staticmethod
    def loss_fn(log_probs: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        return F.nll_loss(log_probs, target)


class RootTaskRepoNodeModel(nn.Module):
    def __init__(
        self,
        model_name: str,
        edge_index: torch.Tensor,
        dim0: int,
        out_dim: int,
        hidden_channels: int,
        layers: int,
        dropout: float,
        device: torch.device,
        poly_layers_k: int,
    ):
        super().__init__()
        self.key_embed = nn.Embedding(num_embeddings=dim0 + 1, embedding_dim=hidden_channels)
        self.value_embed = nn.Embedding(num_embeddings=dim0 + 1, embedding_dim=hidden_channels)

        model_table = {
            "ChebNet": ChebNet,
            "ChebNetV2": ChebNetV2,
            "BerNet": BernNet,
            "PolySpecGNN": PolySpecGNN,
        }
        model_cls = model_table[model_name]
        cfg = dict(
            graph_size=int(edge_index.max().item()) + 1 if edge_index.numel() else 0,
            device=str(device),
            input_dim=int(hidden_channels),
            hidden_channels=int(hidden_channels),
            output_dim=int(out_dim) + 1,
            layers=int(layers),
            input_dropout=0.0,
            dropout=float(dropout),
            poly_layers_K=int(poly_layers_k),
            chebyshev_layers_K=int(poly_layers_k),
            task="node_classification",
        )
        self.model = model_cls(edge_index, cfg)

    def forward(self, batch: Data) -> torch.Tensor:
        x_long = batch.x.long()
        x = self.key_embed(x_long[:, 0]) + self.value_embed(x_long[:, 1])
        embedded_batch = batch.clone()
        embedded_batch.x = x
        return self.model(embedded_batch)[embedded_batch.root_mask]

    @staticmethod
    def loss_fn(log_probs: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        return F.nll_loss(log_probs, target)


@dataclass
class RunSummary:
    depth: int
    model: str
    label: str
    train_acc: float
    test_acc: float
    best_epoch: int
    num_layers: int
    batch_size: int
    accum_grad: int


def pick_batch_size(model_name: str, depth: int, explicit_batch_size: int | None) -> int:
    resolved_name = MODEL_ALIASES.get(model_name, model_name)
    if "sheaf" in resolved_name or resolved_name in {"ChebNet", "ChebNetV2", "BerNet", "PolySpecGNN"}:
        return 1
    if explicit_batch_size is not None:
        return int(explicit_batch_size)
    return CLASSIC_BATCH_SIZE_OVERRIDES.get(model_name, {}).get(depth, 256)


def pick_accum_grad(model_name: str, depth: int, explicit_accum_grad: int | None) -> int:
    if explicit_accum_grad is not None:
        return int(explicit_accum_grad)
    return CLASSIC_ACCUM_GRAD_OVERRIDES.get(model_name, {}).get(depth, 1)


def build_model(
    model_name: str,
    train_graphs: Sequence[Data],
    dim0: int,
    out_dim: int,
    num_layers: int,
    args: argparse.Namespace,
    device: torch.device,
) -> nn.Module:
    resolved_name = MODEL_ALIASES.get(model_name, model_name)

    if resolved_name in {"gcn", "gat", "gin", "ggnn"}:
        model = RootTaskClassicModel(
            model_name=resolved_name,
            dim0=dim0,
            hidden_dim=args.hidden_dim,
            out_dim=out_dim,
            num_layers=num_layers,
        )
    elif resolved_name in {"ChebNet", "ChebNetV2", "BerNet", "PolySpecGNN"}:
        model = RootTaskRepoNodeModel(
            model_name=resolved_name,
            edge_index=train_graphs[0].edge_index,
            dim0=dim0,
            out_dim=out_dim,
            hidden_channels=args.hidden_channels,
            layers=num_layers,
            dropout=args.dropout,
            device=device,
            poly_layers_k=args.poly_layers_k,
        )
    else:
        model = RootTaskSheafModel(
            model_name=resolved_name,
            edge_index=train_graphs[0].edge_index,
            dim0=dim0,
            out_dim=out_dim,
            hidden_channels=args.hidden_channels,
            layers=num_layers,
            d=args.d,
            dropout=args.dropout,
            device=device,
            poly_layers_k=args.poly_layers_k,
            polynomial_type=args.polynomial_type,
            lambda_max_choice=args.lambda_max_choice,
            orth=args.orth,
        )
    return model.to(device)


def evaluate_model(model: nn.Module, loader: DataLoader, device: torch.device) -> float:
    model.eval()
    total_correct = 0
    total_examples = 0
    with torch.no_grad():
        for batch in loader:
            batch = batch.to(device)
            logits = model(batch)
            pred = logits.argmax(dim=-1)
            target = batch.y.view(-1)
            total_correct += int((pred == target).sum().item())
            total_examples += int(target.numel())
    return total_correct / max(total_examples, 1)


def train_one_depth(
    model_name: str,
    depth: int,
    args: argparse.Namespace,
    device: torch.device,
) -> RunSummary:
    resolved_name = MODEL_ALIASES.get(model_name, model_name)
    dataset = DictionaryLookupDataset(
        depth=depth,
        seed=args.seed,
        num_permutations=args.num_permutations,
        max_examples=args.max_examples,
    )
    add_self_loops_flag = resolved_name in {"gcn", "gat", "gin", "ggnn"}
    train_graphs, test_graphs, dim0, out_dim = dataset.generate_data(
        train_fraction=args.train_fraction,
        add_self_loops_flag=add_self_loops_flag,
    )
    num_layers = args.num_layers if args.num_layers is not None else depth + 1

    model = build_model(
        model_name=model_name,
        train_graphs=train_graphs,
        dim0=dim0,
        out_dim=out_dim,
        num_layers=num_layers,
        args=args,
        device=device,
    )

    batch_size = pick_batch_size(model_name, depth, args.batch_size)
    accum_grad = pick_accum_grad(model_name, depth, args.accum_grad)

    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    scheduler = ReduceLROnPlateau(optimizer, mode="max", threshold_mode="abs", factor=0.5, patience=10)
    test_loader = DataLoader(test_graphs, batch_size=batch_size, shuffle=False, num_workers=args.loader_workers)

    best_train_acc = 0.0
    best_test_acc = 0.0
    best_epoch = 0
    epochs_without_improvement = 0

    rounds = max(1, args.max_epochs // args.eval_every)
    for round_idx in range(1, rounds + 1):
        model.train()
        repeated_train = list(train_graphs) * args.eval_every
        train_loader = DataLoader(
            repeated_train,
            batch_size=batch_size,
            shuffle=True,
            num_workers=args.loader_workers,
        )

        total_loss = 0.0
        total_examples = 0
        total_correct = 0
        optimizer.zero_grad(set_to_none=True)

        for batch_idx, batch in enumerate(train_loader, start=1):
            batch = batch.to(device)
            logits = model(batch)
            target = batch.y.view(-1)
            loss = model.loss_fn(logits, target)
            total_loss += float(loss.item()) * int(target.numel())
            total_examples += int(target.numel())
            total_correct += int((logits.argmax(dim=-1) == target).sum().item())

            (loss / accum_grad).backward()
            if batch_idx % accum_grad == 0:
                optimizer.step()
                optimizer.zero_grad(set_to_none=True)

        if len(train_loader) % accum_grad != 0:
            optimizer.step()
            optimizer.zero_grad(set_to_none=True)

        train_acc = total_correct / max(total_examples, 1)
        test_acc = evaluate_model(model, test_loader, device)
        scheduler.step(train_acc)

        improved = train_acc > best_train_acc + 1e-4 if args.stop == "train" else test_acc > best_test_acc + 1e-4
        if improved:
            best_train_acc = train_acc
            best_test_acc = test_acc
            best_epoch = round_idx * args.eval_every
            epochs_without_improvement = 0
        else:
            epochs_without_improvement += 1

        avg_loss = total_loss / max(total_examples, 1)
        lr_now = optimizer.param_groups[0]["lr"]
        print(
            f"[{MODEL_LABELS[model_name]}][r={depth}] "
            f"epoch={round_idx * args.eval_every} lr={lr_now:.6f} "
            f"train_loss={avg_loss:.6f} train_acc={train_acc:.4f} test_acc={test_acc:.4f}"
        )

        stop_value = best_train_acc if args.stop == "train" else best_test_acc
        if stop_value == 1.0:
            break
        if epochs_without_improvement >= args.patience:
            break

    return RunSummary(
        depth=depth,
        model=model_name,
        label=MODEL_LABELS[model_name],
        train_acc=float(best_train_acc),
        test_acc=float(best_test_acc),
        best_epoch=int(best_epoch),
        num_layers=int(num_layers),
        batch_size=int(batch_size),
        accum_grad=int(accum_grad),
    )


def write_results_csv(path: str, rows: Sequence[RunSummary]) -> None:
    with open(path, "w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(
            ["depth", "model", "label", "train_acc", "test_acc", "best_epoch", "num_layers", "batch_size", "accum_grad"]
        )
        for row in rows:
            writer.writerow(
                [
                    row.depth,
                    row.model,
                    row.label,
                    row.train_acc,
                    row.test_acc,
                    row.best_epoch,
                    row.num_layers,
                    row.batch_size,
                    row.accum_grad,
                ]
            )


def plot_results(path: str, rows: Sequence[RunSummary], title: str) -> None:
    try:
        import matplotlib.pyplot as plt
    except Exception:
        print("[warn] matplotlib is unavailable; skipping plot generation.")
        return

    grouped: Dict[str, List[RunSummary]] = {}
    for row in rows:
        grouped.setdefault(row.model, []).append(row)

    plt.figure(figsize=(8.5, 5.0))
    for model_name, model_rows in grouped.items():
        ordered = sorted(model_rows, key=lambda item: item.depth)
        xs = [item.depth for item in ordered]
        ys = [item.test_acc for item in ordered]
        plt.plot(xs, ys, marker="o", linewidth=2, label=MODEL_LABELS[model_name])
        for x, y in zip(xs, ys):
            plt.text(x, y, f"{y:.2f}", fontsize=8, ha="center", va="bottom")

    plt.xlabel("r (tree depth)")
    plt.ylabel("Acc.")
    plt.ylim(0.0, 1.02)
    plt.xticks(sorted({row.depth for row in rows}))
    plt.grid(True, linestyle="--", linewidth=0.5, alpha=0.6)
    plt.legend()
    plt.title(title)
    plt.tight_layout()
    plt.savefig(path, dpi=180)
    plt.close()


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Tree-NeighborsMatch oversquashing benchmark")
    parser.add_argument("--out_dir", type=str, default="visualizations/figures/tree_oversquashing")
    parser.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--depths", type=int, nargs="+", default=[2, 3, 4, 5, 6, 7, 8])
    parser.add_argument(
        "--models",
        type=str,
        nargs="+",
        default=["DiagSheaf", "BundleSheaf", "GeneralSheaf"],
        choices=list(MODEL_LABELS.keys()),
    )
    parser.add_argument("--seed", type=int, default=11)
    parser.add_argument("--train_fraction", type=float, default=0.8)
    parser.add_argument("--num_permutations", type=int, default=1000)
    parser.add_argument("--max_examples", type=int, default=32000)

    parser.add_argument("--hidden_dim", type=int, default=32, help="Hidden width for classic GNN baselines.")
    parser.add_argument("--hidden_channels", type=int, default=16, help="Channel width for sheaf models.")
    parser.add_argument("--d", type=int, default=2, help="Sheaf fiber dimension.")
    parser.add_argument("--num_layers", type=int, default=None, help="If unset, uses depth + 1.")
    parser.add_argument("--dropout", type=float, default=0.0)
    parser.add_argument("--lr", type=float, default=0.001)
    parser.add_argument("--weight_decay", type=float, default=0.0)
    parser.add_argument("--max_epochs", type=int, default=50000)
    parser.add_argument("--eval_every", type=int, default=100)
    parser.add_argument("--patience", type=int, default=20)
    parser.add_argument("--stop", type=str, choices=["train", "test"], default="train")
    parser.add_argument("--batch_size", type=int, default=None)
    parser.add_argument("--accum_grad", type=int, default=None)
    parser.add_argument("--loader_workers", type=int, default=0)

    parser.add_argument("--poly_layers_k", type=int, default=10)
    parser.add_argument("--polynomial_type", type=str, default="ChebyshevType1")
    parser.add_argument("--lambda_max_choice", type=str, default="analytic", choices=["analytic", "iterative"])
    parser.add_argument("--orth", type=str, default="householder", choices=["matrix_exp", "cayley", "householder", "euler"])
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    ensure_dir(args.out_dir)
    set_seed(args.seed)
    device = torch.device(args.device)

    all_rows: List[RunSummary] = []
    for model_name in args.models:
        for depth in args.depths:
            set_seed(args.seed)
            summary = train_one_depth(model_name=model_name, depth=depth, args=args, device=device)
            all_rows.append(summary)

    csv_path = os.path.join(args.out_dir, "tree_oversquashing_results.csv")
    png_path = os.path.join(args.out_dir, "tree_oversquashing_accuracy.png")
    write_results_csv(csv_path, all_rows)
    plot_results(
        path=png_path,
        rows=all_rows,
        title="Tree-NeighborsMatch Accuracy vs Tree Depth",
    )

    print(f"[save] results -> {csv_path}")
    print(f"[save] plot -> {png_path}")


if __name__ == "__main__":
    main()
