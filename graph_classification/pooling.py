from typing import Optional

import torch
import torch.nn as nn
from torch_geometric.nn import global_add_pool, global_max_pool, global_mean_pool
from torch_scatter import scatter_add, scatter_softmax

from utils.linalg import batched_inv_sqrt_spd, batched_procrustes_align


class AttentionPooling(nn.Module):
    def __init__(self, in_channels: int, hidden_channels: Optional[int] = None):
        super().__init__()
        hidden = hidden_channels or in_channels
        self.score = nn.Sequential(
            nn.Linear(in_channels, hidden),
            nn.GELU(),
            nn.Linear(hidden, 1),
        )

    def forward(self, x: torch.Tensor, batch: torch.Tensor) -> torch.Tensor:
        scores = self.score(x).squeeze(-1)
        weights = scatter_softmax(scores, batch)
        return scatter_add(x * weights.unsqueeze(-1), batch, dim=0)


class LateTokenSheafReadoutTransport(nn.Module):
    def __init__(
        self,
        stalk_dim: int,
        channel_dim: int,
        hidden_dim: Optional[int] = None,
        eps_whiten: float = 1e-4,
        eps_eigh: float = 1e-6,
        proper_rot: bool = True,
    ):
        super().__init__()
        self.stalk_dim = stalk_dim
        self.channel_dim = channel_dim
        self.eps_whiten = eps_whiten
        self.eps_eigh = eps_eigh
        self.proper_rot = proper_rot

        hidden = hidden_dim or channel_dim
        self.anchor = nn.Parameter(torch.zeros(stalk_dim, channel_dim))
        nn.init.normal_(self.anchor, std=0.02)

        self.score = nn.Sequential(
            nn.Linear(channel_dim, hidden),
            nn.GELU(),
            nn.Linear(hidden, 1),
        )

        self.token = nn.Parameter(torch.zeros(1, stalk_dim, channel_dim))
        nn.init.normal_(self.token, std=0.02)
        self.collect = nn.Sequential(
            nn.Linear(channel_dim * 2, channel_dim),
            nn.GELU(),
            nn.Linear(channel_dim, channel_dim),
        )
        self.layer_norm = nn.LayerNorm(channel_dim)

    def forward(self, node_embeddings: torch.Tensor, batch: Optional[torch.Tensor]) -> torch.Tensor:
        if batch is None:
            batch = node_embeddings.new_zeros(node_embeddings.size(0), dtype=torch.long)

        if node_embeddings.dim() == 2:
            n, feat_dim = node_embeddings.shape
            expected = self.stalk_dim * self.channel_dim
            if feat_dim != expected:
                raise ValueError(f"Expected node embeddings with size {expected}, got {feat_dim}.")
            stalk_embeddings = node_embeddings.reshape(n, self.stalk_dim, self.channel_dim)
        elif node_embeddings.dim() == 3:
            stalk_embeddings = node_embeddings
        else:
            raise ValueError(f"Unexpected node embedding shape {tuple(node_embeddings.shape)}.")

        eye = torch.eye(self.stalk_dim, device=stalk_embeddings.device, dtype=stalk_embeddings.dtype).unsqueeze(0)
        gram = stalk_embeddings @ stalk_embeddings.transpose(1, 2) + self.eps_whiten * eye
        gram_inv_sqrt = batched_inv_sqrt_spd(gram, eps=self.eps_eigh)
        whitened = gram_inv_sqrt @ stalk_embeddings
        aligned = batched_procrustes_align(whitened, self.anchor, proper=self.proper_rot)

        invariants = (whitened ** 2).sum(dim=1)
        scores = self.score(invariants).squeeze(-1)
        weights = scatter_softmax(scores, batch)
        pooled = scatter_add(aligned * weights[:, None, None], batch, dim=0)

        token = self.token.expand(pooled.size(0), -1, -1)
        updated = self.layer_norm(self.collect(torch.cat([token, pooled], dim=-1)))
        return (updated ** 2).sum(dim=1)


POOLING_FNS = {
    "mean": global_mean_pool,
    "max": global_max_pool,
    "add": global_add_pool,
}
