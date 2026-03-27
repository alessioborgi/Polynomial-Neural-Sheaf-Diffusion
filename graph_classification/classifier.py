from __future__ import annotations

from typing import Literal, NamedTuple, Optional

import torch
import torch.nn as nn
from torch_geometric.data import Data

from graph_classification.pooling import AttentionPooling, LateTokenSheafReadoutTransport, POOLING_FNS


class GraphStepOutput(NamedTuple):
    logits: torch.Tensor
    maps: torch.Tensor | None


class GraphClassifier(nn.Module):
    def __init__(
        self,
        model: nn.Module,
        hidden_channels: int,
        out_channels: int,
        pooling: Literal["mean", "max", "add", "attention"] = "mean",
    ):
        super().__init__()
        self.encoder = model
        self.pooling = pooling
        self.decoder = nn.Linear(hidden_channels, out_channels)

        if pooling in POOLING_FNS:
            self.pool = POOLING_FNS[pooling]
        elif pooling == "attention":
            self.pool = AttentionPooling(hidden_channels)
        else:
            raise ValueError(f"Unknown pooling method: {pooling}")

    def grouped_parameters(self):
        encoder_sheaf, encoder_other = self.encoder.grouped_parameters()
        pool_params = list(self.pool.parameters()) if isinstance(self.pool, nn.Module) else []
        other_params = list(encoder_other) + list(self.decoder.parameters()) + pool_params
        return encoder_sheaf, other_params

    def forward(self, data: Data) -> GraphStepOutput:
        batch = getattr(data, "batch", None)
        if batch is None:
            batch = torch.zeros(data.num_nodes, dtype=torch.long, device=data.x.device)
        node_embeddings, maps = self.encoder(data, return_node_embeddings=True, return_maps=True)
        graph_embeddings = self.pool(node_embeddings, batch)
        return GraphStepOutput(logits=self.decoder(graph_embeddings), maps=maps)


class SheafGraphClassifier(GraphClassifier):
    def __init__(
        self,
        model: nn.Module,
        out_channels: int,
        pooling: Literal["mean", "max", "add", "attention", "late_token"] = "late_token",
        transport_eps_whiten: float = 1e-4,
        transport_eps_eigh: float = 1e-6,
        transport_proper_rot: bool = True,
        transport_hidden_dim: Optional[int] = None,
    ):
        hidden_dim = model.hidden_dim
        stalk_dim = getattr(model, "final_d", getattr(model, "d", 1))
        channel_dim = getattr(model, "hidden_channels", hidden_dim // max(stalk_dim, 1))
        decoder_input_dim = channel_dim if pooling == "late_token" else hidden_dim

        super().__init__(
            model=model,
            hidden_channels=decoder_input_dim,
            out_channels=out_channels,
            pooling="mean" if pooling == "late_token" else pooling,
        )

        if pooling == "late_token":
            self.pooling = pooling
            self.pool = LateTokenSheafReadoutTransport(
                stalk_dim=stalk_dim,
                channel_dim=channel_dim,
                hidden_dim=transport_hidden_dim,
                eps_whiten=transport_eps_whiten,
                eps_eigh=transport_eps_eigh,
                proper_rot=transport_proper_rot,
            )
