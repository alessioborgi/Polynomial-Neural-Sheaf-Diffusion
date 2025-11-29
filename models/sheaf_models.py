# Copyright 2022 Twitter, Inc.
# SPDX-License-Identifier: Apache-2.0

import torch
import torch.nn.functional as F
import numpy as np
import torch_sparse

from typing import Tuple
from abc import abstractmethod
from torch import nn
from lib import laplace as lap
from models import laplacian_builders as lb


class SheafLearner(nn.Module):
    """Base model that learns a sheaf from the features and the graph structure."""

    def __init__(self):
        super(SheafLearner, self).__init__()
        self.L = None

    @abstractmethod         # Must be overridden by subclasses.
    def forward(self, x, edge_index, **kwargs):
        """kwargs may contain:
           - pos: (N, n) node coordinates (used only through E(n)-invariants)
           - node_scalars: (N, S) gauge-invariant scalars
           - maps, diff_strength, ... (kept for opinion dynamics variants)
        """
        raise NotImplementedError()

    def set_L(self, weights):
        self.L = weights.clone().detach()


class LocalConcatSheafLearner(SheafLearner):
    """
    Fully unified learner. Works for arbitrary node feature shapes:
        [N, F]  or  [N, d, C]  or  [N, d1, d2, ...]
    by flattening each node's features into a single vector.
    """

    def __init__(self,
                 out_shape: Tuple[int, ...],
                 sheaf_act: str = "tanh"):
        super().__init__()

        assert len(out_shape) in [1, 2]
        self.out_shape = out_shape
        self.linear = None   # lazy initialized based on flattened dim

        if sheaf_act == "id":
            self.act = lambda x: x
        elif sheaf_act == "tanh":
            self.act = torch.tanh
        elif sheaf_act == "elu":
            self.act = F.elu
        elif sheaf_act == "relu":
            self.act = F.relu
        elif sheaf_act == "sigmoid":
            self.act = torch.sigmoid
        else:
            raise ValueError(f"Unsupported activation {sheaf_act}")

    def _lazy_init(self, x: torch.Tensor):
        # flatten *all* non-batch dimensions → [N, F_total]
        F_total = x[0].numel()
        in_dim = 2 * F_total
        out_dim = int(np.prod(self.out_shape))

        self.linear = torch.nn.Linear(in_dim, out_dim, bias=False)

    def forward(self, x, edge_index, **kwargs):

        # flatten to [N, F_total]
        x_flat = x.reshape(x.size(0), -1)

        # lazy initialize on first forward
        if self.linear is None:
            self._lazy_init(x)

        row, col = edge_index

        # gather endpoint feature vectors
        x_row = x_flat[row]   # [E, F_total]
        x_col = x_flat[col]   # [E, F_total]

        # concatenate
        x_cat = torch.cat([x_row, x_col], dim=-1)  # [E, 2F_total]

        # linear + activation
        maps = self.linear(x_cat)
        maps = self.act(maps)

        # reshape to desired sheaf map shape
        if len(self.out_shape) == 2:
            return maps.view(-1, self.out_shape[0], self.out_shape[1])
        else:
            return maps.view(-1, self.out_shape[0])



class AttentionSheafLearner(SheafLearner):
    '''
        Sheaf Learner that uses attention to compute the sheaf maps. 
        For each edge, it will learn a d x d matrix using concatenated node features and a linear layer. 

        - Why attention?
            Here, for each edge, you are producing a learned weight matrix via softmax—each row acts like an 
            attention distribution over the output dimension.
            So, this is a generalization of attention: Instead of scalar attention weights (like in GAT), 
            you have a whole d x d matrix where each row is a softmax over d possible directions/values. 
            The matrix is "row-stochastic," i.e., each row sums to 1—just like attention distributions.
    '''

    def __init__(self, in_channels, d):
        super(AttentionSheafLearner, self).__init__()
        self.d = d
        self.linear1 = torch.nn.Linear(in_channels*2, d**2, bias=False)

    def forward(self, x, edge_index, **kwargs):

        # For each edge, concatenates the features of both nodes, passed though a linear layer, reshapes to [num_edges, d, d],
        # applies softmax row-wise to produce stochastic matrices, and returns the difference between identity and the softmax 
        # results: I - softmax(M), where M is the learned matrix for each edge. 
        row, col = edge_index
        x_row = torch.index_select(x, dim=0, index=row)
        x_col = torch.index_select(x, dim=0, index=col)
        maps = self.linear1(torch.cat([x_row, x_col], dim=1)).view(-1, self.d, self.d)

        id = torch.eye(self.d, device=edge_index.device, dtype=maps.dtype).unsqueeze(0)
        return id - torch.softmax(maps, dim=-1)



class EdgeWeightLearner(SheafLearner):
    """
        For each edge, learns a scalar edge weight from concatenated node features via a linear layer and sigmoid.
        It stores the "full" left-right edge indices for edge-to-edge computations.
    """

    def __init__(self, edge_index):
        super(EdgeWeightLearner, self).__init__()

        self.learner = LocalConcatSheafLearner(out_shape=(1,), sheaf_act="sigmoid")
        # Compute the full left-right index mapping for edge-to-edge computations.
        self.full_left_right_idx, _ = lap.compute_left_right_map_index(edge_index, full_matrix=True)

    def forward(self, x, edge_index, **kwargs):

        # First get raw edge scores from the generic learner
        w = self.learner(x, edge_index)      # shape [E, 1]

        # Partner-edge index map
        _, right_idx = self.full_left_right_idx

        # Multiply weight with the weight of its partner (reverse edge)
        w_partner = w.index_select(0, right_idx)
        return (w * w_partner)

    def update_edge_index(self, edge_index):
        ''' Updates the full left-right index mapping based on a new edge_index.'''
        self.full_left_right_idx, _ = lap.compute_left_right_map_index(edge_index, full_matrix=True)


class QuadraticFormSheafLearner(SheafLearner):
    """
        Learns m = prod(out_shape) quadratic forms on concatenated endpoint features.
        z_e = [x_u || x_v] in R^{2*in_channels}, output q_m(e) = z_e^T M_m z_e.
    """
    def __init__(self, in_channels: int, out_shape: Tuple[int]):
        super().__init__()
        assert len(out_shape) in [1, 2]
        self.out_shape = out_shape
        D2 = 2 * in_channels
        M0 = torch.eye(D2).unsqueeze(0)                           # (1, 2D, 2D)
        self.tensor = nn.Parameter(M0.repeat(int(np.prod(out_shape)), 1, 1))  # (m, 2D, 2D)

    def forward(self, x, edge_index, **_):
        row, col = edge_index
        x_row = torch.index_select(x, 0, row)
        x_col = torch.index_select(x, 0, col)
        z = torch.cat([x_row, x_col], dim=1)                      # (E, 2D)
        q = torch.einsum('ei,mij,ej->em', z, self.tensor, z)      # (E, m)
        q = torch.tanh(q)
        if len(self.out_shape) == 2:
            return q.view(-1, self.out_shape[0], self.out_shape[1])
        else:
            return q.view(-1, self.out_shape[0])


class RotationInvariantSheafLearner(SheafLearner):
    def __init__(self, d: int, hidden_channels: int, edge_index, graph_size, out_shape: Tuple[int, ...], time_dep: bool, transform = None, 
                 sheaf_act="tanh"):
        super(RotationInvariantSheafLearner, self).__init__()
        assert len(out_shape) in [1, 2]
        self.out_shape = out_shape
        self.d = d
        self.hidden_channels = hidden_channels
        self.linear1 = torch.nn.Linear(d*d, int(np.prod(out_shape)), bias=True)

        self.time_dep = time_dep
        self.left_right_idx, _ = lap.compute_left_right_map_index(edge_index)
        right_left_idx = torch.cat((self.left_right_idx[1].reshape(1,-1),self.left_right_idx[0].reshape(1,-1)),0)
        sheaf_edge_index_unsorted = torch.cat((self.left_right_idx,right_left_idx),1)
        self.graph_size = graph_size
        self.dual_laplacian_builder = lb.GeneralLaplacianBuilder(
            edge_index.shape[1],sheaf_edge_index_unsorted, d = self.d,
            normalised=False,deg_normalised = True, augmented=False)
        
        self.transform = transform

        if sheaf_act == 'id':
            self.act = lambda x: x
        elif sheaf_act == 'tanh':
            self.act = torch.tanh
        elif sheaf_act == 'elu':
            self.act = F.elu

    def forward(self, x, edge_index, Maps, **kwargs):

        if Maps == None or not self.time_dep:
            Maps2 = torch.eye(self.d).reshape(1,self.d,self.d).repeat(edge_index.shape[1],1,1).to(x.device)
        elif self.transform is not None:
            if self.transform == torch.diag:
                Maps2 = torch.stack([self.transform(map1) for map1 in Maps])
            else:
                Maps2 = self.transform(Maps)
        else:
            Maps2 = Maps
        xT = torch.index_select(torch.transpose(x.reshape(self.graph_size,-1,self.hidden_channels)[:,0:self.d,:], -2, -1), 
                                dim = 0, index = edge_index[0])
        OldMaps = torch.transpose(Maps2,-1,-2).reshape(-1,self.d)
        
        xTmaps = torch.cat((torch.index_select(xT,0,self.left_right_idx[0]),
                            torch.index_select(xT,0,self.left_right_idx[1])), 0)
        Lsheaf, _ = self.dual_laplacian_builder(xTmaps)
        node_edge_sims = 2*torch.transpose(torch_sparse.spmm(Lsheaf[0], Lsheaf[1], OldMaps.size(0), OldMaps.size(0), OldMaps).reshape((-1,self.d,self.d)),-2,-1)

        node_edge_sims = self.linear1(node_edge_sims.reshape(-1,self.d*self.d))
        maps = self.act(node_edge_sims)
        if len(self.out_shape) == 2:
            maps = maps.view(-1, self.out_shape[0], self.out_shape[1])
        else:
            maps = maps.view(-1, self.out_shape[0])
        return maps    