# Copyright 2022 Twitter, Inc.
# SPDX-License-Identifier: Apache-2.0

from operator import pos
import torch
import torch.nn.functional as F
import torch_sparse
import warnings
from typing import Optional
from torch import nn
from models.sheaf_base import SheafDiffusion
from models import laplacian_builders as lb
from models.sheaf_models import LocalConcatSheafLearner, EdgeWeightLearner, LocalConcatSheafLearnerVariant, OpinionDynamicsFixedSheaf, OpinionDynamicsSheafInitLearner, RotationInvariantSheafLearner
from lib import laplace as lap
from models.orthogonal import Orthogonal

from models.equivariant_linear import EquivariantFiberLinear
from models.sheaf_models import (
    EquivariantDiagonalSheafLearner,
    EquivariantGeneralSheafLearner,
    ENDiagSheafLearner,      # uses r^2
    ENBundleSheafLearner,    # Householder from r̂
    ENGeneralSheafLearner,   # a(r^2)P + b(r^2)(I-P)
    ENEdgeWeightLearner,     

)
 


class DiscreteDiagSheafDiffusion(SheafDiffusion):
    '''Discrete Sheaf Diffusion with diagonal-maps.'''

    def __init__(self, edge_index, args):
        super(DiscreteDiagSheafDiffusion, self).__init__(edge_index, args)
        assert args['d'] > 0

        # 1) Learnable Linear Maps definition. 
        # Learnable Linear map of size [hidden_channels, hidden_channels], sitting AFTER each graph convolution.
        # From left to right. 
        self.lin_right_weights = nn.ModuleList()
        # Learnable Linear map of size [hidden_channels, hidden_channels], sitting BEFORE each graph convolution.
        # From right to left.
        self.lin_left_weights = nn.ModuleList()

        self.batch_norms = nn.ModuleList()
        # Initialize the linear maps with orthogonal(right map) and identity(left map) weights.
        for i in range(self.layers):
            self.lin_right_weights.append(nn.Linear(self.hidden_channels, self.hidden_channels, bias=False))
            nn.init.orthogonal_(self.lin_right_weights[-1].weight.data)
        for i in range(self.layers):
            self.lin_left_weights.append(nn.Linear(self.final_d, self.final_d, bias=False))
            nn.init.eye_(self.lin_left_weights[-1].weight.data)
        
        # 2) Sheaf Learners Layers definition.
        self.sheaf_learners = nn.ModuleList()

        num_sheaf_learners = min(self.layers, self.layers if self.nonlinear else 1)
        for i in range(num_sheaf_learners):

            if self.sparse_learner:
                # Sparse: Learns per-edge diagonal maps via LocalConcat variant.
                self.sheaf_learners.append(LocalConcatSheafLearnerVariant(self.final_d,
                    self.hidden_channels, out_shape=(self.d,), sheaf_act=self.sheaf_act))
                
            elif self.rotation_learner:
                # Rotation-Invariant: Learns per-edge diagonal maps via RotationInvariantSheafLearner.
                self.sheaf_learners.append(RotationInvariantSheafLearner(self.d,
                                                                          self.hidden_channels,
                                                                          self.edge_index,
                                                                          self.graph_size,
                                                                          time_dep=self.time_dep,
                                                                          out_shape=(self.d,),
                                                                          transform = torch.diag,
                                                                          sheaf_act=self.sheaf_act))
            else:
                # Default: Learns per-edge diagonal maps via LocalConcatSheafLearner (concatenation+linear).
                self.sheaf_learners.append(LocalConcatSheafLearner(
                    self.hidden_dim, out_shape=(self.d,), sheaf_act=self.sheaf_act))
        
        # 3) Laplacian Builder definition.
        self.laplacian_builder = lb.DiagLaplacianBuilder(self.graph_size, edge_index, d=self.d,
                                                         normalised=self.normalised,
                                                         deg_normalised=self.deg_normalised,
                                                         add_hp=self.add_hp, add_lp=self.add_lp)
        
        # Given the per-edge diagonal maps of size (edges × d), we constructs a sparse graph Laplacian L where 
        # each edge weight is −map_i · map_j and the diagonal ensures row‐sums zero.
        self.epsilons = nn.ParameterList()
        for i in range(self.layers):
            self.epsilons.append(nn.Parameter(torch.zeros((self.final_d, 1)), requires_grad=args['use_epsilons']))  # epsilon[layer] parametrizes the residual update: x^{t+1} = (1 + tanh(epsilon)) x^{t} - L*x^{t}  .

        #self.lin_alt1 = nn.Linear(self.input_dim,self.hidden_channels+self.d)
        #self.lin_alt2 = nn.Linear(self.d,self.d)
        #self.lin_alt3 = nn.Linear(self.hidden_channels,self.hidden_channels)
        self.lin1 = nn.Linear(self.input_dim, self.hidden_dim)                  # First layer mapping input features to hidden features.
        if self.second_linear:                                                  # Second layer before diffusion. 
            self.lin12 = nn.Linear(self.hidden_dim, self.hidden_dim)
        self.lin2 = nn.Linear(self.hidden_dim, self.output_dim)                 # Final laayer mapping per-node features back to class logits. 

    def forward(self, x):

        # 1) Initial embedding + dropout + activation
        if self.use_embedding:
            x = F.dropout(x, p=self.input_dropout, training=self.training)
            
            x = self.lin1(x)
            
            if self.use_act:
                x = F.elu(x)
        '''
        x1 = self.lin_alt1(x)
        xf = x1[:,0:self.hidden_channels]
        xd = x1[:,self.hidden_channels:]
        x = torch.bmm(xd.reshape(-1,self.d,1),xf.reshape(-1,1,self.hidden_channels))
        x = F.elu(x).view(self.graph_size,-1)
        '''
        # 2) (Optional) second linear + sheaf‐dropout → reshape to long vector.
        x = F.dropout(x, p=self.dropout if self.second_linear else self.sheaf_dropout, training=self.training)
        if self.second_linear:
            x = self.lin12(x)
        x = x.view(self.graph_size * self.final_d, -1)

        # 3) Loop over Diffusion Layers.
        x0, maps = x, None
        for layer in range(self.layers):
            # 3.1) If first layer or nonlinear, compute new sheaf-diagonal-maps on each edge. 
            if layer == 0 or self.nonlinear:
                x_maps = F.dropout(x, p=self.sheaf_dropout if layer > 0 else 0., training=self.training)
                x_maps = x_maps.reshape(self.graph_size, -1) # Reshape to (N, hidden_dim) for sheaf learner.
                learner = self.sheaf_learners[layer]

                # The rotation invariant learner expects also old maps too. 
                if isinstance(learner, RotationInvariantSheafLearner):
                    # Expects (x, edge_index, old_maps).
                    maps = learner(x_maps, self.edge_index, maps)
                else:
                    # All the others only want (x, edge_index).
                    maps = learner(x_maps, self.edge_index)
                
                # Build Laplacian and set the laplacian in the sheaf learner.
                L, trans_maps = self.laplacian_builder(maps)
                self.sheaf_learners[layer].set_L(trans_maps)

            # 3.2) Do one graph convolution and optionally apply linear maps (sandwich with left/right weights).
            x = F.dropout(x, p=self.dropout, training=self.training)

            if self.left_weights:
                # Apply left‐linear per‐channel.
                x = x.t().reshape(-1, self.final_d)
                x = self.lin_left_weights[layer](x)
                x = x.reshape(-1, self.graph_size * self.final_d).t()

            if self.right_weights:
                # Apply right‐linear per‐channel.
                x = self.lin_right_weights[layer](x)

            # 3.3) Apply the Laplacian to the current features. Sparse matrix multiply: x ← L · x   .
            x = torch_sparse.spmm(L[0], L[1], x.size(0), x.size(0), x)

            # 3.4) Apply activation function + residual update. x₀ ← coeff * x₀ – x     .
            if self.use_act:
                x = F.elu(x)

            # The coeff is the “momentum” or “step‐size” multiplying the previous state before you subtract the graph‐Laplacian term.
            # coeff_{n,c} = (1 + tanh(epsilon_{c})) for node n and channel c. 
            coeff = (1 + torch.tanh(self.epsilons[layer]).tile(self.graph_size, 1))
            x0 = coeff * x0 - x
            x = x0

        # 4) Reshape back to Nxhidden_dim and apply final linear layer + log_softmax.
        x = x.reshape(self.graph_size, -1)
        x = self.lin2(x)
        return x if getattr(self, "task", None) == "regression" else F.log_softmax(x, dim=1)



class DiscreteBundleSheafDiffusion(SheafDiffusion):
    '''Discrete Sheaf Diffusion with bundle-sheaf-maps.'''

    def __init__(self, edge_index, args):
        super(DiscreteBundleSheafDiffusion, self).__init__(edge_index, args)

        assert args['d'] > 1
        assert not self.deg_normalised          # Bundle sheaf diffusion does not support degree-normalised Laplacian.

        # 1) Learnable Linear Maps definition.
        self.lin_right_weights = nn.ModuleList()
        self.lin_left_weights = nn.ModuleList()
        self.batch_norms = nn.ModuleList()

        # Learnable Linear map of size [hidden_channels, hidden_channels], sitting AFTER each graph convolution and initialize with orthogonal weights.
        for i in range(self.layers):
            self.lin_right_weights.append(nn.Linear(self.hidden_channels, self.hidden_channels, bias=False))
            nn.init.orthogonal_(self.lin_right_weights[-1].weight.data)
        # Learnable Linear map of size [final_d, final_d], sitting BEFORE each graph convolution and initialize with identity weights.
        for i in range(self.layers):
            self.lin_left_weights.append(nn.Linear(self.final_d, self.final_d, bias=False))
            nn.init.eye_(self.lin_left_weights[-1].weight.data)


        self.sheaf_learners = nn.ModuleList()       # This will produce the per-edge connection maps.
        self.weight_learners = nn.ModuleList()      # This will (optionally) produce scalar edge-weights to modulate those maps.
        # Decide how many times to recompute the sheaf connection maps. (If you're learning nonlinearly, get one learner per layer, 
        # otherwise, through linear diffusion, you learn at the very first layer).
        num_sheaf_learners = min(self.layers, self.layers if self.nonlinear else 1)

        # 2) Decide which sheaf learner to use.
        for i in range(num_sheaf_learners):

            if self.sparse_learner:
                # Sparse: Learns per-edge bundle-sheaf maps via LocalConcatSheafLearnerVariant.
                # It usses a variant of the local-concatenation trick to predict each edge’s diagonal map from the two endpoint features.
                self.sheaf_learners.append(LocalConcatSheafLearnerVariant(self.final_d,
                    self.hidden_channels, out_shape=(self.get_param_size(),), sheaf_act=self.sheaf_act))
            
            elif self.rotation_learner:
                # Rotation-Invariant: Learns per-edge bundle-sheaf maps via RotationInvariantSheafLearner.
                # It predicts a parameter vector which is turned into an orthogonal matrix via the chosen orthogonal transform,
                # ensuring the learned connection lie in O(d).
                self.sheaf_learners.append(RotationInvariantSheafLearner(self.d,
                                                                          self.hidden_channels,
                                                                          self.edge_index,
                                                                          self.graph_size,
                                                                          time_dep=self.time_dep,
                                                                          transform = Orthogonal(d=self.d, orthogonal_map=self.orth_trans),
                                                                          out_shape=(self.get_param_size(),),
                                                                          sheaf_act=self.sheaf_act))
            else:
                # Default: Learns per-edge bundle-sheaf maps via LocalConcatSheafLearner (concatenation+linear).
                # It is a simple linear concatenation of endpoint features, followed by activation, to predict each edge’s connection parameters.
                self.sheaf_learners.append(LocalConcatSheafLearner(
                    self.hidden_dim, out_shape=(self.get_param_size(),), sheaf_act=self.sheaf_act))

            # If you have asked to learn per-edge weights (to re-weight the Laplacian beyond the connection maps), add the edge weight learner.    
            if self.use_edge_weights:
                self.weight_learners.append(EdgeWeightLearner(self.hidden_dim, edge_index))
        
        # 3) Connection Laplacian Builder instantiation.        
        self.laplacian_builder = lb.NormConnectionLaplacianBuilder(
            self.graph_size, edge_index, d=self.d, add_hp=self.add_hp,
            add_lp=self.add_lp, orth_map=self.orth_trans)
        # We always learn also the epsilons, which are the residual update coefficients.
        self.epsilons = nn.ParameterList()
        for i in range(self.layers):
            self.epsilons.append(nn.Parameter(torch.zeros((self.final_d, 1)), requires_grad=args['use_epsilons']))
        
        # 4) Linear layers definition.
        self.lin1 = nn.Linear(self.input_dim, self.hidden_dim)
        if self.second_linear:
            self.lin12 = nn.Linear(self.hidden_dim, self.hidden_dim)
        self.lin2 = nn.Linear(self.hidden_dim, self.output_dim)

    def get_param_size(self):
        ''' Function to see how many free parameters each edge-map learner must predict, depending on the chosen orthogonal parameterisation.'''
        
        # For full skew-symmetric maps, we need d(d+1)/2 parameters.
        if self.orth_trans in ['matrix_exp', 'cayley']:
            return self.d * (self.d + 1) // 2
        # Otherwise it's the off-diagonals only, i.e.,  d(d-1)/2 parameters.
        else:
            return self.d * (self.d - 1) // 2

    def left_right_linear(self, x, left, right):
        ''' Function to apply the left and right linear maps to the input features x.'''
        if self.left_weights:
            x = x.t().reshape(-1, self.final_d)
            x = left(x)
            x = x.reshape(-1, self.graph_size * self.final_d).t()

        if self.right_weights:
            x = right(x)

        return x

    def update_edge_index(self, edge_index):
        ''' Function used if you change the graph structure at runtime, update both the base Laplacian builder and 
            any edge-weight learners to point at the new edges.'''
        super().update_edge_index(edge_index)
        for weight_learner in self.weight_learners:
            weight_learner.update_edge_index(edge_index)

    def forward(self, x):
        ''' Forward pass of the Discrete Bundle Sheaf Diffusion model.'''
        # 1) Initial embedding + dropout + activation.
        if self.use_embedding:
            x = F.dropout(x, p=self.input_dropout, training=self.training)
            x = self.lin1(x)
            if self.use_act:
                x = F.elu(x)
        
        # 2) (Optional) second linear + sheaf‐dropout → reshape to long vector (size (num_nodes x fiber_dim) x hidden_channels).
        x = F.dropout(x, p=self.dropout if self.second_linear else self.sheaf_dropout, training=self.training)
        if self.second_linear:
            x = self.lin12(x)
        x = x.view(self.graph_size * self.final_d, -1)  # Reshape to (N, fiber_dim) for sheaf learner.

        x0, L, maps = x, None, None
        # 3) Loop over Diffusion Layers.
        for layer in range(self.layers):
            
            # 3.1) If first layer or nonlinear regime, compute the per-edge connection parameters. 
            if layer == 0 or self.nonlinear:
                x_maps = F.dropout(x, p=self.sheaf_dropout if layer > 0 else 0., training=self.training)
                x_maps = x_maps.reshape(self.graph_size, -1)
                learner = self.sheaf_learners[layer]
                # The rotation invariant learner expects also old maps too.
                if isinstance(learner, RotationInvariantSheafLearner):
                    # Expects (x, edge_index, old_maps).
                    maps = learner(x_maps, self.edge_index, maps)
                else:
                    # All the others only want (x, edge_index).
                    maps = learner(x_maps, self.edge_index)
                
                # Optionally, produce scalar edge weights, then build the full sparse Laplacian L=(index, values).
                edge_weights = self.weight_learners[layer](x_maps, self.edge_index) if self.use_edge_weights else None
                L, trans_maps = self.laplacian_builder(maps, edge_weights)
                self.sheaf_learners[layer].set_L(trans_maps)

            # Graph convolution sandwich with left/right linear maps.
            x = F.dropout(x, p=self.dropout, training=self.training)
            x = self.left_right_linear(x, self.lin_left_weights[layer], self.lin_right_weights[layer])

            # Use the adjacency matrix rather than the diagonal. A sparse matrix multiply: x ← L · x    .
            x = torch_sparse.spmm(L[0], L[1], x.size(0), x.size(0), x)

            # 3.4) Apply activation function + residual update. x₀ ← coeff * x₀ – x     .
            if self.use_act:
                x = F.elu(x)

            x0 = (1 + torch.tanh(self.epsilons[layer]).tile(self.graph_size, 1)) * x0 - x
            x = x0

        x = x.reshape(self.graph_size, -1)
        x = self.lin2(x)
        return x if getattr(self, "task", None) == "regression" else F.log_softmax(x, dim=1)


class DiscreteGeneralSheafDiffusion(SheafDiffusion):
    '''Discrete Sheaf Diffusion with general sheaf-maps.'''

    def __init__(self, edge_index, args):
        super(DiscreteGeneralSheafDiffusion, self).__init__(edge_index, args)
        assert args['d'] > 1

        # 1) Learnable Linear Maps definition to apply before/after each graph diffusion step.
        self.lin_right_weights = nn.ModuleList()
        self.lin_left_weights = nn.ModuleList()

        # Initialize the linear maps with orthogonal(right map) and identity(left map) weights.
        for i in range(self.layers):
            self.lin_right_weights.append(nn.Linear(self.hidden_channels, self.hidden_channels, bias=False))
            nn.init.orthogonal_(self.lin_right_weights[-1].weight.data)
        for i in range(self.layers):
            self.lin_left_weights.append(nn.Linear(self.final_d, self.final_d, bias=False))
            nn.init.eye_(self.lin_left_weights[-1].weight.data)

        self.sheaf_learners = nn.ModuleList()   # Output d × d sheaf-maps for each edge.
        self.weight_learners = nn.ModuleList()  # Optional: output edge weights to modulate (scalar weights) the sheaf-maps.
        # If you’re doing nonlinear diffusion, you re-learn maps at each layer; otherwise learn once.
        num_sheaf_learners = min(self.layers, self.layers if self.nonlinear else 1)

        # 2) Decide which sheaf learner to use.
        for i in range(num_sheaf_learners):
            # Sparse: Learns per-edge sheaf-maps via LocalConcatSheafLearnerVariant.
            # It learns each full d×d map via a two-stage concatenation variant.
            if self.sparse_learner:
                self.sheaf_learners.append(LocalConcatSheafLearnerVariant(self.final_d,
                    self.hidden_channels, out_shape=(self.d, self.d), sheaf_act=self.sheaf_act))
            # Rotation-Invariant: Learns per-edge sheaf-maps via RotationInvariantSheafLearner.
            # It predicts a parameter vector which is turned into an orthogonal d×d (but here only if you set it to produce full maps).      
            elif self.rotation_learner:
                self.sheaf_learners.append(RotationInvariantSheafLearner(self.d,
                                                                          self.hidden_channels,
                                                                          self.edge_index,
                                                                          self.graph_size,
                                                                          time_dep=self.time_dep,
                                                                          out_shape=(self.d,self.d),
                                                                          sheaf_act=self.sheaf_act))
            # Default: Learns per-edge sheaf-maps via LocalConcatSheafLearner (concatenation+linear).
            # It does a simple concatenation+linear to directly output each d×d map.
            else:
                self.sheaf_learners.append(LocalConcatSheafLearner(
                    self.hidden_dim, out_shape=(self.d, self.d), sheaf_act=self.sheaf_act))
        
        # Build a General Laplacian Builder from d x d sheaf-maps.
        self.laplacian_builder = lb.GeneralLaplacianBuilder(
            self.graph_size, edge_index, d=self.d, add_lp=self.add_lp, add_hp=self.add_hp,
            normalised=self.normalised, deg_normalised=self.deg_normalised)
        # Per-layer "momentum" parameters controlling the residual update scale.
        self.epsilons = nn.ParameterList()
        for i in range(self.layers):
            self.epsilons.append(nn.Parameter(torch.zeros((self.final_d, 1)), requires_grad=args['use_epsilons']))

        self.lin1 = nn.Linear(self.input_dim, self.hidden_dim)
        if self.second_linear:
            self.lin12 = nn.Linear(self.hidden_dim, self.hidden_dim)
        self.lin2 = nn.Linear(self.hidden_dim, self.output_dim)

    def left_right_linear(self, x, left, right):
        ''' Function to apply the left and right linear maps to the input features x.'''
        if self.left_weights:
            x = x.t().reshape(-1, self.final_d)
            x = left(x)
            x = x.reshape(-1, self.graph_size * self.final_d).t()

        if self.right_weights:
            x = right(x)

        return x

    def forward(self, x):
        ''' Forward pass of the Discrete General Sheaf Diffusion model.'''
        # 1) Initial embedding + dropout + activation.
        if self.use_embedding:
            x = F.dropout(x, p=self.input_dropout, training=self.training)
            x = self.lin1(x)
            if self.use_act:
                x = F.elu(x)

        # 2) (Optional) second linear + sheaf‐dropout → reshape to long vector (size (num_nodes x fiber_dim) x hidden_channels).
        x = F.dropout(x, p=self.dropout if self.second_linear else self.sheaf_dropout, training=self.training)
        if self.second_linear:
            x = self.lin12(x)
        x = x.view(self.graph_size * self.final_d, -1)

        # 3) Loop over Diffusion Layers.
        x0, L, maps = x, None, None
        for layer in range(self.layers):
            # 3.1) If first layer or nonlinear regime, compute the per-edge sheaf-maps.
            if layer == 0 or self.nonlinear:
                x_maps = F.dropout(x, p=self.sheaf_dropout if layer > 0 else 0., training=self.training)
                x_maps = x_maps.reshape(self.graph_size, -1)
                learner = self.sheaf_learners[layer]
                # The rotation invariant learner expects also old maps too.
                if isinstance(learner, RotationInvariantSheafLearner):
                    # This one expects (x, edge_index, old_maps)
                    maps = learner(x_maps, self.edge_index, maps)
                else:
                    # All the others only want (x, edge_index)
                    maps = learner(x_maps, self.edge_index)
                L, trans_maps = self.laplacian_builder(maps) 
                self.sheaf_learners[layer].set_L(trans_maps)

            # 3.2) Do one graph convolution and optionally apply linear maps (sandwich with left/right weights).
            x = F.dropout(x, p=self.dropout, training=self.training)
            x = self.left_right_linear(x, self.lin_left_weights[layer], self.lin_right_weights[layer])

            # 3.3) Graph Diffusion step.
            # Use the adjacency matrix rather than the diagonal. 
            x = torch_sparse.spmm(L[0], L[1], x.size(0), x.size(0), x)
            if self.use_act:
                x = F.elu(x)

            x0 = (1 + torch.tanh(self.epsilons[layer]).tile(self.graph_size, 1)) * x0 - x
            x = x0

        # To detect the numerical instabilities of SVD (i.e, NaN/Infs).
        assert torch.all(torch.isfinite(x))
        # 4) Reshape back to (N, hidden_dim) and apply final linear layer + log_softmax.
        x = x.reshape(self.graph_size, -1)
        x = self.lin2(x)
        return x if getattr(self, "task", None) == "regression" else F.log_softmax(x, dim=1)




































#################################################################################################################################
################################################ CHEBYSHEV MODELS ###############################################################
#################################################################################################################################
def estimate_largest_eig(index_pair, vals, N, num_iter=10):
    """
    Approximate the largest eigenvalue λ_max of the sparse Laplacian defined by (index_pair, vals)
    via power iteration.
    - index_pair: a tuple (idx_i, idx_j) of 1-D long tensors of length nnz
    - vals:        a 1-D tensor of length nnz
    - N:           the dimension of the square matrix (i.e. number of rows/cols)
    """
    if isinstance(index_pair, tuple):  # (row_idx, col_idx)
        index_pair = torch.stack(index_pair, dim=0)
    # initialize with a random vector of shape (N,1)
    x = torch.randn((N, 1), device=vals.device)
    for _ in range(num_iter):
        x = torch_sparse.spmm(index_pair, vals, N, N, x)
        x = x / (x.norm() + 1e-6)
    y = torch_sparse.spmm(index_pair, vals, N, N, x)
    # Rayleigh quotient
    return ((x * y).sum() / (x * x).sum()).item()


class DiscreteDiagSheafDiffusionChebyshev(SheafDiffusion):
    '''Discrete Sheaf Diffusion with diagonal-maps. + Chebyshev spectral filter + guards against oversmoothing '''

    def __init__(self, edge_index, args, K=15):
        super().__init__(edge_index, args)
        assert args['d'] > 0

        # 0) Set up the parameters for the Chebyshev spectral filter.
        self.K = args.get('chebyshev_layers_K', K)  # Number of Chebyshev layers (K).
        # Look up the key "lambda_max_choice" in the args dict. If the user didn't specify anything, the lambda_max_choice returns the default "iterative".
        lambda_max_choice = args.get('lambda_max_choice', 'analytic')
        # print("Using lambda_max_choice:", lambda_max_choice)
        if lambda_max_choice is not None:
            assert lambda_max_choice in ('analytic', 'iterative')       # Check if the choice is valid (if passed in input).
        self.lambda_max_choice = lambda_max_choice

        # If normalized Laplacian, spectrum in [0,2] and biggest eigenvalue is 2.0 at most.
        if self.normalised:
            self.lambda_max = 2.0
        else:
            # Build an initial (maps=trivial) Laplacian to estimate degrees / power‐it.
            trivial_maps = torch.ones((edge_index.shape[1], self.d), device=self.device)
            L, _ = lb.DiagLaplacianBuilder(
                self.graph_size, edge_index, d=self.d,
                normalised=self.normalised,
                deg_normalised=self.deg_normalised,
                add_hp=self.add_hp, add_lp=self.add_lp
            )(trivial_maps)

            # unpack out the true Laplacian values
            (idx_i, idx_j), vals = L
            # If analytic, compute the maximum degree and use it to bound λ_max ≤ 2 max_degree.
            if lambda_max_choice == 'analytic': # Also include the case in which the parameter is not set (included above as default).
                # Analytic bound λ_max ≤ 2 max_degree.
                # Raw_vals is shape [E, d], so reduce to per-edge scalar first.
                ones = torch.ones(edge_index.size(1), device=self.device)
                deg  = torch.zeros(self.graph_size, device=self.device)
                deg.scatter_add_(0, edge_index[0], ones)
                self.lambda_max = 2.0 * deg.max().item()
                print("Analytic bound for λ_max:", self.lambda_max)
            # We are using the iterative method to estimate the largest eigenvalue.    
            else:
                N = self.graph_size * self.final_d   # the dimension of your Laplacian
                torch.manual_seed(0)
                self.lambda_max = estimate_largest_eig((idx_i, idx_j), vals, N)
                print(f"Estimated largest eigenvalue λ_max: {self.lambda_max}")
            
        # 1) Learnable Linear Maps definition. 
        # Learnable Linear map of size [hidden_channels, hidden_channels], sitting AFTER each graph convolution.
        self.lin_right_weights = nn.ModuleList()
        # Learnable Linear map of size [hidden_channels, hidden_channels], sitting BEFORE each graph convolution.
        self.lin_left_weights  = nn.ModuleList()
        for _ in range(self.layers):
            self.lin_right_weights.append(nn.Linear(self.hidden_channels,
                                                    self.hidden_channels,
                                                    bias=False))
            nn.init.orthogonal_(self.lin_right_weights[-1].weight)
            self.lin_left_weights.append(nn.Linear(self.final_d,
                                                   self.final_d,
                                                   bias=False))
            nn.init.eye_(self.lin_left_weights[-1].weight)

        # 2) Sheaf Learners definition.
        self.sheaf_learners = nn.ModuleList()
        num_learners = min(self.layers,
                           self.layers if self.nonlinear else 1)
        for _ in range(num_learners):
            if self.sparse_learner:
                # Sparse: Learns per-edge diagonal maps via LocalConcat variant.
                self.sheaf_learners.append(
                    LocalConcatSheafLearnerVariant(self.final_d,
                                                   self.hidden_channels,
                                                   out_shape=(self.d,),
                                                   sheaf_act=self.sheaf_act)
                )
            elif self.rotation_learner:
                # Rotation-Invariant: Learns per-edge diagonal maps via RotationInvariantSheafLearner.
                self.sheaf_learners.append(
                    RotationInvariantSheafLearner(
                        self.d, self.hidden_channels,
                        self.edge_index, self.graph_size,
                        time_dep=self.time_dep,
                        out_shape=(self.d,),
                        transform=torch.diag,
                        sheaf_act=self.sheaf_act
                    )
                )
            else:
                # Default: Learns per-edge diagonal maps via LocalConcatSheafLearner (concatenation+linear).
                self.sheaf_learners.append(
                    LocalConcatSheafLearner(self.hidden_dim,
                                            out_shape=(self.d,),
                                            sheaf_act=self.sheaf_act)
                )

        # 3) Laplacian Builder definition.
        self.laplacian_builder = lb.DiagLaplacianBuilder(
            self.graph_size, edge_index, d=self.d,
            normalised=self.normalised,
            deg_normalised=self.deg_normalised,
            add_hp=self.add_hp,
            add_lp=self.add_lp
        )

        # Given the per-edge diagonal maps of size (edges × d), we constructs a sparse graph Laplacian L where 
        # each edge weight is −map_i · map_j and the diagonal ensures row‐sums zero.
        self.epsilons = nn.ParameterList([
            nn.Parameter(torch.zeros((self.final_d, 1)),
                         requires_grad=args['use_epsilons'])
            for _ in range(self.layers)
        ])

        # 5) Embedding / projection.
        self.lin1 = nn.Linear(self.input_dim, self.hidden_dim)
        if self.second_linear:
            self.lin12 = nn.Linear(self.hidden_dim,
                                   self.hidden_dim)
        self.lin2 = nn.Linear(self.hidden_dim,
                              self.output_dim)

        # 6) Chebyshev logits (convex combination) to guard against trivial low-pass.
        self.cheb_logits = nn.Parameter(torch.zeros(self.K + 1))
        assert self.cheb_logits.numel() == self.K + 1

        # 7) High-pass skip weight to reinject high-frequency content.
        self.hp_alpha = nn.Parameter(torch.tensor(0.0))


    def forward(self, x):
        # 1) Initial embedding + dropout + activation.
        if self.use_embedding:
            x = F.dropout(x,
                          p=self.input_dropout,
                          training=self.training)
            x = self.lin1(x)
            if self.use_act:
                x = F.elu(x)

        # 2) (Optional) second linear + sheaf‐dropout → reshape to long vector.
        x = F.dropout(x,
                      p=self.dropout if self.second_linear else self.sheaf_dropout,
                      training=self.training)
        if self.second_linear:
            x = self.lin12(x)
        x = x.view(self.graph_size * self.final_d, -1)

        # 3) Loop over Diffusion Layers.
        x0, maps = x, None
        cheb_w = F.softmax(self.cheb_logits, dim=0)
        for layer in range(self.layers):
            # 3.1) If first layer or nonlinear, compute new sheaf-diagonal-maps on each edge.
            if layer == 0 or self.nonlinear:
                xm = F.dropout(x,
                               p=self.sheaf_dropout if layer>0 else 0.,
                               training=self.training)
                xm = xm.reshape(self.graph_size, -1)
                learner = self.sheaf_learners[layer]
                # The rotation invariant learner expects also old maps too. 
                maps = (
                    learner(xm, self.edge_index, maps)
                    if isinstance(learner, RotationInvariantSheafLearner)
                    else learner(xm, self.edge_index)
                )
                # Build Laplacian and set the laplacian in the sheaf learner.
                # (idx_i, idx_j), vals = self.laplacian_builder(maps)
                L, trans_maps = self.laplacian_builder(maps)
                self.sheaf_learners[layer].set_L(trans_maps)
                idx, vals = L

            # 4) Chebyshev Recurrence.
            # T0 = x, T1 = λ-scale: 2/λ_max*L x - x
            # This is the Chebyshev recurrence relation.
            T0 = x
            Lx0  = torch_sparse.spmm(idx, vals, x.size(0), x.size(0), T0)

            # Rescale Laplacian into [-1,1]. 
            # Doing a spectral (eigenvalue) rescaling s.t. the operator L you produced gets mapped to T1 whose spectral radius is [-1, 1].
            T1 = 2.0/self.lambda_max * Lx0 - T0
            # Initialize the output with the first two Chebyshev terms.
            out = cheb_w[0]*T0 + cheb_w[1]*T1
            # Iterate over the Chebyshev terms.
            for k in range(2, self.K+1):
                # LTk1 = L T_{k-1} = 2/λ_max * L T_{k-1} - T_{k-2}
                LT1 = torch_sparse.spmm(idx, vals, T1.size(0), T1.size(0), T1)
                Lprime_T1 = 2.0/self.lambda_max * LT1 - T1      # \tilde L T_{k-1}
                Tk = 2.0 * Lprime_T1 - T0                       # 2 \tilde L T_{k-1} - T_{k-2}
                out = out + cheb_w[k]*Tk
                T0, T1 = T1, Tk
            x_cheb = out

            # 5) High-pass skip: reinject high-frequency content.
            hp = x0 - (1.0/self.lambda_max)*Lx0
            x = x_cheb + self.hp_alpha*hp

            # 6) residual + activation.
            x = F.dropout(x, p=self.dropout, training=self.training)
            if self.use_act:
                x = F.elu(x)
            coeff = (1 + torch.tanh(self.epsilons[layer])
                     .tile(self.graph_size, 1))
            x = coeff*x0 - x
            x0 = x

        # 7) Final Projection.
        x = x.reshape(self.graph_size, -1)
        x = self.lin2(x)
        return x if getattr(self, "task", None) == "regression" else F.log_softmax(x, dim=1)







class DiscreteBundleSheafDiffusionChebyshev(SheafDiffusion):
    """Discrete Sheaf Diffusion with bundle maps + Chebyshev spectral filter + HP skip."""
    def __init__(self, edge_index, args, K=15):
        super().__init__(edge_index, args)
        assert args['d'] > 1
        assert not self.deg_normalised

        # ---- Chebyshev config / lambda_max ----
        self.K = args.get('chebyshev_layers_K', K)
        self.lambda_max_choice = args.get('lambda_max_choice', 'analytic')
        assert self.lambda_max_choice in ('analytic', 'iterative', None)

        if self.normalised:
            self.lambda_max = 2.0
        else:
            if self.lambda_max_choice == 'analytic':
                ones = torch.ones(edge_index.size(1), device=self.device)
                deg  = torch.zeros(self.graph_size, device=self.device)
                deg.scatter_add_(0, edge_index[0], ones)
                self.lambda_max = 2.0 * deg.max().item()
            else:
                E = edge_index.shape[1]
                triv_maps = torch.eye(self.d, device=self.device).unsqueeze(0).expand(E, self.d, self.d)
                tmp_builder = lb.NormConnectionLaplacianBuilder(
                    self.graph_size, edge_index, d=self.d,
                    add_hp=self.add_hp, add_lp=self.add_lp, orth_map=self.orth_trans
                )
                (idx, vals), _ = tmp_builder(triv_maps)
                Nd = self.graph_size * self.final_d
                self.lambda_max = estimate_largest_eig(idx, vals, Nd)

        # ---- linear maps ----
        self.lin_right_weights = nn.ModuleList()
        self.lin_left_weights  = nn.ModuleList()
        for _ in range(self.layers):
            r = nn.Linear(self.hidden_channels, self.hidden_channels, bias=False)
            nn.init.orthogonal_(r.weight.data); self.lin_right_weights.append(r)
        for _ in range(self.layers):
            l = nn.Linear(self.final_d, self.final_d, bias=False)
            nn.init.eye_(l.weight.data); self.lin_left_weights.append(l)

        # ---- sheaf learners / edge weights ----
        self.sheaf_learners = nn.ModuleList()
        self.weight_learners = nn.ModuleList()
        num_sheaf_learners = min(self.layers, self.layers if self.nonlinear else 1)
        for _ in range(num_sheaf_learners):
            if self.sparse_learner:
                self.sheaf_learners.append(
                    LocalConcatSheafLearnerVariant(self.final_d, self.hidden_channels,
                                                   out_shape=(self.get_param_size(),), sheaf_act=self.sheaf_act)
                )
            elif self.rotation_learner:
                self.sheaf_learners.append(
                    RotationInvariantSheafLearner(self.d, self.hidden_channels, self.edge_index, self.graph_size,
                                                  time_dep=self.time_dep,
                                                  transform=Orthogonal(d=self.d, orthogonal_map=self.orth_trans),
                                                  out_shape=(self.get_param_size(),), sheaf_act=self.sheaf_act)
                )
            else:
                self.sheaf_learners.append(
                    LocalConcatSheafLearner(self.hidden_dim,
                                            out_shape=(self.get_param_size(),),
                                            sheaf_act=self.sheaf_act)
                )
            if self.use_edge_weights:
                self.weight_learners.append(EdgeWeightLearner(self.hidden_dim, edge_index))

        # ---- Laplacian builder ----
        self.laplacian_builder = lb.NormConnectionLaplacianBuilder(
            self.graph_size, edge_index, d=self.d, add_hp=self.add_hp,
            add_lp=self.add_lp, orth_map=self.orth_trans
        )

        # ---- residual epsilons, embed/proj, Chebyshev mix ----
        self.epsilons = nn.ParameterList([
            nn.Parameter(torch.zeros((self.final_d, 1)), requires_grad=args['use_epsilons'])
            for _ in range(self.layers)
        ])
        self.lin1 = nn.Linear(self.input_dim, self.hidden_dim)
        if self.second_linear:
            self.lin12 = nn.Linear(self.hidden_dim, self.hidden_dim)
        self.lin2 = nn.Linear(self.hidden_dim, self.output_dim)
        self.cheb_logits = nn.Parameter(torch.zeros(self.K + 1))
        self.hp_alpha = nn.Parameter(torch.tensor(0.0))

    def get_param_size(self):
        # Match the builder’s expectation:
        # - matrix_exp / cayley: allow skew + diag  -> d(d+1)/2
        # - others (e.g., householder): skew only    -> d(d-1)/2
        if self.orth_trans in ('matrix_exp', 'cayley'):
            return self.d * (self.d + 1) // 2
        else:
            return self.d * (self.d - 1) // 2


    def left_right_linear(self, x, left, right):
        if self.left_weights:
            x = x.t().reshape(-1, self.final_d)
            x = left(x)
            x = x.reshape(-1, self.graph_size * self.final_d).t()
        if self.right_weights:
            x = right(x)
        return x

    def update_edge_index(self, edge_index):
        super().update_edge_index(edge_index)
        for w in self.weight_learners:
            w.update_edge_index(edge_index)

    def _prepare_maps_for_builder(self, maps: torch.Tensor) -> torch.Tensor:
        """Ensure correct per-edge parameter count for the chosen orth_map."""
        E = self.edge_index.size(1)
        expect_full = self.orth_trans in ('matrix_exp', 'cayley')
        P_full  = self.d * (self.d + 1) // 2
        P_skew  = self.d * (self.d - 1) // 2
        P_skew1 = P_skew + 1  # (skew + single diag scalar), optional convenience

        if maps.dim() == 1:
            maps = maps.unsqueeze(1)
        maps = maps.contiguous().view(E, -1)

        if expect_full:
            # Accept full, or (skew + 1 scalar diag) -> expand scalar diag to d
            if maps.size(1) == P_full:
                return maps
            if maps.size(1) == P_skew1:
                skew = maps[:, :P_skew]
                diag_scalar = maps[:, -1:].expand(-1, self.d)  # (E, d)
                return torch.cat([skew, diag_scalar], dim=1)
            raise RuntimeError(f"Expected {P_full} (or {P_skew1}) params/edge for '{self.orth_trans}', got {maps.size(1)}")
        else:
            # Householder & others: skew only
            if maps.size(1) == P_skew:
                return maps
            # Be forgiving if a full vector arrives: drop the diag part
            if maps.size(1) == P_full:
                return maps[:, :P_skew]
            raise RuntimeError(f"Expected {P_skew} params/edge for '{self.orth_trans}', got {maps.size(1)}")


    def forward(self, x):
        # embedding
        if self.use_embedding:
            x = F.dropout(x, p=self.input_dropout, training=self.training)
            x = self.lin1(x)
            if self.use_act:
                x = F.elu(x)

        x = F.dropout(x, p=self.dropout if self.second_linear else self.sheaf_dropout, training=self.training)
        if self.second_linear:
            x = self.lin12(x)
        x = x.view(self.graph_size * self.final_d, -1)

        x0, L = x, None
        cheb_w = F.softmax(self.cheb_logits, dim=0)

        for layer in range(self.layers):
            # (re)learn maps
            if layer == 0 or self.nonlinear:
                xm = F.dropout(x, p=self.sheaf_dropout if layer > 0 else 0., training=self.training)
                xm = xm.reshape(self.graph_size, -1)

                learner = self.sheaf_learners[layer]
                maps = learner(xm, self.edge_index) if not isinstance(learner, RotationInvariantSheafLearner) \
                       else learner(xm, self.edge_index, None)
                maps = self._prepare_maps_for_builder(maps)

                # edge weights -> (E,1)
                E = self.edge_index.size(1)
                if self.use_edge_weights:
                    ew = self.weight_learners[layer](xm, self.edge_index)
                    if ew.dim() == 1: ew = ew.unsqueeze(1)
                else:
                    ew = xm.new_ones(E, 1)

                L, trans_maps = self.laplacian_builder(maps, ew)
                self.sheaf_learners[layer].set_L(trans_maps)
                idx, vals = L

            # pre-op dropout + linear sandwich
            x = F.dropout(x, p=self.dropout, training=self.training)
            x = self.left_right_linear(x, self.lin_left_weights[layer], self.lin_right_weights[layer])

            # Chebyshev recurrence
            T0 = x
            Lx0 = torch_sparse.spmm(idx, vals, T0.size(0), T0.size(0), T0)
            T1 = 2.0 / self.lambda_max * Lx0 - T0
            out = cheb_w[0] * T0 + cheb_w[1] * T1
            for k in range(2, self.K + 1):
                LT1 = torch_sparse.spmm(idx, vals, T1.size(0), T1.size(0), T1)
                Lprime_T1 = 2.0 / self.lambda_max * LT1 - T1
                Tk = 2.0 * Lprime_T1 - T0
                out = out + cheb_w[k] * Tk
                T0, T1 = T1, Tk
            x_cheb = out

            # high-pass skip + activation + residual
            hp = x0 - (1.0 / self.lambda_max) * Lx0
            x = x_cheb + self.hp_alpha * hp
            if self.use_act:
                x = F.elu(x)

            x0 = (1 + torch.tanh(self.epsilons[layer]).tile(self.graph_size, 1)) * x0 - x
            x = x0

        x = x.reshape(self.graph_size, -1)
        x = self.lin2(x)
        return x if getattr(self, "task", None) == "regression" else F.log_softmax(x, dim=1)



class DiscreteGeneralSheafDiffusionChebyshev(SheafDiffusion):
    """Discrete Sheaf Diffusion with general maps + Chebyshev spectral filter + HP skip."""
    def __init__(self, edge_index, args, K=15):
        super().__init__(edge_index, args)
        assert args['d'] > 1

        # ---- Chebyshev config / lambda_max ----
        self.K = args.get('chebyshev_layers_K', K)
        self.lambda_max_choice = args.get('lambda_max_choice', 'analytic')
        assert self.lambda_max_choice in ('analytic', 'iterative', None)

        if self.normalised:
            self.lambda_max = 2.0
        else:
            if self.lambda_max_choice == 'analytic':
                ones = torch.ones(edge_index.size(1), device=self.device)
                deg  = torch.zeros(self.graph_size, device=self.device)
                deg.scatter_add_(0, edge_index[0], ones)
                self.lambda_max = 2.0 * deg.max().item()
            else:
                E = edge_index.shape[1]
                triv_maps = torch.eye(self.d, device=self.device).unsqueeze(0).expand(E, self.d, self.d)
                tmp_builder = lb.GeneralLaplacianBuilder(
                    self.graph_size, edge_index, d=self.d,
                    add_lp=self.add_lp, add_hp=self.add_hp,
                    normalised=self.normalised, deg_normalised=self.deg_normalised
                )
                (idx, vals), _ = tmp_builder(triv_maps)
                Nd = self.graph_size * self.final_d
                self.lambda_max = estimate_largest_eig(idx, vals, Nd)

        # ---- linear maps ----
        self.lin_right_weights = nn.ModuleList()
        self.lin_left_weights  = nn.ModuleList()
        for _ in range(self.layers):
            r = nn.Linear(self.hidden_channels, self.hidden_channels, bias=False)
            nn.init.orthogonal_(r.weight.data)
            self.lin_right_weights.append(r)
        for _ in range(self.layers):
            l = nn.Linear(self.final_d, self.final_d, bias=False)
            nn.init.eye_(l.weight.data)
            self.lin_left_weights.append(l)

        # ---- sheaf learners (full d×d maps) ----
        self.sheaf_learners = nn.ModuleList()
        self.weight_learners = nn.ModuleList()  # (unused here but kept for API symmetry if you later enable)
        num_sheaf_learners = min(self.layers, self.layers if self.nonlinear else 1)
        for _ in range(num_sheaf_learners):
            if self.sparse_learner:
                self.sheaf_learners.append(
                    LocalConcatSheafLearnerVariant(self.final_d, self.hidden_channels,
                                                   out_shape=(self.d, self.d), sheaf_act=self.sheaf_act)
                )
            elif self.rotation_learner:
                self.sheaf_learners.append(
                    RotationInvariantSheafLearner(self.d, self.hidden_channels,
                                                  self.edge_index, self.graph_size,
                                                  time_dep=self.time_dep,
                                                  out_shape=(self.d, self.d),
                                                  sheaf_act=self.sheaf_act)
                )
            else:
                self.sheaf_learners.append(
                    LocalConcatSheafLearner(self.hidden_dim,
                                            out_shape=(self.d, self.d),
                                            sheaf_act=self.sheaf_act)
                )

        # ---- Laplacian builder ----
        self.laplacian_builder = lb.GeneralLaplacianBuilder(
            self.graph_size, edge_index, d=self.d,
            add_lp=self.add_lp, add_hp=self.add_hp,
            normalised=self.normalised, deg_normalised=self.deg_normalised
        )

        # ---- residual, embed/proj, Chebyshev mix ----
        self.epsilons = nn.ParameterList([
            nn.Parameter(torch.zeros((self.final_d, 1)), requires_grad=args['use_epsilons'])
            for _ in range(self.layers)
        ])
        self.lin1 = nn.Linear(self.input_dim, self.hidden_dim)
        if self.second_linear:
            self.lin12 = nn.Linear(self.hidden_dim, self.hidden_dim)
        self.lin2 = nn.Linear(self.hidden_dim, self.output_dim)
        self.cheb_logits = nn.Parameter(torch.zeros(self.K + 1))
        self.hp_alpha = nn.Parameter(torch.tensor(0.0))

    def left_right_linear(self, x, left, right):
        if self.left_weights:
            x = x.t().reshape(-1, self.final_d)
            x = left(x)
            x = x.reshape(-1, self.graph_size * self.final_d).t()
        if self.right_weights:
            x = right(x)
        return x

    def forward(self, x):
        # embedding
        if self.use_embedding:
            x = F.dropout(x, p=self.input_dropout, training=self.training)
            x = self.lin1(x)
            if self.use_act:
                x = F.elu(x)

        x = F.dropout(x, p=self.dropout if self.second_linear else self.sheaf_dropout, training=self.training)
        if self.second_linear:
            x = self.lin12(x)
        x = x.view(self.graph_size * self.final_d, -1)

        x0, L = x, None
        cheb_w = F.softmax(self.cheb_logits, dim=0)

        for layer in range(self.layers):
            # (re)learn maps
            if layer == 0 or self.nonlinear:
                xm = F.dropout(x, p=self.sheaf_dropout if layer > 0 else 0., training=self.training)
                xm = xm.reshape(self.graph_size, -1)
                learner = self.sheaf_learners[layer]
                maps = learner(xm, self.edge_index) if not isinstance(learner, RotationInvariantSheafLearner) \
                       else learner(xm, self.edge_index, None)
                L, trans_maps = self.laplacian_builder(maps)
                self.sheaf_learners[layer].set_L(trans_maps)
                idx, vals = L

            # pre-op dropout + linear sandwich
            x = F.dropout(x, p=self.dropout, training=self.training)
            x = self.left_right_linear(x, self.lin_left_weights[layer], self.lin_right_weights[layer])

            # Chebyshev recurrence
            T0 = x
            Lx0 = torch_sparse.spmm(idx, vals, T0.size(0), T0.size(0), T0)
            T1 = 2.0 / self.lambda_max * Lx0 - T0
            out = cheb_w[0] * T0 + cheb_w[1] * T1
            for k in range(2, self.K + 1):
                LT1 = torch_sparse.spmm(idx, vals, T1.size(0), T1.size(0), T1)
                Lprime_T1 = 2.0 / self.lambda_max * LT1 - T1
                Tk = 2.0 * Lprime_T1 - T0
                out = out + cheb_w[k] * Tk
                T0, T1 = T1, Tk
            x_cheb = out

            # high-pass skip + activation + residual
            hp = x0 - (1.0 / self.lambda_max) * Lx0
            x = x_cheb + self.hp_alpha * hp
            if self.use_act:
                x = F.elu(x)

            x0 = (1 + torch.tanh(self.epsilons[layer]).tile(self.graph_size, 1)) * x0 - x
            x = x0

        x = x.reshape(self.graph_size, -1)
        x = self.lin2(x)
        return x if getattr(self, "task", None) == "regression" else F.log_softmax(x, dim=1)


















































#################################################################################################################################
######################### POLYNOMIAL MODELS ( Orthogonal bases on [−1,1] ) ######################################################
#################################################################################################################################

#################################################################################################################################
######################### ChebyshevType1, ChebyshevType2, ChebyshevType3, ChebyshevType4 ########################################
#########################             Legendre, Gegenbauer, Jacobi                       ########################################
#################################################################################################################################

class DiscreteDiagSheafDiffusionPolynomial(SheafDiffusion):
    """Discrete Sheaf Diffusion with diagonal maps + configurable polynomial spectral filter.

    polynomial_type ∈ {
        'Chebyshev', 'ChebyshevType1', 'ChebyshevType2', 'ChebyshevType3', 'ChebyshevType4',
        'Legendre', 'Gegenbauer', 'Jacobi'
    }

    - Chebyshev / ChebyshevType1: T_k
    - ChebyshevType2: U_k
    - ChebyshevType3: V_k  (3rd kind)
    - ChebyshevType4: W_k  (4th kind)
    - Legendre:       P_k
    - Gegenbauer:     C_k^{(λ)} with λ>0 (args['gegenbauer_lambda'])
    - Jacobi:         P_k^{(α,β)} with α,β>-1 (args['jacobi_alpha'], args['jacobi_beta'])
    """

    def __init__(self, edge_index, args, K=15):
        super().__init__(edge_index, args)
        assert args['d'] > 0

        # ---- polynomial configuration ----
        self.polynomial_type = str(args.get('polynomial_type', 'ChebyshevType1'))
        # Treat 'Chebyshev' as alias for first kind (T_k)
        if self.polynomial_type.lower() == 'chebyshev':
            self.polynomial_type = 'ChebyshevType1'

        # order K (fallback to your old chebyshev key for backward compat)
        self.K = int(args.get('poly_layers_K', args.get('chebyshev_layers_K', K)))

        # parameters for families
        self.gc_lambda = float(args.get('gegenbauer_lambda', 1.0))   # > 0
        self.jac_alpha = float(args.get('jacobi_alpha', 0.0))        # > -1
        self.jac_beta  = float(args.get('jacobi_beta', 0.0))         # > -1
        self._eps = 1e-8  # small numeric guard

        # ---- λ_max handling (same logic you had) ----
        lambda_max_choice = args.get('lambda_max_choice', 'analytic')
        if lambda_max_choice is not None:
            assert lambda_max_choice in ('analytic', 'iterative')
        self.lambda_max_choice = lambda_max_choice

        if self.normalised:
            self.lambda_max = 2.0
        else:
            # Build initial trivial maps to estimate degrees / power-iterate
            trivial_maps = torch.ones((edge_index.shape[1], self.d), device=self.device)
            L, _ = lb.DiagLaplacianBuilder(
                self.graph_size, edge_index, d=self.d,
                normalised=self.normalised,
                deg_normalised=self.deg_normalised,
                add_hp=self.add_hp, add_lp=self.add_lp
            )(trivial_maps)

            (idx_i, idx_j), vals = L
            if lambda_max_choice == 'analytic':
                ones = torch.ones(edge_index.size(1), device=self.device)
                deg  = torch.zeros(self.graph_size, device=self.device)
                deg.scatter_add_(0, edge_index[0], ones)
                self.lambda_max = 2.0 * deg.max().item()
                print("Analytic bound for λ_max:", self.lambda_max)
            else:
                N = self.graph_size * self.final_d
                torch.manual_seed(0)
                self.lambda_max = estimate_largest_eig((idx_i, idx_j), vals, N)
                print(f"Estimated largest eigenvalue λ_max: {self.lambda_max}")

        # ---- (optional, defined but not applied here, same as your Chebyshev class) ----
        self.lin_right_weights = nn.ModuleList()
        self.lin_left_weights  = nn.ModuleList()
        for _ in range(self.layers):
            r = nn.Linear(self.hidden_channels, self.hidden_channels, bias=False)
            nn.init.orthogonal_(r.weight)
            self.lin_right_weights.append(r)
            l = nn.Linear(self.final_d, self.final_d, bias=False)
            nn.init.eye_(l.weight)
            self.lin_left_weights.append(l)

        # ---- Sheaf learners (diag) ----
        self.sheaf_learners = nn.ModuleList()
        num_learners = min(self.layers, self.layers if self.nonlinear else 1)
        for _ in range(num_learners):
            if self.sparse_learner:
                self.sheaf_learners.append(
                    LocalConcatSheafLearnerVariant(self.final_d,
                                                   self.hidden_channels,
                                                   out_shape=(self.d,),
                                                   sheaf_act=self.sheaf_act)
                )
            elif self.rotation_learner:
                self.sheaf_learners.append(
                    RotationInvariantSheafLearner(self.d, self.hidden_channels,
                                                  self.edge_index, self.graph_size,
                                                  time_dep=self.time_dep,
                                                  out_shape=(self.d,),
                                                  transform=torch.diag,
                                                  sheaf_act=self.sheaf_act)
                )
            else:
                self.sheaf_learners.append(
                    LocalConcatSheafLearner(self.hidden_dim,
                                            out_shape=(self.d,),
                                            sheaf_act=self.sheaf_act)
                )

        # ---- Laplacian builder (diag) ----
        self.laplacian_builder = lb.DiagLaplacianBuilder(
            self.graph_size, edge_index, d=self.d,
            normalised=self.normalised,
            deg_normalised=self.deg_normalised,
            add_hp=self.add_hp, add_lp=self.add_lp
        )

        # ---- residual epsilons ----
        self.epsilons = nn.ParameterList([
            nn.Parameter(torch.zeros((self.final_d, 1)),
                         requires_grad=args['use_epsilons'])
            for _ in range(self.layers)
        ])

        # ---- embedding/projection ----
        self.lin1 = nn.Linear(self.input_dim, self.hidden_dim)
        if self.second_linear:
            self.lin12 = nn.Linear(self.hidden_dim, self.hidden_dim)
        self.lin2 = nn.Linear(self.hidden_dim, self.output_dim)

        # ---- polynomial coefficients (convex combo, like your Chebyshev) ----
        self.poly_logits = nn.Parameter(torch.zeros(self.K + 1))
        assert self.poly_logits.numel() == self.K + 1

        # ---- high-pass skip ----
        self.hp_alpha = nn.Parameter(torch.tensor(0.0))

        # sanity for parameters
        if self.polynomial_type == 'Gegenbauer':
            if not (self.gc_lambda > 0.0):
                warnings.warn("gegenbauer_lambda must be > 0; clamping to 0.1")
                self.gc_lambda = max(0.1, self.gc_lambda)
        if self.polynomial_type == 'Jacobi':
            if not (self.jac_alpha > -1.0 and self.jac_beta > -1.0):
                warnings.warn("Jacobi requires alpha,beta > -1; clamping to -0.9")
                self.jac_alpha = max(self.jac_alpha, -0.9)
                self.jac_beta  = max(self.jac_beta,  -0.9)

    # ---------- utilities: L@v and Lhat@v ----------
    def _apply_L(self, idx, vals, v):
        return torch_sparse.spmm(idx, vals, v.size(0), v.size(0), v)

    def _apply_Lhat(self, idx, vals, v):
        # scale L to [-1,1]: Lhat = (2/λ_max) * L - I
        Lv = self._apply_L(idx, vals, v)
        return (2.0 / self.lambda_max) * Lv - v

    # ---------- polynomial evaluation on a vector x ----------
    def _poly_eval(self, idx, vals, x):
        """Return p(L) x using the chosen polynomial basis and learned coefficients."""
        K = self.K
        w = F.softmax(self.poly_logits, dim=0)  # convex mixture (matches your Chebyshev style)

        # Helpers for consistent accumulation
        def add(acc, k, vec):
            return acc + (w[k] * vec)

        # Common: we need Lhat for all bases used here
        Lhat = lambda v: self._apply_Lhat(idx, vals, v)

        poly = self.polynomial_type

        # --- Chebyshev family ---
        if poly in ('ChebyshevType1', 'Chebyshev'):
            # T0 = x; T1 = Lhat x; T_{k+1} = 2 Lhat T_k - T_{k-1}
            T0 = x
            T1 = Lhat(x) if K >= 1 else None
            out = w[0] * T0
            if K >= 1: out = add(out, 1, T1)
            for k in range(1, K):
                LT1 = Lhat(T1)
                Tk1 = 2.0 * LT1 - T0
                out = add(out, k+1, Tk1)
                T0, T1 = T1, Tk1
            return out

        if poly == 'ChebyshevType2':
            # U0 = x; U1 = 2 Lhat x; U_{k+1} = 2 Lhat U_k - U_{k-1}
            U0 = x
            U1 = 2.0 * Lhat(x) if K >= 1 else None
            out = w[0] * U0
            if K >= 1: out = add(out, 1, U1)
            for k in range(1, K):
                LU1 = Lhat(U1)
                Uk1 = 2.0 * LU1 - U0
                out = add(out, k+1, Uk1)
                U0, U1 = U1, Uk1
            return out

        if poly == 'ChebyshevType3':
            # V0 = x; V1 = 2 Lhat x - x; V_{k+1} = 2 Lhat V_k - V_{k-1}
            V0 = x
            V1 = (2.0 * Lhat(x) - x) if K >= 1 else None
            out = w[0] * V0
            if K >= 1: out = add(out, 1, V1)
            for k in range(1, K):
                LV1 = Lhat(V1)
                Vk1 = 2.0 * LV1 - V0
                out = add(out, k+1, Vk1)
                V0, V1 = V1, Vk1
            return out

        if poly == 'ChebyshevType4':
            # W0 = x; W1 = 2 Lhat x + x; W_{k+1} = 2 Lhat W_k - W_{k-1}
            W0 = x
            W1 = (2.0 * Lhat(x) + x) if K >= 1 else None
            out = w[0] * W0
            if K >= 1: out = add(out, 1, W1)
            for k in range(1, K):
                LW1 = Lhat(W1)
                Wk1 = 2.0 * LW1 - W0
                out = add(out, k+1, Wk1)
                W0, W1 = W1, Wk1
            return out

        # --- Legendre ---
        if poly == 'Legendre':
            # P0 = x; P1 = Lhat x
            P0 = x
            P1 = Lhat(x) if K >= 1 else None
            out = w[0] * P0
            if K >= 1: out = add(out, 1, P1)
            for k in range(1, K):
                ak = (2.0 * k + 1.0) / (k + 1.0)
                ck = k / (k + 1.0)
                LP1 = Lhat(P1)
                Pk1 = ak * LP1 - ck * P0
                out = add(out, k+1, Pk1)
                P0, P1 = P1, Pk1
            return out

        # --- Gegenbauer (λ>0) ---
        if poly == 'Gegenbauer':
            lam = max(self.gc_lambda, 1e-3)
            C0 = x
            C1 = (2.0 * lam) * Lhat(x) if K >= 1 else None
            out = w[0] * C0
            if K >= 1: out = add(out, 1, C1)
            for k in range(1, K):
                ak = 2.0 * (k + lam) / (k + 1.0)
                ck = (k + 2.0 * lam - 1.0) / (k + 1.0)
                LC1 = Lhat(C1)
                Ck1 = ak * LC1 - ck * C0
                out = add(out, k+1, Ck1)
                C0, C1 = C1, Ck1
            return out

        # --- Jacobi (α,β>-1) ---
        if poly == 'Jacobi':
            a = self.jac_alpha
            b = self.jac_beta
            # P0 = x
            P0 = x
            out = w[0] * P0
            if K >= 1:
                # P1 = c1 * Lhat(P0) + c0 * P0
                den = (a + b + 2.0)
                c1 = den / 2.0
                c0 = (a - b) / (den + 0.0)
                P1 = c1 * Lhat(P0) + c0 * P0
                out = add(out, 1, P1)
                for k in range(1, K):
                    # P_{k+1} = (A_k * Lhat + B_k) P_k - C_k P_{k-1}
                    den1 = 2.0 * k + a + b
                    den2 = den1 + 2.0
                    # A_k
                    Ak = 2.0 * (k + 1.0) * (k + a + b + 1.0) / ((den1 + 1.0) * den2 + self._eps)
                    # B_k
                    Bk = ((b * b - a * a) /
                          (den1 * den2 + self._eps))
                    # C_k
                    Ck = 2.0 * (k + a) * (k + b) / (den1 * (den1 + 1.0) + self._eps)

                    LP1 = Lhat(P1)
                    Pk1 = Ak * LP1 + Bk * P1 - Ck * P0
                    out = add(out, k+1, Pk1)
                    P0, P1 = P1, Pk1
            return out

        raise ValueError(f"Unknown polynomial_type: {self.polynomial_type}")

    def forward(self, x):
        # 1) embedding + dropout + act
        if self.use_embedding:
            x = F.dropout(x, p=self.input_dropout, training=self.training)
            x = self.lin1(x)
            if self.use_act:
                x = F.elu(x)

        # 2) optional second linear + sheaf-dropout -> flatten
        x = F.dropout(x, p=self.dropout if self.second_linear else self.sheaf_dropout, training=self.training)
        if self.second_linear:
            x = self.lin12(x)
        x = x.view(self.graph_size * self.final_d, -1)

        # 3) diffusion layers
        x0, maps = x, None
        for layer in range(self.layers):
            # (re)learn diag maps and build Laplacian
            if layer == 0 or self.nonlinear:
                xm = F.dropout(x, p=self.sheaf_dropout if layer > 0 else 0., training=self.training)
                xm = xm.reshape(self.graph_size, -1)
                learner = self.sheaf_learners[layer]
                maps = (learner(xm, self.edge_index, maps)
                        if isinstance(learner, RotationInvariantSheafLearner)
                        else learner(xm, self.edge_index))
                L, trans_maps = self.laplacian_builder(maps)
                self.sheaf_learners[layer].set_L(trans_maps)
                idx, vals = L

            # ---- polynomial spectral filtering p(L) x ----
            T0 = x
            Lx0 = self._apply_L(idx, vals, T0)  # for HP skip
            x_poly = self._poly_eval(idx, vals, x)

            # 4) high-pass reinjection
            hp = x0 - (1.0 / self.lambda_max) * Lx0
            x = x_poly + self.hp_alpha * hp

            # 5) residual + nonlinearity
            x = F.dropout(x, p=self.dropout, training=self.training)
            if self.use_act:
                x = F.elu(x)
            coeff = (1 + torch.tanh(self.epsilons[layer]).tile(self.graph_size, 1))
            x = coeff * x0 - x
            x0 = x

        # 6) projection to output
        x = x.reshape(self.graph_size, -1)
        x = self.lin2(x)
        return x if getattr(self, "task", None) == "regression" else F.log_softmax(x, dim=1)














class DiscreteBundleSheafDiffusionPolynomial(SheafDiffusion):
    """Discrete Sheaf Diffusion with bundle maps + configurable polynomial spectral filter + HP skip."""
    def __init__(self, edge_index, args, K=15):
        super().__init__(edge_index, args)
        assert args['d'] > 1
        assert not self.deg_normalised

        # ---- polynomial config / λ_max ----
        self.polynomial_type = str(args.get('polynomial_type', 'ChebyshevType1'))
        if self.polynomial_type.lower() == 'chebyshev':
            self.polynomial_type = 'ChebyshevType1'

        self.K = int(args.get('poly_layers_K', args.get('chebyshev_layers_K', K)))
        self.gc_lambda = float(args.get('gegenbauer_lambda', 1.0))  # > 0
        self.jac_alpha = float(args.get('jacobi_alpha', 0.0))       # > -1
        self.jac_beta  = float(args.get('jacobi_beta', 0.0))        # > -1
        self._eps = 1e-8

        self.lambda_max_choice = args.get('lambda_max_choice', 'analytic')
        assert self.lambda_max_choice in ('analytic', 'iterative', None)

        if self.normalised:
            self.lambda_max = 2.0
        else:
            if self.lambda_max_choice == 'analytic':
                ones = torch.ones(edge_index.size(1), device=self.device)
                deg  = torch.zeros(self.graph_size, device=self.device)
                deg.scatter_add_(0, edge_index[0], ones)
                self.lambda_max = 2.0 * deg.max().item()
            else:
                E = edge_index.shape[1]
                triv_maps = torch.eye(self.d, device=self.device).unsqueeze(0).expand(E, self.d, self.d)
                tmp_builder = lb.NormConnectionLaplacianBuilder(
                    self.graph_size, edge_index, d=self.d,
                    add_hp=self.add_hp, add_lp=self.add_lp, orth_map=self.orth_trans
                )
                (idx, vals), _ = tmp_builder(triv_maps)
                Nd = self.graph_size * self.final_d
                self.lambda_max = estimate_largest_eig(idx, vals, Nd)

        # ---- linear maps ----
        self.lin_right_weights = nn.ModuleList()
        self.lin_left_weights  = nn.ModuleList()
        for _ in range(self.layers):
            r = nn.Linear(self.hidden_channels, self.hidden_channels, bias=False)
            nn.init.orthogonal_(r.weight.data); self.lin_right_weights.append(r)
        for _ in range(self.layers):
            l = nn.Linear(self.final_d, self.final_d, bias=False)
            nn.init.eye_(l.weight.data); self.lin_left_weights.append(l)

        # ---- sheaf learners / edge weights ----
        self.sheaf_learners = nn.ModuleList()
        self.weight_learners = nn.ModuleList()
        num_sheaf_learners = min(self.layers, self.layers if self.nonlinear else 1)
        for _ in range(num_sheaf_learners):
            if self.sparse_learner:
                self.sheaf_learners.append(
                    LocalConcatSheafLearnerVariant(self.final_d, self.hidden_channels,
                                                   out_shape=(self.get_param_size(),), sheaf_act=self.sheaf_act)
                )
            elif self.rotation_learner:
                self.sheaf_learners.append(
                    RotationInvariantSheafLearner(self.d, self.hidden_channels, self.edge_index, self.graph_size,
                                                  time_dep=self.time_dep,
                                                  transform=Orthogonal(d=self.d, orthogonal_map=self.orth_trans),
                                                  out_shape=(self.get_param_size(),), sheaf_act=self.sheaf_act)
                )
            else:
                self.sheaf_learners.append(
                    LocalConcatSheafLearner(self.hidden_dim,
                                            out_shape=(self.get_param_size(),),
                                            sheaf_act=self.sheaf_act)
                )
            if self.use_edge_weights:
                self.weight_learners.append(EdgeWeightLearner(self.hidden_dim, edge_index))

        # ---- Laplacian builder ----
        self.laplacian_builder = lb.NormConnectionLaplacianBuilder(
            self.graph_size, edge_index, d=self.d, add_hp=self.add_hp,
            add_lp=self.add_lp, orth_map=self.orth_trans
        )

        # ---- residual epsilons, embed/proj, polynomial mix ----
        self.epsilons = nn.ParameterList([
            nn.Parameter(torch.zeros((self.final_d, 1)), requires_grad=args['use_epsilons'])
            for _ in range(self.layers)
        ])
        self.lin1 = nn.Linear(self.input_dim, self.hidden_dim)
        if self.second_linear:
            self.lin12 = nn.Linear(self.hidden_dim, self.hidden_dim)
        self.lin2 = nn.Linear(self.hidden_dim, self.output_dim)

        self.poly_logits = nn.Parameter(torch.zeros(self.K + 1))  # softmax mixture
        self.hp_alpha = nn.Parameter(torch.tensor(0.0))

        if self.polynomial_type == 'Gegenbauer' and not (self.gc_lambda > 0.0):
            warnings.warn("gegenbauer_lambda must be > 0; clamping to 0.1")
            self.gc_lambda = max(0.1, self.gc_lambda)
        if self.polynomial_type == 'Jacobi' and not (self.jac_alpha > -1.0 and self.jac_beta > -1.0):
            warnings.warn("Jacobi requires alpha,beta > -1; clamping to -0.9")
            self.jac_alpha = max(self.jac_alpha, -0.9)
            self.jac_beta  = max(self.jac_beta,  -0.9)

    def get_param_size(self):
        # Match the builder’s expectation:
        # - matrix_exp / cayley: allow skew + diag  -> d(d+1)/2
        # - others (e.g., householder): skew only    -> d(d-1)/2
        if self.orth_trans in ('matrix_exp', 'cayley'):
            return self.d * (self.d + 1) // 2
        else:
            return self.d * (self.d - 1) // 2

    def left_right_linear(self, x, left, right):
        if self.left_weights:
            x = x.t().reshape(-1, self.final_d)
            x = left(x)
            x = x.reshape(-1, self.graph_size * self.final_d).t()
        if self.right_weights:
            x = right(x)
        return x

    def update_edge_index(self, edge_index):
        super().update_edge_index(edge_index)
        for w in self.weight_learners:
            w.update_edge_index(edge_index)

    def _prepare_maps_for_builder(self, maps: torch.Tensor) -> torch.Tensor:
        """Ensure correct per-edge parameter count for the chosen orth_map."""
        E = self.edge_index.size(1)
        expect_full = self.orth_trans in ('matrix_exp', 'cayley')
        P_full  = self.d * (self.d + 1) // 2
        P_skew  = self.d * (self.d - 1) // 2
        P_skew1 = P_skew + 1  # (skew + single diag scalar), optional convenience

        if maps.dim() == 1:
            maps = maps.unsqueeze(1)
        maps = maps.contiguous().view(E, -1)

        if expect_full:
            if maps.size(1) == P_full:
                return maps
            if maps.size(1) == P_skew1:
                skew = maps[:, :P_skew]
                diag_scalar = maps[:, -1:].expand(-1, self.d)  # (E, d)
                return torch.cat([skew, diag_scalar], dim=1)
            raise RuntimeError(f"Expected {P_full} (or {P_skew1}) params/edge for '{self.orth_trans}', got {maps.size(1)}")
        else:
            if maps.size(1) == P_skew:
                return maps
            if maps.size(1) == P_full:
                return maps[:, :P_skew]
            raise RuntimeError(f"Expected {P_skew} params/edge for '{self.orth_trans}', got {maps.size(1)}")

    # ---------- L and Lhat ----------
    def _apply_L(self, idx, vals, v):
        return torch_sparse.spmm(idx, vals, v.size(0), v.size(0), v)

    def _apply_Lhat(self, idx, vals, v):
        Lv = self._apply_L(idx, vals, v)
        return (2.0 / self.lambda_max) * Lv - v

    # ---------- polynomial evaluation ----------
    def _poly_eval(self, idx, vals, x):
        K = self.K
        w = F.softmax(self.poly_logits, dim=0)
        Lhat = lambda v: self._apply_Lhat(idx, vals, v)
        add = lambda acc, k, vec: acc + (w[k] * vec)
        poly = self.polynomial_type

        if poly in ('ChebyshevType1', 'Chebyshev'):
            T0 = x
            out = w[0] * T0
            if K >= 1:
                T1 = Lhat(x)
                out = add(out, 1, T1)
                for k in range(1, K):
                    LT1 = Lhat(T1)
                    Tk1 = 2.0 * LT1 - T0
                    out = add(out, k+1, Tk1)
                    T0, T1 = T1, Tk1
            return out

        if poly == 'ChebyshevType2':
            U0 = x
            out = w[0] * U0
            if K >= 1:
                U1 = 2.0 * Lhat(x)
                out = add(out, 1, U1)
                for k in range(1, K):
                    LU1 = Lhat(U1)
                    Uk1 = 2.0 * LU1 - U0
                    out = add(out, k+1, Uk1)
                    U0, U1 = U1, Uk1
            return out

        if poly == 'ChebyshevType3':
            V0 = x
            out = w[0] * V0
            if K >= 1:
                V1 = 2.0 * Lhat(x) - x
                out = add(out, 1, V1)
                for k in range(1, K):
                    LV1 = Lhat(V1)
                    Vk1 = 2.0 * LV1 - V0
                    out = add(out, k+1, Vk1)
                    V0, V1 = V1, Vk1
            return out

        if poly == 'ChebyshevType4':
            W0 = x
            out = w[0] * W0
            if K >= 1:
                W1 = 2.0 * Lhat(x) + x
                out = add(out, 1, W1)
                for k in range(1, K):
                    LW1 = Lhat(W1)
                    Wk1 = 2.0 * LW1 - W0
                    out = add(out, k+1, Wk1)
                    W0, W1 = W1, Wk1
            return out

        if poly == 'Legendre':
            P0 = x
            out = w[0] * P0
            if K >= 1:
                P1 = Lhat(x)
                out = add(out, 1, P1)
                for k in range(1, K):
                    ak = (2.0 * k + 1.0) / (k + 1.0)
                    ck = k / (k + 1.0)
                    LP1 = Lhat(P1)
                    Pk1 = ak * LP1 - ck * P0
                    out = add(out, k+1, Pk1)
                    P0, P1 = P1, Pk1
            return out

        if poly == 'Gegenbauer':
            lam = max(self.gc_lambda, 1e-3)
            C0 = x
            out = w[0] * C0
            if K >= 1:
                C1 = (2.0 * lam) * Lhat(x)
                out = add(out, 1, C1)
                for k in range(1, K):
                    ak = 2.0 * (k + lam) / (k + 1.0)
                    ck = (k + 2.0 * lam - 1.0) / (k + 1.0)
                    LC1 = Lhat(C1)
                    Ck1 = ak * LC1 - ck * C0
                    out = add(out, k+1, Ck1)
                    C0, C1 = C1, Ck1
            return out

        if poly == 'Jacobi':
            a, b = self.jac_alpha, self.jac_beta
            P0 = x
            out = w[0] * P0
            if K >= 1:
                den = (a + b + 2.0)
                c1 = den / 2.0
                c0 = (a - b) / (den + 0.0)
                P1 = c1 * Lhat(P0) + c0 * P0
                out = add(out, 1, P1)
                for k in range(1, K):
                    den1 = 2.0 * k + a + b
                    den2 = den1 + 2.0
                    Ak = 2.0 * (k + 1.0) * (k + a + b + 1.0) / ((den1 + 1.0) * den2 + self._eps)
                    Bk = ((b * b - a * a) / (den1 * den2 + self._eps))
                    Ck = 2.0 * (k + a) * (k + b) / (den1 * (den1 + 1.0) + self._eps)
                    LP1 = Lhat(P1)
                    Pk1 = Ak * LP1 + Bk * P1 - Ck * P0
                    out = add(out, k+1, Pk1)
                    P0, P1 = P1, Pk1
            return out

        raise ValueError(f"Unknown polynomial_type: {self.polynomial_type}")

    def forward(self, x):
        # embedding
        if self.use_embedding:
            x = F.dropout(x, p=self.input_dropout, training=self.training)
            x = self.lin1(x)
            if self.use_act:
                x = F.elu(x)

        x = F.dropout(x, p=self.dropout if self.second_linear else self.sheaf_dropout, training=self.training)
        if self.second_linear:
            x = self.lin12(x)
        x = x.view(self.graph_size * self.final_d, -1)

        x0, L = x, None

        for layer in range(self.layers):
            # (re)learn maps
            if layer == 0 or self.nonlinear:
                xm = F.dropout(x, p=self.sheaf_dropout if layer > 0 else 0., training=self.training)
                xm = xm.reshape(self.graph_size, -1)

                learner = self.sheaf_learners[layer]
                maps = learner(xm, self.edge_index) if not isinstance(learner, RotationInvariantSheafLearner) \
                       else learner(xm, self.edge_index, None)
                maps = self._prepare_maps_for_builder(maps)

                # edge weights -> (E,1)
                E = self.edge_index.size(1)
                if self.use_edge_weights:
                    ew = self.weight_learners[layer](xm, self.edge_index)
                    if ew.dim() == 1: ew = ew.unsqueeze(1)
                else:
                    ew = xm.new_ones(E, 1)

                L, trans_maps = self.laplacian_builder(maps, ew)
                self.sheaf_learners[layer].set_L(trans_maps)
                idx, vals = L

            # linear sandwich
            x = F.dropout(x, p=self.dropout, training=self.training)
            x = self.left_right_linear(x, self.lin_left_weights[layer], self.lin_right_weights[layer])

            # polynomial filter p(L) x
            T0 = x
            Lx0 = self._apply_L(idx, vals, T0)  # for HP skip
            x_poly = self._poly_eval(idx, vals, x)

            # high-pass skip + activation + residual
            hp = x0 - (1.0 / self.lambda_max) * Lx0
            x = x_poly + self.hp_alpha * hp
            if self.use_act:
                x = F.elu(x)

            x0 = (1 + torch.tanh(self.epsilons[layer]).tile(self.graph_size, 1)) * x0 - x
            x = x0

        x = x.reshape(self.graph_size, -1)
        x = self.lin2(x)
        return x if getattr(self, "task", None) == "regression" else F.log_softmax(x, dim=1)















class DiscreteGeneralSheafDiffusionPolynomial(SheafDiffusion):
    """Discrete Sheaf Diffusion with general maps + configurable polynomial spectral filter + HP skip."""
    def __init__(self, edge_index, args, K=15):
        super().__init__(edge_index, args)
        assert args['d'] > 1

        # ---- polynomial config / λ_max ----
        self.polynomial_type = str(args.get('polynomial_type', 'ChebyshevType1'))
        if self.polynomial_type.lower() == 'chebyshev':
            self.polynomial_type = 'ChebyshevType1'

        self.K = int(args.get('poly_layers_K', args.get('chebyshev_layers_K', K)))
        self.gc_lambda = float(args.get('gegenbauer_lambda', 1.0))  # > 0
        self.jac_alpha = float(args.get('jacobi_alpha', 0.0))       # > -1
        self.jac_beta  = float(args.get('jacobi_beta', 0.0))        # > -1
        self._eps = 1e-8

        self.lambda_max_choice = args.get('lambda_max_choice', 'analytic')
        assert self.lambda_max_choice in ('analytic', 'iterative', None)

        if self.normalised:
            self.lambda_max = 2.0
        else:
            if self.lambda_max_choice == 'analytic':
                ones = torch.ones(edge_index.size(1), device=self.device)
                deg  = torch.zeros(self.graph_size, device=self.device)
                deg.scatter_add_(0, edge_index[0], ones)
                self.lambda_max = 2.0 * deg.max().item()
            else:
                E = edge_index.shape[1]
                triv_maps = torch.eye(self.d, device=self.device).unsqueeze(0).expand(E, self.d, self.d)
                tmp_builder = lb.GeneralLaplacianBuilder(
                    self.graph_size, edge_index, d=self.d,
                    add_lp=self.add_lp, add_hp=self.add_hp,
                    normalised=self.normalised, deg_normalised=self.deg_normalised
                )
                (idx, vals), _ = tmp_builder(triv_maps)
                Nd = self.graph_size * self.final_d
                self.lambda_max = estimate_largest_eig(idx, vals, Nd)

        # ---- linear maps ----
        self.lin_right_weights = nn.ModuleList()
        self.lin_left_weights  = nn.ModuleList()
        for _ in range(self.layers):
            r = nn.Linear(self.hidden_channels, self.hidden_channels, bias=False)
            nn.init.orthogonal_(r.weight.data)
            self.lin_right_weights.append(r)
        for _ in range(self.layers):
            l = nn.Linear(self.final_d, self.final_d, bias=False)
            nn.init.eye_(l.weight.data)
            self.lin_left_weights.append(l)

        # ---- sheaf learners (full d×d maps) ----
        self.sheaf_learners = nn.ModuleList()
        self.weight_learners = nn.ModuleList()  # kept for API symmetry if later enabled
        num_sheaf_learners = min(self.layers, self.layers if self.nonlinear else 1)
        for _ in range(num_sheaf_learners):
            if self.sparse_learner:
                self.sheaf_learners.append(
                    LocalConcatSheafLearnerVariant(self.final_d, self.hidden_channels,
                                                   out_shape=(self.d, self.d), sheaf_act=self.sheaf_act)
                )
            elif self.rotation_learner:
                self.sheaf_learners.append(
                    RotationInvariantSheafLearner(self.d, self.hidden_channels,
                                                  self.edge_index, self.graph_size,
                                                  time_dep=self.time_dep,
                                                  out_shape=(self.d, self.d),
                                                  sheaf_act=self.sheaf_act)
                )
            else:
                self.sheaf_learners.append(
                    LocalConcatSheafLearner(self.hidden_dim,
                                            out_shape=(self.d, self.d),
                                            sheaf_act=self.sheaf_act)
                )

        # ---- Laplacian builder ----
        self.laplacian_builder = lb.GeneralLaplacianBuilder(
            self.graph_size, edge_index, d=self.d,
            add_lp=self.add_lp, add_hp=self.add_hp,
            normalised=self.normalised, deg_normalised=self.deg_normalised
        )

        # ---- residual, embed/proj, polynomial mix ----
        self.epsilons = nn.ParameterList([
            nn.Parameter(torch.zeros((self.final_d, 1)), requires_grad=args['use_epsilons'])
            for _ in range(self.layers)
        ])
        self.lin1 = nn.Linear(self.input_dim, self.hidden_dim)
        if self.second_linear:
            self.lin12 = nn.Linear(self.hidden_dim, self.hidden_dim)
        self.lin2 = nn.Linear(self.hidden_dim, self.output_dim)

        self.poly_logits = nn.Parameter(torch.zeros(self.K + 1))  # softmax mixture
        self.hp_alpha = nn.Parameter(torch.tensor(0.0))

        if self.polynomial_type == 'Gegenbauer' and not (self.gc_lambda > 0.0):
            warnings.warn("gegenbauer_lambda must be > 0; clamping to 0.1")
            self.gc_lambda = max(0.1, self.gc_lambda)
        if self.polynomial_type == 'Jacobi' and not (self.jac_alpha > -1.0 and self.jac_beta > -1.0):
            warnings.warn("Jacobi requires alpha,beta > -1; clamping to -0.9")
            self.jac_alpha = max(self.jac_alpha, -0.9)
            self.jac_beta  = max(self.jac_beta,  -0.9)

    # ---------- L and Lhat ----------
    def _apply_L(self, idx, vals, v):
        return torch_sparse.spmm(idx, vals, v.size(0), v.size(0), v)

    def _apply_Lhat(self, idx, vals, v):
        Lv = self._apply_L(idx, vals, v)
        return (2.0 / self.lambda_max) * Lv - v

    # ---------- polynomial evaluation ----------
    def _poly_eval(self, idx, vals, x):
        K = self.K
        w = F.softmax(self.poly_logits, dim=0)
        Lhat = lambda v: self._apply_Lhat(idx, vals, v)
        add = lambda acc, k, vec: acc + (w[k] * vec)
        poly = self.polynomial_type

        if poly in ('ChebyshevType1', 'Chebyshev'):
            T0 = x
            out = w[0] * T0
            if K >= 1:
                T1 = Lhat(x)
                out = add(out, 1, T1)
                for k in range(1, K):
                    LT1 = Lhat(T1)
                    Tk1 = 2.0 * LT1 - T0
                    out = add(out, k+1, Tk1)
                    T0, T1 = T1, Tk1
            return out

        if poly == 'ChebyshevType2':
            U0 = x
            out = w[0] * U0
            if K >= 1:
                U1 = 2.0 * Lhat(x)
                out = add(out, 1, U1)
                for k in range(1, K):
                    LU1 = Lhat(U1)
                    Uk1 = 2.0 * LU1 - U0
                    out = add(out, k+1, Uk1)
                    U0, U1 = U1, Uk1
            return out

        if poly == 'ChebyshevType3':
            V0 = x
            out = w[0] * V0
            if K >= 1:
                V1 = 2.0 * Lhat(x) - x
                out = add(out, 1, V1)
                for k in range(1, K):
                    LV1 = Lhat(V1)
                    Vk1 = 2.0 * LV1 - V0
                    out = add(out, k+1, Vk1)
                    V0, V1 = V1, Vk1
            return out

        if poly == 'ChebyshevType4':
            W0 = x
            out = w[0] * W0
            if K >= 1:
                W1 = 2.0 * Lhat(x) + x
                out = add(out, 1, W1)
                for k in range(1, K):
                    LW1 = Lhat(W1)
                    Wk1 = 2.0 * LW1 - W0
                    out = add(out, k+1, Wk1)
                    W0, W1 = W1, Wk1
            return out

        if poly == 'Legendre':
            P0 = x
            out = w[0] * P0
            if K >= 1:
                P1 = Lhat(x)
                out = add(out, 1, P1)
                for k in range(1, K):
                    ak = (2.0 * k + 1.0) / (k + 1.0)
                    ck = k / (k + 1.0)
                    LP1 = Lhat(P1)
                    Pk1 = ak * LP1 - ck * P0
                    out = add(out, k+1, Pk1)
                    P0, P1 = P1, Pk1
            return out

        if poly == 'Gegenbauer':
            lam = max(self.gc_lambda, 1e-3)
            C0 = x
            out = w[0] * C0
            if K >= 1:
                C1 = (2.0 * lam) * Lhat(x)
                out = add(out, 1, C1)
                for k in range(1, K):
                    ak = 2.0 * (k + lam) / (k + 1.0)
                    ck = (k + 2.0 * lam - 1.0) / (k + 1.0)
                    LC1 = Lhat(C1)
                    Ck1 = ak * LC1 - ck * C0
                    out = add(out, k+1, Ck1)
                    C0, C1 = C1, Ck1
            return out

        if poly == 'Jacobi':
            a, b = self.jac_alpha, self.jac_beta
            P0 = x
            out = w[0] * P0
            if K >= 1:
                den = (a + b + 2.0)
                c1 = den / 2.0
                c0 = (a - b) / (den + 0.0)
                P1 = c1 * Lhat(P0) + c0 * P0
                out = add(out, 1, P1)
                for k in range(1, K):
                    den1 = 2.0 * k + a + b
                    den2 = den1 + 2.0
                    Ak = 2.0 * (k + 1.0) * (k + a + b + 1.0) / ((den1 + 1.0) * den2 + self._eps)
                    Bk = ((b * b - a * a) / (den1 * den2 + self._eps))
                    Ck = 2.0 * (k + a) * (k + b) / (den1 * (den1 + 1.0) + self._eps)
                    LP1 = Lhat(P1)
                    Pk1 = Ak * LP1 + Bk * P1 - Ck * P0
                    out = add(out, k+1, Pk1)
                    P0, P1 = P1, Pk1
            return out

        raise ValueError(f"Unknown polynomial_type: {self.polynomial_type}")

    def left_right_linear(self, x, left, right):
        if self.left_weights:
            x = x.t().reshape(-1, self.final_d)
            x = left(x)
            x = x.reshape(-1, self.graph_size * self.final_d).t()
        if self.right_weights:
            x = right(x)
        return x

    def forward(self, x):
        # embedding
        if self.use_embedding:
            x = F.dropout(x, p=self.input_dropout, training=self.training)
            x = self.lin1(x)
            if self.use_act:
                x = F.elu(x)

        x = F.dropout(x, p=self.dropout if self.second_linear else self.sheaf_dropout, training=self.training)
        if self.second_linear:
            x = self.lin12(x)
        x = x.view(self.graph_size * self.final_d, -1)

        x0, L = x, None

        for layer in range(self.layers):
            # (re)learn maps
            if layer == 0 or self.nonlinear:
                xm = F.dropout(x, p=self.sheaf_dropout if layer > 0 else 0., training=self.training)
                xm = xm.reshape(self.graph_size, -1)
                learner = self.sheaf_learners[layer]
                maps = learner(xm, self.edge_index) if not isinstance(learner, RotationInvariantSheafLearner) \
                       else learner(xm, self.edge_index, None)
                L, trans_maps = self.laplacian_builder(maps)
                self.sheaf_learners[layer].set_L(trans_maps)
                idx, vals = L

            # linear sandwich
            x = F.dropout(x, p=self.dropout, training=self.training)
            x = self.left_right_linear(x, self.lin_left_weights[layer], self.lin_right_weights[layer])

            # polynomial filter p(L) x
            T0 = x
            Lx0 = self._apply_L(idx, vals, T0)  # for HP skip
            x_poly = self._poly_eval(idx, vals, x)

            # high-pass skip + activation + residual
            hp = x0 - (1.0 / self.lambda_max) * Lx0
            x = x_poly + self.hp_alpha * hp
            if self.use_act:
                x = F.elu(x)

            x0 = (1 + torch.tanh(self.epsilons[layer]).tile(self.graph_size, 1)) * x0 - x
            x = x0

        x = x.reshape(self.graph_size, -1)
        x = self.lin2(x)
        return x if getattr(self, "task", None) == "regression" else F.log_softmax(x, dim=1)
