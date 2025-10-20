# Copyright 2022 Twitter, Inc.
# SPDX-License-Identifier: Apache-2.0

import torch
from torch import nn


class SheafDiffusion(nn.Module):
    """Base class for sheaf diffusion models."""

    def __init__(self, edge_index, args):
        super(SheafDiffusion, self).__init__()

        # Checking if size of each loal vector space on nodes/edges is >1.
        assert args['d'] > 0
        self.d = args['d']
        self.edge_index = edge_index    # Graph Connectivity: a tensor of shape [2, E], where E=num_edges.
        self.add_lp = args['add_lp']    # Add also a global high-pass channel (an extra-dim to capture alternating signals).
        self.add_hp = args['add_hp']    # Add also a global low-pass channel (an extra constant mode in every fiber).

        # You only “need” them if you want your diffusion to explicitly carry around a constant or alternating component 
        # alongside your d learnable dimensions. 
        # - Low-Pass Channel: Think of it as a 1­D feature that is the same on both ends of every edge (i.e. a constant or 
        #                     “all-ones” mapping). When you include it, you’re explicitly giving your model a way to represent 
        #                     and diffuse the globally constant component of your signal. This is exactly the subspace spanned 
        #                     by the usual graph Laplacian’s zero­eigenvector (the “all-ones” vector).
        # - High-Pass Channel: This is a 1­D feature that flips sign from one end of the edge to the other (i.e. an alternating 
        #                     mapping). It gives your model an explicit handle on the “bipartite” or sign­alternating component 
        #                     of the signal—something the standard Laplacian also picks up in its top nonzero eigenvector on 
        #                     bipartite graphs.
        self.final_d = self.d
        if self.add_hp:
            self.final_d += 1
        if self.add_lp:
            self.final_d += 1

        #self.hidden_dim = args['hidden_channels'] * self.final_d
        self.device = args['device']                        
        self.graph_size = args['graph_size']                # Number of nodes in the graph.
        self.layers = args['layers']                        # Number of diffusion layers in the model.
        self.normalised = args['normalised']                # If True, use a normalised (symmetric) sheaf diffusion. D^{-1/2}*L*D^{-1/2}. If False, use a non-normalised sheaf diffusion.
        self.deg_normalised = args['deg_normalised']        # If True, use a degree-normalised (degree) sheaf diffusion.  D^{-1}*L*D^{-1}. If False, use a non-degree-normalised sheaf diffusion.
        self.nonlinear = not args['linear']                 # If True, rebuild the sheaf at every layer. If False, use a single linear sheaf diffusion across all layers.
        self.input_dropout = args['input_dropout']          # Dropout to apply to the raw node features.
        self.dropout = args['dropout']                      # Dropout to apply between diffusion layers.
        self.left_weights = args['left_weights']            # Whether to learn left connection maps (i.e. the sheaf maps from nodes to edges).
        self.right_weights = args['right_weights']          # Whether to learn right connection maps (i.e. the sheaf maps from edges to nodes).
        self.sparse_learner = args['sparse_learner']        # Whether to use the “variant” local learner (which aggregates across the entire fiber dimension in a sparse way).
        self.use_act = args['use_act']                      # Whether to use an activation function after each diffusion step.
        self.input_dim = args['input_dim']
        self.hidden_channels = args['hidden_channels']
        self.output_dim = args['output_dim']
        self.sheaf_act = args['sheaf_act']                  # Which activation to use when building the sheaf maps.
        self.second_linear = args['second_linear']          # Whether to insert a second linear layer at the top of the network.
        self.orth_trans = args['orth']                      # If an orthogonal parameterization is requested for connection maps, which transform to use.
        self.use_edge_weights = args['edge_weights']        # Whether to learn edge weights in addition to connection maps.
        self.t = args['max_t']                              # (For the continuous ODE variants) how long to integrate (max_t).   
        self.time_range = torch.tensor([0.0, self.t], device=self.device)   #A small helper (only used by continuous models) to remember the integration interval
        self.laplacian_builder = None                       # Filled in by each subclass’s constructor, that knows how to turn a batch of per‐edge maps into a sparse Laplacian matrix.

        ############## Chebyshev-Diffusion ##############
        self.lambda_max_choice = args['lambda_max_choice']      # How to compute the maximum eigenvalue of the Laplacian. (Options: "analytic", "iterative")
        self.chebyshev_layers_K = args['chebyshev_layers_K']    # Number of Chebyshev layers to use in the Chebyshev variant of the sheaf diffusion.

        # In case we train with x1x2^T (rotation-invariant maps), we scale the dropout so that the
        # expected value of times a feature is used is the same as the original (i.e., the expected fraction 
        # of surviving terms matches the usual). 
        self.sheaf_dropout = self.dropout if not self.rotation_learner else pow(self.dropout/self.d,0.5)
        if args['dim_list'] == []:
            self.dim_list = [self.final_d,self.hidden_channels]
        else:
            self.dim_list = args['dim_list']
        self.hidden_dim = 1
        for di in self.dim_list:
            self.hidden_dim = self.hidden_dim*di
        self.use_embedding = args['use_embedding']

    def update_edge_index(self, edge_index):
        """ 
            Updates the edge_index of the model.
            This is useful when the graph connectivity changes, e.g., in dynamic graphs.
            """
        assert edge_index.max() <= self.graph_size
        self.edge_index = edge_index
        self.laplacian_builder = self.laplacian_builder.create_with_new_edge_index(edge_index)

    def grouped_parameters(self):
        """ 
            Groups the parameters of the model that define the sheaf maps versus others.
            Why --> In training we typically want to apply a different learning rate / weight-decay to the parameters 
            that define the sheaf maps (the per-edge connection maps) versus everything else (the usual MLP weights, 
            diffusion epsilons, etc.).
            """
        sheaf_learners, others = [], []
        for name, param in self.named_parameters():
            if "sheaf_learner" in name:
                sheaf_learners.append(param)
            else:
                others.append(param)
        #assert len(sheaf_learners) > 0
        assert len(sheaf_learners) + len(others) == len(list(self.parameters()))
        return sheaf_learners, others
