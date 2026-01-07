# -*- coding: utf-8 -*-
"""
SAMBA model implementation
"""

import torch  # Import torch to work with tensors
import torch.nn as nn  # Import neural network modules
import torch.nn.functional as F  # Import functional helpers
from .mamba import Mamba  # Import the Mamba backbone


class SAMBA(nn.Module):
    """SAMBA: State-space Mamba with Graph Neural Networks for traffic prediction"""
    
    def __init__(self, model_args, hidden, inp, out, embed, cheb_k):
        super().__init__()  # Initialize parent nn.Module
        self.args = model_args  # Store model configuration
        
        # Mamba backbone
        self.mam1 = Mamba(model_args, hidden)  # Create the Mamba sequence model
        
        # Graph parameters
        self.cheb_k = cheb_k  # Chebyshev polynomial order
        self.gamma = nn.Parameter(torch.tensor(1.))  # Learnable gamma for Gaussian kernel
        
        # Learnable adjacency matrix and embedding
        self.adj = nn.Parameter(torch.randn(model_args.vocab_size, embed), requires_grad=True)  # Node embeddings
        self.embed_w = nn.Parameter(torch.randn(embed, embed), requires_grad=True)  # Embedding weights (not heavily used)
        
        # Chebyshev polynomial weights
        self.weights_pool = nn.Parameter(torch.FloatTensor(embed, cheb_k, inp, out))  # Weight pool for graph convolution
        self.bias_pool = nn.Parameter(torch.FloatTensor(embed, out))  # Bias pool for graph convolution
        
        # Output projections: one small MLP head per horizon
        self.seq_out = model_args.seq_out
        head_hidden = max(32, model_args.vocab_size // 2)
        self.heads = nn.ModuleList([
            nn.Sequential(
                nn.Linear(model_args.vocab_size, head_hidden),
                nn.ReLU(),
                nn.Linear(head_hidden, 1)
            ) for _ in range(self.seq_out)
        ])
    
    def gaussian_kernel_graph(self, E_A, x, gamma=1.0):
        """Generate graph adjacency matrix using Gaussian kernel"""
        x_mean = torch.mean(x, dim=0)  # Average across batch to stabilize values
        x_time = torch.mm(x_mean.permute(1, 0), x_mean)  # Compute feature covariance-like matrix
        
        N = E_A.size(0)  # Number of nodes
        # Expanding the dimensions to compute pairwise differences
        E_A_expanded = E_A.unsqueeze(0).expand(N, N, -1)  # Expand embeddings for pairwise distances
        E_A_T_expanded = E_A.unsqueeze(1).expand(N, N, -1)  # Expand transposed version
        # Pairwise squared Euclidean distances
        distance_matrix = torch.sum((E_A_expanded - E_A_T_expanded)**2, dim=2)  # Compute squared distances
        
        # Apply Gaussian kernel
        A = torch.exp(-gamma * distance_matrix)  # Convert distances to similarity
        
        # Apply dropout
        dr = nn.Dropout(0.35)  # Dropout layer to regularize adjacency
        
        # Normalize the adjacency matrix with softmax (row-wise)
        A = F.softmax(A, dim=1)  # Normalize each row to sum to 1
        
        return dr(A)  # Return dropped-out adjacency
    
    def forward(self, input_ids):
        """Forward pass through SAMBA model"""
        # Process through Mamba
        xx = self.mam1(input_ids)  # Sequence modeling to capture temporal patterns
        
        # Generate adjacency matrix using Gaussian kernel
        ADJ = self.gaussian_kernel_graph(self.adj, xx, gamma=self.gamma)  # Build adaptive graph
        
        # Identity matrix
        I = torch.eye(input_ids.size(2), device=input_ids.device)  # Identity for Chebyshev supports
        
        # Build Chebyshev polynomial support set
        support_set = [I, ADJ]  # Start with identity and adjacency
        
        for k in range(2, self.cheb_k):  # Create higher-order supports
            support_set.append(torch.matmul(2 * ADJ, support_set[-1]) - support_set[-2])  # Chebyshev recurrence
        
        supports = torch.stack(support_set, dim=0)  # Stack supports for computation
        
        # Apply Chebyshev graph convolution
        weights = torch.einsum('nd,dkio->nkio', self.adj, self.weights_pool)  # N, cheb_k, dim_in, dim_out generate weights per node
        bias = torch.matmul(self.adj, self.bias_pool)  # N, dim_out generate bias per node
        x_g = torch.einsum("knm,bmc->bknc", supports, xx.permute(0, 2, 1))  # B, cheb_k, N, dim_in aggregate neighbors
        x_g = x_g.permute(0, 2, 1, 3)  # B, N, cheb_k, dim_in reorder for multiplication
        out = torch.einsum('bnki,nkio->bno', x_g, weights) + bias  # B, N, D_OUT apply weights and add bias
        
        # Per-horizon independent heads
        out_seq = out.permute(0, 2, 1)  # B, seq_out, N
        preds = [self.heads[h](out_seq[:, h, :]) for h in range(self.seq_out)]  # list of B,1
        return torch.stack(preds, dim=1)  # B, seq_out, 1
