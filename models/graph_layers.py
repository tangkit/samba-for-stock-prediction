# -*- coding: utf-8 -*-
"""
Graph neural network layers
"""

import torch  # Import torch for tensor operations
import torch.nn as nn  # Import neural network building blocks
import torch.nn.functional as F  # Import functional utilities like activations and softmax


class gconv(nn.Module):
    """Graph convolution layer using Chebyshev polynomials"""
    
    def __init__(self, inp, hid, embed, cheb_k, n):
        super(gconv, self).__init__()  # Initialize parent nn.Module
        
        self.node_num = n  # Number of nodes in the graph
        self.inp = inp  # Input feature dimension
        self.cheb_k = cheb_k  # Order of Chebyshev polynomials
        
        # Learnable adjacency matrix
        self.adj = nn.Parameter(torch.randn(n, embed), requires_grad=True)  # Node embeddings to build adjacency
        
        # Chebyshev polynomial weights
        self.weights_pool = nn.Parameter(torch.FloatTensor(embed, cheb_k, inp, hid))  # Weight pool conditioned on embeddings
        self.bias_pool = nn.Parameter(torch.FloatTensor(embed, hid))  # Bias pool conditioned on embeddings
    
    def forward(self, x):
        """
        Args:
            x: shape [B, N, C], node_embeddings shaped [N, D] -> supports shaped [N, N]
        Returns:
            output: shape [B, N, C]
        """
        # Generate adjacency matrix
        ADJ = F.softmax(F.relu(torch.mm(self.adj, self.adj.transpose(0, 1))), dim=1)  # Build adaptive adjacency via embeddings
        
        # Build Chebyshev polynomial support set
        device = x.device
        support_set = [torch.eye(self.node_num, device=device), ADJ]  # Start with identity and adjacency
        
        for k in range(2, self.cheb_k):  # Build higher-order supports
            support_set.append(torch.matmul(2 * ADJ, support_set[-1]) - support_set[-2])  # Recurrence for Chebyshev polynomials
        
        supports = torch.stack(support_set, dim=0)  # Stack supports for batch use
        
        # Apply Chebyshev graph convolution
        weights = torch.einsum('nd,dkio->nkio', self.adj, self.weights_pool)  # N, cheb_k, dim_in, dim_out compute weights per node
        bias = torch.matmul(self.adj, self.bias_pool)  # N, dim_out compute bias per node
        x_g = torch.einsum("knm,bmc->bknc", supports, x)  # B, cheb_k, N, dim_in aggregate neighbor info
        x_g = x_g.permute(0, 2, 1, 3)  # B, N, cheb_k, dim_in reorder dimensions for multiplication
        out_6 = torch.einsum('bnki,nkio->bno', x_g, weights) + bias  # B, N, D_OUT apply weights and add bias
        
        return out_6  # Return convolved features


class AVWGCN(nn.Module):
    """Adaptive Vertex-wise Graph Convolutional Network"""
    
    def __init__(self, dim_in, hid, cheb_k, n):
        super(AVWGCN, self).__init__()  # Initialize parent nn.Module
        
        self.node_num = n  # Number of nodes
        self.inp = dim_in  # Input feature dimension
        self.cheb_k = cheb_k  # Chebyshev order
        
        # Node embeddings for adaptive adjacency matrix
        self.node_embeddings = nn.Parameter(torch.randn(n, dim_in, dim_in), requires_grad=True)  # Learnable embeddings per node
        
        # Chebyshev polynomial weights
        self.weights_pool = nn.Parameter(torch.FloatTensor(cheb_k, n, dim_in, hid))  # Weight pool per node and order
        self.bias_pool = nn.Parameter(torch.FloatTensor(n, hid))  # Bias per node
    
    def forward(self, x):
        """
        Args:
            x: shape [B, N, C], node_embeddings shaped [N, D] -> supports shaped [N, N]
        Returns:
            output: shape [B, N, C]
        """
        # Generate adaptive supports
        supports = F.softmax(F.relu(self.node_embeddings), dim=2)  # Softmax over last dim to build support matrices
        
        device = x.device
        I = torch.eye(self.inp, device=device)  # Identity matrix for each node
        I2 = I[None, :, :].repeat(x.size(1), 1, 1)  # Repeat identity for stacking
        
        support_set = [I2, supports]  # Start support list with identity and learned supports
        supports = torch.stack(support_set, dim=0)  # Stack into one tensor
        
        # Apply graph convolution
        x_g = torch.einsum("bnc,kncm->bknm", x, supports)  # B, cheb_k, N, dim_in aggregate neighbors
        x_gconv = torch.einsum('bknm,knmo->bno', x_g, self.weights_pool) + self.bias_pool  # b, N, dim_out apply weights and bias
        
        return x_gconv  # Return convolved features
