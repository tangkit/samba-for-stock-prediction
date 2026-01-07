# -*- coding: utf-8 -*-
"""
Normalization layers
"""

import torch  # Import torch to work with tensors
import torch.nn as nn  # Import torch.nn to access neural network layers


class RMSNorm(nn.Module):
    """Root Mean Square Layer Normalization"""
    
    def __init__(self, d_model: int, eps: float = 1e-5):
        super().__init__()  # Initialize parent nn.Module
        self.eps = eps  # Small constant to avoid division by zero
        self.weight = nn.Parameter(torch.ones(d_model))  # Learnable scale for each feature
    
    def forward(self, x):
        output = x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + self.eps) * self.weight  # Scale inputs by inverse RMS
        return output  # Return normalized tensor
