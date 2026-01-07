# -*- coding: utf-8 -*-
"""
Mamba block implementation with selective state space modeling
"""

import math  # Import math for any mathematical helpers (not heavily used here)
import torch  # Import torch to work with tensors
import torch.nn as nn  # Import neural network layers and base classes
import torch.nn.functional as F  # Import functional API for activations and operations
from dataclasses import dataclass  # Import dataclass for potential structured configs
from einops import rearrange, repeat, einsum  # Import einops helpers for readable tensor reshaping
from .normalization import RMSNorm  # Import RMSNorm for normalization inside the block


class MambaBlock(nn.Module):
    """A single Mamba block, as described in Figure 3 in Section 3.4 in the Mamba paper."""
    
    def __init__(self, args):
        super().__init__()  # Initialize parent nn.Module
        self.args = args  # Store configuration for later use
        
        # Input projections
        self.in_proj = nn.Linear(args.d_model, args.d_inner * 2, bias=args.bias)  # Project input to doubled inner size for split
        self.in_proj_r = nn.Linear(args.d_model, args.d_inner, bias=args.bias)  # Extra projection for residual gating
        
        # 1D convolution
        self.conv1d = nn.Conv1d(
            in_channels=args.d_inner,  # Number of input channels equals inner dimension
            out_channels=args.d_inner,  # Output channels keep same size
            bias=args.conv_bias,  # Whether convolution uses bias
            kernel_size=args.d_conv,  # Size of convolution kernel over time
            groups=args.d_inner,  # Depthwise convolution (one kernel per channel)
            padding=args.d_conv - 1,  # Padding to maintain length after convolution
        )
        
        # State space parameters projection
        self.x_proj = nn.Linear(args.d_inner, args.dt_rank + args.d_state * 2, bias=False)  # Project to delta, B, and C parameters
        
        # Normalization and output projection
        self.norm_f = RMSNorm(args.d_model)  # RMS normalization layer
        self.lm_head = nn.Linear(args.d_model, args.vocab_size, bias=False)  # Output head (unused in forward here)
        
        # Delta projection
        self.dt_proj = nn.Linear(args.dt_rank, args.d_inner, bias=True)  # Map low-rank delta to inner dimension
        
        # State space parameters
        A = repeat(torch.arange(1, args.d_state + 1), 'n -> d n', d=args.d_inner)  # Create base A matrix shaped by state size
        self.A_log = nn.Parameter(torch.log(A))  # Learnable log of A to ensure positivity when exponentiated
        self.D = nn.Parameter(torch.ones(args.d_inner))  # Learnable skip coefficient D
        self.out_proj = nn.Linear(args.d_inner, args.d_model, bias=args.bias)  # Project back to model dimension
    
    def forward(self, x):
        """Mamba block forward pass."""
        (b, l, d) = x.shape  # Unpack batch size, sequence length, and dimension
        
        # Input projection
        x_and_res = self.in_proj(x)  # shape (b, l, 2 * d_in)
        (x, res) = x_and_res.split(split_size=[self.args.d_inner, self.args.d_inner], dim=-1)  # Split into main path and residual gate
        
        # 1D convolution
        x = rearrange(x, 'b l d_in -> b d_in l')  # Rearrange to channels-first for conv1d
        x = self.conv1d(x)[:, :, :l]  # Apply convolution and trim to original length
        x = rearrange(x, 'b d_in l -> b l d_in')  # Rearrange back to batch, length, channels
        
        # Activation
        x = F.silu(x)  # Apply SiLU activation to main path
        gate = x * (1 - F.sigmoid(res))  # Create gating signal using residual projection
        
        # State space modeling
        y = self.ssm(x)  # Run selective state-space model on activated input
        y = y * F.silu(res)  # Modulate state-space output with activated residual
        
        # Output projection
        output = self.out_proj(y)  # Project back to model dimension
        
        return output  # Return transformed sequence
    
    def ssm(self, x):
        """Runs the SSM (State Space Model)."""
        (d_in, n) = self.A_log.shape  # Get inner dimension and state size
        
        # Compute state space parameters
        A = -torch.exp(self.A_log.float())  # shape (d_in, n) negative exponent to ensure stability
        D = self.D.float()  # Skip coefficient
        
        x_dbl = self.x_proj(x)  # (b, l, dt_rank + 2*n)
        (delta, B, C) = x_dbl.split(split_size=[self.args.dt_rank, n, n], dim=-1)  # Split into delta, B, and C
        delta = F.softplus(self.dt_proj(delta))  # (b, l, d_in) make delta positive
        
        y = self.selective_scan(x, delta, A, B, C, D)  # Run selective scan
        
        return y  # Return state-space output
    
    def selective_scan(self, u, delta, A, B, C, D):
        """Does selective scan algorithm."""
        (b, l, d_in) = u.shape  # Unpack shapes
        n = A.shape[1]  # Number of states
        
        # Discretize continuous parameters (A, B)
        deltaA = torch.exp(einsum(delta, A, 'b l d_in, d_in n -> b l d_in n'))  # Compute discretized A per step
        deltaB_u = einsum(delta, B, u, 'b l d_in, b l n, b l d_in -> b l d_in n')  # Compute discretized B times input
        
        # Perform selective scan
        x = torch.zeros((b, d_in, n), device=deltaA.device)  # Initialize hidden state to zeros
        ys = []  # List to collect outputs over time
        for i in range(l):  # Iterate over each time step
            x = deltaA[:, i] * x + deltaB_u[:, i]  # Update hidden state with decay and input
            y = einsum(x, C[:, i, :], 'b d_in n, b n -> b d_in')  # Map hidden state to output using C
            ys.append(y)  # Append output for this step
        y = torch.stack(ys, dim=1)  # shape (b, l, d_in) stack outputs back into a sequence
        
        y = y + u * D  # Add skip connection scaled by D
        
        return y  # Return final output sequence
