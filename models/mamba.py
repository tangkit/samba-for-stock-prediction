# -*- coding: utf-8 -*-
"""
Mamba model implementation
"""

import json  # Import json for optional configuration loading
import math  # Import math for computations (not heavily used here)
import torch  # Import torch for tensor operations
import torch.nn as nn  # Import neural network layers
import torch.nn.functional as F  # Import functional API
from dataclasses import dataclass  # Import dataclass for structured configs
from einops import rearrange, repeat, einsum  # Import tensor manipulation helpers
from .normalization import RMSNorm  # Import RMSNorm for normalization
from .mamba_block import MambaBlock  # Import the core Mamba block


class Mamba(nn.Module):
    """Full Mamba model for sequence modeling"""
    
    def __init__(self, args, hid):
        super().__init__()  # Initialize parent nn.Module
        self.args = args  # Store model configuration
        self.nl = args.n_layer  # Cache number of layers for convenience
        
        # Embedding layer
        self.embedding = nn.Linear(args.vocab_size, args.d_model)  # Project input features to hidden size
        
        # Mamba layers
        self.layers = nn.ModuleList([ResidualBlock(args) for _ in range(args.n_layer)])  # Forward-direction Mamba blocks
        self.layers2 = nn.ModuleList([ResidualBlock(args) for _ in range(args.n_layer)])  # Reverse-direction Mamba blocks
        
        # Linear layers for residual connections
        self.lin = nn.ModuleList([
            nn.Sequential(
                nn.LayerNorm(args.seq_in),  # Normalize across sequence length dimension
                nn.Linear(args.seq_in, hid),  # Project sequence length to hidden
                nn.ReLU(),  # Activation
                nn.Linear(hid, args.seq_in)  # Project back to sequence length
            )
        ] + [
            nn.Sequential(
                RMSNorm(args.seq_in),  # RMS normalization variant
                nn.Linear(args.seq_in, hid),  # Project to hidden
                nn.ReLU(),  # Activation
                nn.Linear(hid, args.seq_in)  # Project back
            ) for _ in range(args.n_layer - 2)
        ] + [
            nn.Sequential(
                RMSNorm(args.seq_in),  # Final RMS normalization variant
                nn.Linear(args.seq_in, hid),  # Project to hidden
                nn.ReLU(),  # Activation
                nn.Linear(hid, args.seq_in)  # Project back
            )
        ])
        
        # Final normalization and output projection
        self.norm_f = nn.LayerNorm(args.d_model)  # LayerNorm before output
        self.lm_head = nn.Linear(args.d_model, args.vocab_size)  # Map hidden back to feature dimension
        
        # Additional projection
        self.proj = nn.Sequential(
            nn.Linear(args.seq_in, hid),  # Project sequence length to hidden
            nn.ReLU(),  # Activation
            nn.Linear(hid, args.seq_in)  # Project back to sequence length
        )
        self.nnl = nn.LayerNorm(args.vocab_size)  # LayerNorm over feature dimension
    
    def forward(self, input_ids):
        """
        Args:
            input_ids (long tensor): shape (b, l)    (See Glossary at top for definitions of b, l, d_in, n...)
        Returns:
            logits: shape (b, l, vocab_size)
        """
        x = self.embedding(input_ids)  # Embed input features into hidden space
        
        x1 = x  # Initialize forward stream
        x2 = x  # Initialize backward stream
        
        for i in range(self.nl):  # Loop through each layer
            x1 = self.layers[i](x1)  # Apply forward-direction block
            x2 = self.layers2[i](x2.flip([1]))  # Apply backward-direction block on reversed sequence
            
            x = x1 + x2.flip([1]) + x  # Fuse forward, reversed-back, and residual
            
            x = self.lin[i](x.permute(0, 2, 1)).permute(0, 2, 1) + x  # Apply small residual MLP over sequence length
            
            x1 = x  # Update forward stream with fused result
            x2 = x  # Update backward stream with fused result
        
        x = self.norm_f(x)  # Apply final normalization
        logits = self.lm_head(x)  # Project to output feature dimension
        
        return logits  # Return logits
    
    @staticmethod
    def from_pretrained(pretrained_model_name: str):
        """Load pretrained weights from HuggingFace into model."""
        from transformers.utils import WEIGHTS_NAME, CONFIG_NAME  # Import constants for file names
        from transformers.utils.hub import cached_file  # Import helper to fetch files
        
        def load_config_hf(model_name):
            resolved_archive_file = cached_file(model_name, CONFIG_NAME,
                                                _raise_exceptions_for_missing_entries=False)  # Locate config file
            return json.load(open(resolved_archive_file))  # Load JSON config
        
        def load_state_dict_hf(model_name, device=None, dtype=None):
            resolved_archive_file = cached_file(model_name, WEIGHTS_NAME,
                                                _raise_exceptions_for_missing_entries=False)  # Locate weights file
            return torch.load(resolved_archive_file, weights_only=True, map_location='cpu', mmap=True)  # Load weights
        
        config_data = load_config_hf(pretrained_model_name)  # Load configuration data
        from config import ModelArgs  # Import ModelArgs to rebuild configuration
        args = ModelArgs(
            d_model=config_data['d_model'],  # Extract hidden size
            n_layer=config_data['n_layer'],  # Extract layer count
            vocab_size=config_data['vocab_size']  # Extract vocab size
        )
        model = Mamba(args)  # Create model with loaded config
        
        state_dict = load_state_dict_hf(pretrained_model_name)  # Load pretrained weights
        new_state_dict = {}  # Prepare cleaned state dict
        for key in state_dict:  # Iterate over keys
            new_key = key.replace('backbone.', '')  # Remove backbone prefix
            new_state_dict[new_key] = state_dict[key]  # Store cleaned key with value
        model.load_state_dict(new_state_dict)  # Load weights into model
        
        return model  # Return initialized model


class ResidualBlock(nn.Module):
    """Simple block wrapping Mamba block with normalization and residual connection."""
    
    def __init__(self, args):
        super().__init__()  # Initialize parent nn.Module
        self.args = args  # Store configuration
        self.mixer = MambaBlock(args)  # Core Mamba block
        self.norm = nn.LayerNorm(args.d_model)  # LayerNorm for stability
    
    def forward(self, x):
        """
        Args:
            x: shape (b, l, d)    (See Glossary at top for definitions of b, l, d_in, n...)
        Returns:
            output: shape (b, l, d)
        """
        output = self.mixer(self.norm(x))  # Normalize input then pass through Mamba block
        return output  # Return block output
