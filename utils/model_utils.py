# -*- coding: utf-8 -*-
"""
Model utility functions
"""

import torch  # Import torch for tensor operations
import torch.nn as nn  # Import neural network utilities
import random  # Import random for reproducibility
import numpy as np  # Import numpy for numerical operations
import os  # Import os for file handling
import copy  # Import copy for deep copying models


def init_seed(seed):
    """Disable cudnn to maximize reproducibility"""
    torch.cuda.cudnn_enabled = False  # Disable cuDNN autotuner for deterministic behavior
    torch.backends.cudnn.deterministic = True  # Force deterministic cuDNN operations
    random.seed(seed)  # Seed Python's random module
    np.random.seed(seed)  # Seed numpy random
    torch.manual_seed(seed)  # Seed CPU torch RNG
    torch.cuda.manual_seed(seed)  # Seed GPU torch RNG


def init_device(opt):
    """Initialize device (CPU or GPU)"""
    if torch.cuda.is_available():  # Check if CUDA GPU is available
        opt.cuda = True  # Mark that CUDA will be used
        torch.cuda.set_device(int(opt.device[5]))  # Set the active CUDA device based on string like 'cuda:0'
    else:
        opt.cuda = False  # Mark that CUDA is not available
        opt.device = 'cpu'  # Fall back to CPU string
    return opt  # Return updated options


def init_optim(model, opt):
    """Initialize optimizer"""
    return torch.optim.Adam(params=model.parameters(), lr=opt.lr_init)  # Create Adam optimizer with initial LR


def init_lr_scheduler(optim, opt):
    """Initialize the learning rate scheduler"""
    return torch.optim.lr_scheduler.MultiStepLR(
        optimizer=optim, 
        milestones=opt.lr_decay_steps,
        gamma=opt.lr_scheduler_rate
    )  # Multi-step scheduler based on milestones and decay rate


def print_model_parameters(model, only_num=True):
    """Print model parameters"""
    print('*****************Model Parameter*****************')  # Header line
    if not only_num:  # If detailed printing is requested
        for name, param in model.named_parameters():  # Iterate over parameters
            print(name, param.shape, param.requires_grad)  # Print name, shape, and trainable flag
    total_num = sum([param.nelement() for param in model.parameters()])  # Count total parameters
    print('Total params num: {}'.format(total_num))  # Print total count
    print('*****************Finish Parameter****************')  # Footer line


def get_memory_usage(device):
    """Get GPU memory usage"""
    allocated_memory = torch.cuda.memory_allocated(device) / (1024*1024.)  # Memory allocated in MB
    cached_memory = torch.cuda.memory_cached(device) / (1024*1024.)  # Memory cached in MB
    return allocated_memory, cached_memory  # Return usage stats


def save_model(model, model_dir, epoch=None):
    """Save model to file"""
    if model_dir is None:  # If no directory specified, do nothing
        return
    if not os.path.exists(model_dir):  # If directory does not exist
        os.makedirs(model_dir)  # Create directory
    epoch = str(epoch) if epoch else ""  # Convert epoch number to string if provided
    file_name = os.path.join(model_dir, epoch + "_samba.pt")  # Build filename
    with open(file_name, "wb") as f:  # Open file in binary write mode
        torch.save(model, f)  # Save entire model object
