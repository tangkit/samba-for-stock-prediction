# -*- coding: utf-8 -*-
"""
Model configuration classes
"""

import math  # Import math for rounding operations used when computing ranks
from dataclasses import dataclass  # Import dataclass to define simple classes without boilerplate
from typing import Union, List, Dict, Any  # Import type hints for clearer code contracts


@dataclass
class ModelArgs:
    """Configuration for SAMBA model architecture"""
    d_model: int  # Hidden dimension size for the model backbone
    n_layer: int  # Number of stacked Mamba layers
    vocab_size: int  # Number of input features (also used as graph node count)
    seq_in: int  # Length of the input sequence window
    seq_out: int  # Length of the output prediction window
    d_state: int = 128  # State-space size inside each Mamba block
    expand: int = 2  # Expansion factor used to compute inner width
    dt_rank: Union[int, str] = 'auto'  # Rank for the delta projection matrix; 'auto' lets code decide
    d_conv: int = 3  # Convolution kernel size used in Mamba
    pad_vocab_size_multiple: int = 8  # Padding hint to align vocab sizes (kept for completeness)
    conv_bias: bool = True  # Whether the convolution has a bias term
    bias: bool = False  # Whether linear projections include bias

    def __post_init__(self):
        self.d_inner = int(self.expand * self.d_model)  # Compute expanded inner dimension after init

        if self.dt_rank == 'auto':  # If user chose automatic delta rank
            self.dt_rank = math.ceil(self.d_model / 16)  # Choose rank as ceiling of hidden size divided by 16


@dataclass
class TrainingConfig:
    """Configuration for training parameters"""
    dataset: str = 'STOCK_DATA'  # Name tag for the dataset being used
    lag: int = 5  # How many past time steps go into the model
    horizon: int = 1  # How many future steps the model predicts
    num_nodes: int = 82  # Number of features (graph nodes)
    val_ratio: float = 0.15  # Portion of data used for validation
    test_ratio: float = 0.15  # Portion of data used for testing
    
    input_dim: int = 1  # Number of input channels per feature
    output_dim: int = 1  # Number of outputs per feature
    embed_dim: int = 10  # Embedding size for graph components
    rnn_units: int = 128  # Legacy RNN units placeholder
    num_layers: int = 3  # Number of layers in certain modules
    cheb_k: int = 3  # Chebyshev polynomial order for graph convolution
    d_in: int = 32  # Input dimension used in projections
    hid: int = 32  # Hidden dimension used in projections
    
    batch_size: int = 32  # Number of samples per training batch
    epochs: int = 1100  # Total number of training epochs
    lr_init: float = 0.001  # Initial learning rate for optimizer
    lr_decay: bool = True  # Whether to apply learning-rate decay
    lr_decay_rate: float = 0.5  # Factor by which the learning rate is multiplied
    lr_decay_step: List[int] = None  # Epoch milestones for decay (filled later if None)
    early_stop: bool = True  # Whether to stop training early when validation stalls
    early_stop_patience: int = 200  # How many epochs to wait before stopping
    grad_norm: bool = False  # Whether to clip gradients
    max_grad_norm: float = 5  # Maximum allowed gradient norm
    
    loss_func: str = 'mae'  # Which loss function to use (MAE by default)
    mae_thresh: float = None  # Optional threshold for MAE masking
    mape_thresh: float = 0  # Optional threshold for MAPE masking
    
    device: str = 'cuda:0'  # Device identifier (defaults to GPU 0)
    seed: int = 1  # Random seed for reproducibility
    debug: bool = True  # Debug flag controlling logging and saving
    log_step: int = 20  # How often to log training info (in batches)
    log_dir: str = './'  # Directory to store logs and checkpoints
    
    def __post_init__(self):
        if self.lr_decay_step is None:  # If no decay steps were provided
            self.lr_decay_step = [40, 70, 100]  # Use default milestones
    
    def to_dict(self) -> Dict[str, Any]:
        """Convert config to dictionary"""
        return {
            'dataset': self.dataset,  # Dataset name
            'mode': 'train',  # Running mode
            'device': self.device,  # Target device
            'debug': self.debug,  # Debug flag
            'model': 'SAMBA',  # Model tag
            'cuda': True,  # Assume CUDA by default
            'val_ratio': self.val_ratio,  # Validation split
            'test_ratio': self.test_ratio,  # Test split
            'lag': self.lag,  # Input window length
            'horizon': self.horizon,  # Prediction length
            'num_nodes': self.num_nodes,  # Number of nodes/features
            'tod': False,  # Time-of-day placeholder
            'normalizer': 'std',  # Normalizer placeholder
            'column_wise': False,  # Column-wise normalization flag
            'default_graph': True,  # Use default graph flag
            'input_dim': self.input_dim,  # Input channels
            'output_dim': self.output_dim,  # Output channels
            'embed_dim': self.embed_dim,  # Embedding dimension
            'rnn_units': self.rnn_units,  # Legacy RNN units
            'num_layers': self.num_layers,  # Layer count
            'cheb_k': self.cheb_k,  # Chebyshev order
            'loss_func': self.loss_func,  # Loss name
            'seed': self.seed,  # Random seed
            'batch_size': self.batch_size,  # Batch size
            'epochs': self.epochs,  # Epoch count
            'lr_init': self.lr_init,  # Initial learning rate
            'lr_decay': self.lr_decay,  # Learning-rate decay flag
            'lr_decay_rate': self.lr_decay_rate,  # Decay factor
            'lr_decay_step': self.lr_decay_step,  # Decay milestones
            'early_stop': self.early_stop,  # Early stopping flag
            'early_stop_patience': self.early_stop_patience,  # Early stopping patience
            'grad_norm': self.grad_norm,  # Gradient clipping flag
            'max_grad_norm': self.max_grad_norm,  # Max gradient norm
            'real_value': False,  # Real value flag placeholder
            'mae_thresh': self.mae_thresh,  # MAE mask threshold
            'mape_thresh': self.mape_thresh,  # MAPE mask threshold
            'log_dir': self.log_dir,  # Log directory
            'log_step': self.log_step,  # Logging frequency
            'plot': False,  # Plot flag placeholder
            'teacher_forcing': False,  # Teacher forcing flag placeholder
            'd_in': self.d_in,  # Input dimension for projections
            'hid': self.hid  # Hidden dimension for projections
        }
