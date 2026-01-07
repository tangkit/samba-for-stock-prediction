# -*- coding: utf-8 -*-
"""
Configuration matching the original SAMBA paper implementation
Based on: "Mamba Meets Financial Markets: A Graph-Mamba Approach for Stock Price Prediction"
IEEE ICASSP 2025
"""

from config import ModelArgs, TrainingConfig  # Import configuration classes to build default settings


def get_paper_config():
    """Get configuration matching the original SAMBA paper"""
    
    # Model configuration as per the paper
    model_args = ModelArgs(
        d_model=32,           # Hidden dimension size used in the paper
        n_layer=3,            # Number of stacked Mamba layers in the backbone
        vocab_size=82,        # 82 daily stock features
        seq_in=20,             # Input sequence length
        seq_out=5,            # Prediction horizon
        # seq_in=5,             # Input sequence length
        # seq_out=1,            # Prediction horizon
        d_state=128,          # State dimension for selective scan
        expand=2,             # Expansion factor for inner width
        dt_rank='auto',       # Rank will be auto-computed
        d_conv=3,             # Convolution kernel size
        pad_vocab_size_multiple=8,  # Padding hint (kept for completeness)
        conv_bias=True,       # Use bias in convolution
        bias=False            # Do not use bias in linear projections
    )
    
    # Training configuration as per the paper
    training_config = TrainingConfig(
        dataset='STOCK_DATA',   # Dataset label
        # lag=5,                  # Input sequence length
        lag=60,                  # Input sequence length
        horizon=5,              # Prediction horizon
        num_nodes=82,           # 82 daily stock features
        val_ratio=0.05,         # 5% validation (latest mid slice)
        test_ratio=0.05,        # 5% test (most recent)
        input_dim=1,            # One input channel
        output_dim=1,           # One output channel
        embed_dim=10,           # Embedding dimension for graph
        rnn_units=128,          # Legacy RNN size placeholder
        num_layers=3,           # Number of layers in components
        cheb_k=3,               # Chebyshev polynomial order
        d_in=32,                # Input dimension for projections
        hid=32,                 # Hidden dimension for projections
        batch_size=128,         # Batch size
        epochs=1100,            # Training epochs
        # epochs=100,            # Training epochs
        lr_init=0.001,          # Initial learning rate
        lr_decay=True,          # Apply learning rate decay
        lr_decay_rate=0.5,      # Decay factor
        lr_decay_step=[40, 70, 100],  # Decay milestones
        early_stop=True,        # Enable early stopping
        early_stop_patience=200,  # Patience for early stopping
        grad_norm=False,        # Gradient clipping flag
        max_grad_norm=5,        # Max gradient norm
        loss_func='mae',        # Loss on returns (L1)
        mae_thresh=None,        # MAE threshold
        mape_thresh=0,          # MAPE threshold
        device='cuda:0',        # Device string
        seed=1,                 # Random seed
        debug=False,            # Debug mode controls saving/logging (False to enable saves)
        log_step=20,            # Log frequency
        log_dir='./SAMBA_Model/results'  # Log/checkpoint directory
    )
    
    return model_args, training_config  # Return both configuration objects


def get_dataset_info():
    """Get information about the three datasets used in the paper"""
    return {
        'datasets': [
            {
                'name': 'NASDAQ',  # Human-readable dataset name
                'file': 'combined_dataframe_IXIC.csv',  # Expected CSV filename
                'description': 'NASDAQ Composite Index',  # Short description
                'period': 'January 2010 to November 2023',  # Time coverage
                'features': 82  # Number of features in this dataset
            },
            {
                'name': 'NYSE',
                'file': 'combined_dataframe_NYSE.csv',
                'description': 'New York Stock Exchange',
                'period': 'January 2010 to November 2023',
                'features': 82
            },
            {
                'name': 'DJIA',
                'file': 'combined_dataframe_DJI.csv',
                'description': 'Dow Jones Industrial Average',
                'period': 'January 2010 to November 2023',
                'features': 82
            }
        ],
        'total_features': 82,  # All datasets share the same feature count
        'time_period': 'January 2010 to November 2023',  # Shared date range
        'paper_title': 'Mamba Meets Financial Markets: A Graph-Mamba Approach for Stock Price Prediction',  # Paper title
        'conference': 'IEEE ICASSP 2025',  # Conference name
        'authors': ['Ali Mehrabian', 'Ehsan Hoseinzade', 'Mahdi Mazloum', 'Xiaohong Chen']  # Author list
    }


def print_paper_info():
    """Print information about the paper and datasets"""
    info = get_dataset_info()  # Fetch dataset metadata
    
    print("=" * 70)  # Visual separator line
    print("SAMBA: A Graph-Mamba Approach for Stock Price Prediction")  # Title line
    print("=" * 70)  # Visual separator line
    print(f"Paper: {info['paper_title']}")  # Print paper title
    print(f"Conference: {info['conference']}")  # Print conference name
    print(f"Authors: {', '.join(info['authors'])}")  # Print joined author names
    print(f"Time Period: {info['time_period']}")  # Print date range
    print(f"Total Features: {info['total_features']}")  # Print feature count
    print()  # Blank line for readability
    
    print("Datasets:")  # Header for dataset list
    for dataset in info['datasets']:  # Iterate over each dataset entry
        print(f"  • {dataset['name']} ({dataset['file']})")  # Print dataset name and file
        print(f"    - {dataset['description']}")  # Print dataset description
        print(f"    - {dataset['features']} features")  # Print feature count
        print(f"    - Period: {dataset['period']}")  # Print period
        print()  # Blank line after each dataset
    
    print("=" * 70)  # Closing separator line


if __name__ == "__main__":
    print_paper_info()  # Run info printout when executing this file directly
