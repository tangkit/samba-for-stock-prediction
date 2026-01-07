# -*- coding: utf-8 -*-
"""
Test script to verify the modular SAMBA system works correctly
"""

import torch  # Import torch to create tensors
import numpy as np  # Import numpy for numerical operations
from config import ModelArgs, TrainingConfig  # Import configuration data classes
from models import SAMBA  # Import SAMBA model
from utils import init_seed, print_model_parameters  # Import utilities for seeding and parameter printing


def test_model_creation():
    """Test that the model can be created and initialized"""
    print("Testing model creation...")  # Status message
    
    # Create model arguments
    model_args = ModelArgs(
        d_model=32,
        n_layer=2,
        vocab_size=10,
        seq_in=5,
        seq_out=1
    )  # Build a simple configuration
    
    # Create SAMBA model
    model = SAMBA(
        model_args,
        hidden=32,
        inp=5,
        out=1,
        embed=10,
        cheb_k=3
    )  # Instantiate model with chosen settings
    
    print("✓ Model created successfully")  # Confirm creation
    return model  # Return the model for further tests


def test_forward_pass():
    """Test that the model can perform forward pass"""
    print("Testing forward pass...")  # Status message
    
    # Create model
    model = test_model_creation()  # Use model from creation test
    
    # Create dummy input
    batch_size = 2  # Number of samples
    seq_len = 5  # Sequence length
    num_nodes = 10  # Number of features
    
    input_tensor = torch.randn(batch_size, seq_len, num_nodes)  # Random input tensor
    
    # Forward pass
    with torch.no_grad():  # No gradients needed for test
        output = model(input_tensor)  # Run model
    
    print(f"✓ Forward pass successful. Input shape: {input_tensor.shape}, Output shape: {output.shape}")  # Report shapes
    return output  # Return output for optional inspection


def test_config():
    """Test configuration classes"""
    print("Testing configuration...")  # Status message
    
    # Test ModelArgs
    model_args = ModelArgs(
        d_model=64,
        n_layer=3,
        vocab_size=20,
        seq_in=10,
        seq_out=2
    )  # Create ModelArgs instance
    
    print(f"✓ ModelArgs created: d_inner={model_args.d_inner}, dt_rank={model_args.dt_rank}")  # Report derived fields
    
    # Test TrainingConfig
    config = TrainingConfig(
        lag=5,
        horizon=1,
        num_nodes=20,
        epochs=100
    )  # Create TrainingConfig instance
    
    config_dict = config.to_dict()  # Convert to dictionary
    print(f"✓ TrainingConfig created with {len(config_dict)} parameters")  # Report size
    
    return model_args, config  # Return configs


def test_utilities():
    """Test utility functions"""
    print("Testing utilities...")  # Status message
    
    # Test seed initialization
    init_seed(42)  # Initialize seeds
    print("✓ Seed initialization successful")  # Confirm
    
    # Test model parameter printing
    model = test_model_creation()  # Create model
    print_model_parameters(model, only_num=True)  # Print parameter count
    print("✓ Model parameter printing successful")  # Confirm


def main():
    """Run all tests"""
    print("=" * 50)  # Separator line
    print("SAMBA Stock Price Forecasting System Test")  # Title
    print("=" * 50)  # Separator line
    
    try:
        # Test configuration
        test_config()  # Run config test
        print()  # Blank line
        
        # Test utilities
        test_utilities()  # Run utilities test
        print()  # Blank line
        
        # Test forward pass
        test_forward_pass()  # Run forward pass test
        print()  # Blank line
        
        print("=" * 50)  # Separator
        print("✓ All tests passed! SAMBA stock forecasting system is working correctly.")  # Success message
        print("=" * 50)  # Separator
        
    except Exception as e:  # Catch any exceptions
        print(f"✗ Test failed with error: {e}")  # Print error message
        import traceback  # Import traceback for stack trace
        traceback.print_exc()  # Print stack trace


if __name__ == "__main__":
    main()  # Run tests if script executed directly
