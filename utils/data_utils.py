# -*- coding: utf-8 -*-
"""
Data loading and preprocessing utilities
"""

import torch  # Import torch for tensor operations
import torch.utils.data  # Import data utilities for DataLoader
import pandas as pd  # Import pandas for CSV handling
import numpy as np  # Import numpy for numerical operations


class MinMaxNorm01:
    """Scale data to range [0, 1]"""
    
    def __init__(self):
        pass  # No setup needed; placeholders keep structure simple
    
    def fit(self, x):
        # Work column-wise if 2D, else scalar
        self.min = x.min(axis=0)
        self.max = x.max(axis=0)
    
    def transform(self, x):
        den = (self.max - self.min)
        den[den == 0] = 1.0  # avoid division by zero for constant columns
        x = 1.0 * (x - self.min) / den  # Scale values to [0, 1] per column
        return x  # Return scaled data
    
    def fit_transform(self, x):
        self.fit(x)  # Fit scaler on data
        return self.transform(x)  # Transform data using fitted min and max
    
    def inverse_transform(self, x):
        den = (self.max - self.min)
        den[den == 0] = 1.0  # match transform safeguard
        x = x * den + self.min  # Restore original scale per column
        return x  # Return rescaled data


def data_loader(X, Y, batch_size, shuffle=True, drop_last=True, device=None):
    """Create PyTorch DataLoader from tensors"""
    if device is None:
        device = torch.device(
            "mps" if torch.backends.mps.is_available()
            else "cuda" if torch.cuda.is_available()
            else "cpu"
        )
    X, Y = X.to(device), Y.to(device)  # Move to device
    data = torch.utils.data.TensorDataset(X, Y)  # Wrap tensors into a dataset
    dataloader = torch.utils.data.DataLoader(
        data, 
        batch_size=batch_size,
        shuffle=shuffle, 
        drop_last=drop_last
    )  # Build DataLoader with batching and shuffling options
    return dataloader  # Return the DataLoader


def prepare_data(csv_file, window=5, predict=1, test_ratio=0.15, val_ratio=0.05, device=None):
    """
    Prepare data for training from CSV file
    
    Args:
        csv_file: Path to CSV file
        window: Input sequence length
        predict: Output sequence length
        test_ratio: Ratio of data for testing
        val_ratio: Ratio of data for validation
    
    Returns:
        train_loader, val_loader, test_loader, mmn (normalizer)
    """
    # Load data
    X = pd.read_csv(csv_file, index_col="Date", parse_dates=True)  # Read CSV with Date as index
    
    # Basic preprocessing
    name = X["Name"].iloc[0]  # Grab the first market name (not used later)
    del X["Name"]  # Remove Name column from features
    cols = X.columns  # Store column names for reference
    # We model returns directly; keep price for reconstruction only
    price_arr = X["Price"].to_numpy()
    X["Target"] = (X["Price"].pct_change().shift(-1) > 0).astype(int)  # Not used for training, but keeps shape compatibility
    X.dropna(inplace=True)  # Drop rows with missing values created by shift
    
    # Convert to numpy
    a = X.to_numpy()  # Convert DataFrame to numpy array
    
    # Normalize features (including price) for inputs; targets use raw returns
    mmn = MinMaxNorm01()  # Create min-max scaler
    data = a  # Alias for clarity
    dataset = mmn.fit_transform(data)  # Scale entire dataset to [0, 1] per column
    price_min, price_max = mmn.min[0], mmn.max[0]  # Track price scaling for reference (not used to reconstruct predicted prices)
    
    # Create sequences
    ran = data.shape[0]  # Total number of rows
    i = 0  # Starting index
    X_seq = []  # List to hold input sequences
    Y_seq = []  # List to hold target return sequences
    base_prices = []  # Price at the end of the input window (for reconstruction)
    
    # Ensure we have enough steps for both input window and predict horizon
    while i + window + predict <= ran:  # Slide window through data
        # Inputs: normalized features excluding Price (first column)
        X_seq.append(torch.Tensor(dataset[i:i+window, 1:]))  # Collect window of feature columns (skip first column)
        
        # Target returns: (Price_{t+k} - Price_t) / Price_t for k=1..predict
        base_price = price_arr[i + window - 1]
        future_prices = price_arr[i+window:i+window+predict]
        returns = (future_prices - base_price) / base_price
        Y_seq.append(torch.Tensor(returns))
        base_prices.append(base_price)
        i += 1  # Move window forward by one
    
    XX = torch.stack(X_seq, dim=0)  # Stack all input sequences
    YY = torch.stack(Y_seq, dim=0)  # Stack all target sequences
    YY = YY[:, :, None]  # Add trailing dimension for consistency (returns per horizon)
    base_prices = torch.tensor(base_prices)  # (total_seq,)
    
    # Split data
    test_len = int(test_ratio * XX.shape[0])  # Compute test set length (most recent slice)
    val_len = int(val_ratio * XX.shape[0])  # Compute validation set length (recent slice before test)
    train_len = XX.shape[0] - test_len - val_len  # Remaining data for training (oldest slice)
    
    # Create tensors
    device = device or torch.device(
        "mps" if torch.backends.mps.is_available()
        else "cuda" if torch.cuda.is_available()
        else "cpu"
    )
    # Oldest -> newest ordering: train (oldest), val (middle), test (most recent)
    X_train = torch.Tensor.float(XX[:train_len, :, :]).to(device)
    Y_train = torch.Tensor.float(YY[:train_len, :, :]).to(device)
    base_train = base_prices[:train_len]
    
    X_val = torch.Tensor.float(XX[train_len:train_len+val_len, :, :]).to(device)
    Y_val = torch.Tensor.float(YY[train_len:train_len+val_len, :, :]).to(device)
    base_val = base_prices[train_len:train_len+val_len]
    
    X_test = torch.Tensor.float(XX[-test_len:, :, :]).to(device)
    Y_test = torch.Tensor.float(YY[-test_len:, :, :]).to(device)
    base_test = base_prices[-test_len:]
    
    # Create data loaders
    train_loader = data_loader(X_train, Y_train, 64, shuffle=False, drop_last=False, device=device)  # Training DataLoader
    val_loader = data_loader(X_val, Y_val, 64, shuffle=False, drop_last=False, device=device)  # Validation DataLoader
    test_loader = data_loader(X_test, Y_test, 64, shuffle=False, drop_last=False, device=device)  # Test DataLoader
    
    base_split = {"train": base_train, "val": base_val, "test": base_test}
    
    return train_loader, val_loader, test_loader, mmn, XX.shape[2], price_min, price_max, base_split  # Return loaders, scaler, and base prices
