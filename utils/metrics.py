# -*- coding: utf-8 -*-
"""
Evaluation metrics for traffic prediction
"""

import torch  # Import torch for tensor math
import numpy as np  # Import numpy for numerical operations (not heavily used)


def MAE_torch(pred, true, mask_value=None):
    """Mean Absolute Error"""
    if mask_value is not None:  # If masking is requested
        mask = torch.gt(true, mask_value)  # Build mask where true values exceed threshold
        pred = torch.masked_select(pred, mask)  # Apply mask to predictions
        true = torch.masked_select(true, mask)  # Apply mask to true values
    return torch.mean(torch.abs(true - pred))  # Compute mean absolute difference


def MSE_torch(pred, true, mask_value=None):
    """Mean Squared Error"""
    if mask_value is not None:  # Optional masking
        mask = torch.gt(true, mask_value)  # Build mask
        pred = torch.masked_select(pred, mask)  # Mask predictions
        true = torch.masked_select(true, mask)  # Mask true values
    return torch.mean((pred - true) ** 2)  # Compute mean squared difference


def RMSE_torch(pred, true, mask_value=None):
    """Root Mean Squared Error"""
    if mask_value is not None:  # Optional masking
        mask = torch.gt(true, mask_value)  # Build mask
        pred = torch.masked_select(pred, mask)  # Mask predictions
        true = torch.masked_select(true, mask)  # Mask true values
    return torch.sqrt(torch.mean((pred - true) ** 2))  # Take square root of MSE


def RRSE_torch(pred, true, mask_value=None):
    """Root Relative Squared Error"""
    if mask_value is not None:  # Optional masking
        mask = torch.gt(true, mask_value)  # Build mask
        pred = torch.masked_select(pred, mask)  # Mask predictions
        true = torch.masked_select(true, mask)  # Mask true values
    return torch.sqrt(torch.sum((pred - true) ** 2)) / torch.sqrt(torch.sum((pred - true.mean()) ** 2))  # Relative error


def MAPE_torch(pred, true, mask_value=None):
    """Mean Absolute Percentage Error"""
    if mask_value is not None:  # Optional masking
        mask = torch.gt(true, mask_value)  # Build mask
        pred = torch.masked_select(pred, mask)  # Mask predictions
        true = torch.masked_select(true, mask)  # Mask true values
    return torch.mean(torch.abs(torch.div((true - pred), true)))  # Compute percentage error


def PNBI_torch(pred, true, mask_value=None):
    """Percentage of Normalized Bias"""
    if mask_value is not None:  # Optional masking
        mask = torch.gt(true, mask_value)  # Build mask
        pred = torch.masked_select(pred, mask)  # Mask predictions
        true = torch.masked_select(true, mask)  # Mask true values
    indicator = torch.gt(pred - true, 0).float()  # Indicator where prediction exceeds truth
    return indicator.mean()  # Average indicator


def oPNBI_torch(pred, true, mask_value=None):
    """Overall Percentage of Normalized Bias"""
    if mask_value is not None:  # Optional masking
        mask = torch.gt(true, mask_value)  # Build mask
        pred = torch.masked_select(pred, mask)  # Mask predictions
        true = torch.masked_select(true, mask)  # Mask true values
    bias = (true + pred) / (2 * true)  # Compute bias measure
    return bias.mean()  # Return average bias


def MARE_torch(pred, true, mask_value=None):
    """Mean Absolute Relative Error"""
    if mask_value is not None:  # Optional masking
        mask = torch.gt(true, mask_value)  # Build mask
        pred = torch.masked_select(pred, mask)  # Mask predictions
        true = torch.masked_select(true, mask)  # Mask true values
    return torch.div(torch.sum(torch.abs((true - pred))), torch.sum(true))  # Relative absolute error


def SMAPE_torch(pred, true, mask_value=None):
    """Symmetric Mean Absolute Percentage Error"""
    if mask_value is not None:  # Optional masking
        mask = torch.gt(true, mask_value)  # Build mask
        pred = torch.masked_select(pred, mask)  # Mask predictions
        true = torch.masked_select(true, mask)  # Mask true values
    return torch.mean(torch.abs(true - pred) / (torch.abs(true) + torch.abs(pred)))  # Symmetric percentage error


def All_Metrics(pred, true, mask1, mask2):
    """Compute all metrics"""
    assert type(pred) == type(true)  # Ensure prediction and truth have same type
    
    if type(pred) == torch.Tensor:  # Only supports tensors
        mae = MAE_torch(pred, true, mask1)  # Compute MAE
        rmse = RMSE_torch(pred, true, mask1)  # Compute RMSE
        rrse = RRSE_torch(pred, true, mask1)  # Compute RRSE
    else:
        raise TypeError  # Throw error for unsupported types
    
    return mae, rmse, rrse  # Return computed metrics


def pearson_correlation(x, y):
    """
    Calculate the Pearson correlation coefficient between two PyTorch tensors.
    
    Args:
        x (torch.Tensor): First input tensor.
        y (torch.Tensor): Second input tensor.
    
    Returns:
        torch.Tensor: Pearson correlation coefficient.
    """
    # Ensure the tensors are of type float32
    x = x.float()  # Cast to float for stable math
    y = y.float()  # Cast to float for stable math
    
    # Compute the mean of each tensor
    mean_x = torch.mean(x)  # Mean of x
    mean_y = torch.mean(y)  # Mean of y
    
    # Compute the deviations from the mean
    dev_x = x - mean_x  # Deviation of x
    dev_y = y - mean_y  # Deviation of y
    
    # Compute the covariance between x and y
    covariance = torch.sum(dev_x * dev_y)  # Sum of element-wise products
    
    # Compute the standard deviations of x and y
    std_x = torch.sqrt(torch.sum(dev_x ** 2))  # Standard deviation of x
    std_y = torch.sqrt(torch.sum(dev_y ** 2))  # Standard deviation of y
    
    # Compute the Pearson correlation coefficient
    pearson_corr = covariance / (std_x * std_y)  # Covariance divided by product of stds
    
    return pearson_corr  # Return correlation


def rank_tensor(x):
    """
    Return the ranks of elements in a tensor.
    
    Args:
        x (torch.Tensor): Input tensor.
    
    Returns:
        torch.Tensor: Ranks of the input tensor elements.
    """
    # Get the sorted indices
    sorted_indices = torch.argsort(x)  # Indices that would sort the tensor
    
    # Create an empty tensor to hold the ranks
    ranks = torch.zeros_like(sorted_indices, dtype=torch.float)  # Initialize rank tensor
    
    # Assign ranks based on sorted indices
    ranks[sorted_indices] = torch.arange(1, len(x) + 1).float()  # Assign ranks starting at 1
    
    return ranks  # Return rank tensor


def rank_information_coefficient(x, y):
    """
    Calculate the Rank Information Coefficient (RIC) or Spearman's Rank Correlation Coefficient.
    
    Args:
        x (torch.Tensor): First input tensor.
        y (torch.Tensor): Second input tensor.
    
    Returns:
        torch.Tensor: Rank Information Coefficient (RIC).
    """
    # Get the ranks of the elements in x and y
    rank_x = rank_tensor(x)  # Rank tensor for x
    rank_y = rank_tensor(y)  # Rank tensor for y
    
    # Calculate the mean rank for both tensors
    mean_rank_x = torch.mean(rank_x)  # Mean rank of x
    mean_rank_y = torch.mean(rank_y)  # Mean rank of y
    
    # Calculate the covariance of the rank variables
    covariance = torch.sum((rank_x - mean_rank_x) * (rank_y - mean_rank_y))  # Covariance of ranks
    
    # Calculate the standard deviations of the ranks
    std_rank_x = torch.sqrt(torch.sum((rank_x - mean_rank_x) ** 2))  # Std of rank x
    std_rank_y = torch.sqrt(torch.sum((rank_y - mean_rank_y) ** 2))  # Std of rank y
    
    # Calculate the Spearman rank correlation (RIC)
    ric = covariance / (std_rank_x * std_rank_y)  # Divide covariance by product of stds
    
    return ric  # Return rank correlation
