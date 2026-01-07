# -*- coding: utf-8 -*-
"""
Main training script for SAMBA stock price forecasting model
"""

import os  # Import os for filesystem checks and path handling
import torch  # Import torch for tensor and GPU operations
import torch.nn as nn  # Import neural network layers
import numpy as np  # Import numpy for numerical processing
from paper_config import get_paper_config, get_dataset_info  # Import default paper configuration and dataset metadata
from models import SAMBA  # Import the SAMBA model
from utils import (
    prepare_data, init_seed, print_model_parameters, 
    pearson_correlation, rank_information_coefficient, All_Metrics
)  # Import utility functions
from trainer import Trainer  # Import training loop manager


def masked_mae_loss(scaler, mask_value):
    """Masked MAE loss function"""
    def loss(preds, labels):
        if scaler:
            preds = scaler.inverse_transform(preds)  # Undo scaling on predictions if scaler exists
            labels = scaler.inverse_transform(labels)  # Undo scaling on labels if scaler exists
        from utils.metrics import MAE_torch  # Import MAE function
        mae = MAE_torch(pred=preds, true=labels, mask_value=mask_value)  # Compute masked MAE
        return mae  # Return MAE
    return loss  # Return inner loss function


def price_mae_loss(price_min, price_max):
    """MAE on price scale using stored min/max"""
    def loss(preds, labels):
        scale = price_max - price_min
        preds_price = preds * scale + price_min
        labels_price = labels * scale + price_min
        return torch.nn.functional.l1_loss(preds_price, labels_price)
    return loss


def horizon_weighted_mae(weights):
    """Weighted MAE across horizons"""
    w = torch.tensor(weights, dtype=torch.float32)
    def loss(preds, labels):
        # preds/labels: B, H, 1
        device = preds.device
        if w.device != device:
            ww = w.to(device)
        else:
            ww = w
        abs_err = torch.abs(preds - labels)  # B, H, 1
        weighted = abs_err * ww[None, :, None]
        return weighted.mean()
    return loss


def main():
    """Main training function using paper configuration"""
    device = torch.device(
        "mps" if torch.backends.mps.is_available()
        else "cuda" if torch.cuda.is_available()
        else "cpu"
    )  # Select best available device (MPS on Apple, else CUDA, else CPU)
    print(f"Using device: {device}")

    # Get paper configuration
    model_args, config = get_paper_config()  # Load default model and training configs
    dataset_info = get_dataset_info()  # Load dataset metadata
    
    print("🚀 SAMBA: A Graph-Mamba Approach for Stock Price Prediction")  # Friendly heading
    print(f"📚 Paper: {dataset_info['paper_title']}")  # Print paper title
    print(f"🏛️  Conference: {dataset_info['conference']}")  # Print conference name
    print(f"👥 Authors: {', '.join(dataset_info['authors'])}")  # Print authors
    print(f"📊 Expected Features: {dataset_info['total_features']}")  # Print feature count
    print("=" * 70)  # Separator line
    
    # Initialize seed for reproducibility
    init_seed(config.seed)  # Set random seeds for deterministic results
    
    # Prepare data
    print("Loading and preparing data...")  # Status message
    
    # Available datasets from the paper
    available_datasets = [ds['file'] for ds in dataset_info['datasets']]  # Extract expected dataset filenames
    
    # Use IXIC (NASDAQ) as default, but you can change this
    # dataset_file = 'Dataset/combined_dataframe_IXIC.csv'  # Default dataset path
    dataset_file = 'Dataset/combined_dataframe_AV_rebuilt.csv'  # Default dataset path
    
    # Check if Dataset folder exists
    if not os.path.exists('Dataset'):  # If dataset directory is missing
        print("❌ Dataset folder not found!")  # Warn user
        print("Please create a 'Dataset' folder and put your CSV files in it.")  # Instruction
        print("Expected files:")  # Header
        for ds in available_datasets:  # List each expected file
            print(f"  - Dataset/{ds}")
        return  # Exit early
    
    # Check if dataset exists
    if not os.path.exists(dataset_file):  # If default dataset file missing
        print(f"❌ Dataset {dataset_file} not found!")  # Warn user
        print("Available datasets in Dataset folder:")  # Header
        for ds in available_datasets:  # For each expected dataset
            full_path = f"Dataset/{ds}"  # Build path
            if os.path.exists(full_path):  # If file exists
                print(f"  ✅ {full_path}")  # Confirm present
            else:
                print(f"  ❌ {full_path}")  # Mark missing
        return  # Exit early
    
    train_loader, val_loader, test_loader, mmn, num_features, price_min, price_max, base_split = prepare_data(
        csv_file=dataset_file,
        window=config.lag,
        predict=config.horizon,
        test_ratio=config.test_ratio,
        val_ratio=config.val_ratio,
        device=device
    )  # Prepare data loaders and scaler
    
    # Update config with actual number of features (nodes in the graph)
    config.num_nodes = num_features  # Store detected feature count
    print(f"Number of features (graph nodes): {num_features}")  # Inform user
    
    # Convert config to dict for compatibility
    args = config.to_dict()  # Convert TrainingConfig to dictionary
    
    # Initialize model with paper configuration
    print("Initializing SAMBA model...")  # Status message
    model_args.vocab_size = num_features  # Update model args with actual feature count
    model_args.seq_in = args.get('lag')  # Align Mamba sequence length with data window
    model_args.seq_out = args.get('horizon')  # Align output horizon

    model = SAMBA(
        model_args,
        args.get('hid'),
        args.get('lag'),
        args.get('horizon'),
        args.get('embed_dim'),
        args.get("cheb_k")
    )  # Create SAMBA model instance
    
    model = model.to(device)  # Move model to selected device
    
    # Initialize model parameters
    for p in model.parameters():  # Iterate over all parameters
        if p.dim() > 1:  # If parameter is a matrix or higher
            nn.init.xavier_uniform_(p)  # Use Xavier uniform initialization
        else:
            nn.init.uniform_(p)  # Use simple uniform initialization for biases
    
    print_model_parameters(model, only_num=False)  # Print parameter details
    
    # Setup loss function
    # Horizon-weighted loss on returns; later steps get slightly higher weight
    horizon = args.get('horizon')
    base_weights = [1.0, 1.0, 1.2, 1.2, 1.5]
    weights = base_weights[:horizon] if horizon <= len(base_weights) else base_weights + [1.5] * (horizon - len(base_weights))
    if args.get('loss_func') == 'mask_mae':  # If masked MAE requested
        loss = masked_mae_loss(mmn, mask_value=0.0)  # Build masked MAE
    elif args.get('loss_func') == 'mae':  # If MAE requested
        loss = horizon_weighted_mae(weights)  # Use weighted MAE across horizons
    elif args.get('loss_func') == 'mse':  # If MSE requested
        loss = torch.nn.MSELoss().to(device)  # Use MSE loss
    else:
        raise ValueError(f"Unknown loss function: {args.get('loss_func')}")  # Raise error for unknown loss
    
    # Setup optimizer
    optimizer = torch.optim.Adam(
        params=model.parameters(), 
        lr=args.get('lr_init'), 
        eps=1.0e-8,
        weight_decay=0, 
        amsgrad=False
    )  # Create Adam optimizer with chosen hyperparameters
    
    # Setup learning rate scheduler
    lr_scheduler = None  # Default to no scheduler
    if args.get('lr_decay'):  # If learning-rate decay is enabled
        print('Applying learning rate decay.')  # Inform user
        lr_scheduler = torch.optim.lr_scheduler.MultiStepLR(
            optimizer=optimizer,
            milestones=[0.5 * args.get('epochs'), 0.7 * args.get('epochs'), 0.9 * args.get('epochs')],
            gamma=0.1
        )  # Reduce LR at specified fractions of total epochs
    
    # Initialize trainer
    trainer = Trainer(
        model, loss, optimizer, train_loader, val_loader, test_loader, 
        args={**args, "device": device}, lr_scheduler=lr_scheduler
    )  # Create Trainer instance to manage training loop
    
    # Start training
    print("Starting training...")  # Status message
    y_pred, y_true = trainer.train()  # Train model and get predictions and targets
    print(f"Best model checkpoint saved to: {trainer.best_path}")
    if y_pred is None or y_true is None:
        print("Training did not produce predictions/targets; check logs for issues.")
        return
    
    # Evaluate on test set
    print("Evaluating on test set...")  # Status message
    y1, y2 = trainer.test(trainer.model, trainer.args, test_loader, trainer.logger)  # Run evaluation
    
    # Convert predictions and targets (returns) and reconstruct prices
    # Use all horizon steps (B, H, 1) -> (B, H)
    y_p_ret = y1.detach().cpu().numpy()[:, :, 0]
    y_t_ret = y2.detach().cpu().numpy()[:, :, 0]
    base_test = base_split["test"].numpy()
    
    # Reconstruct price paths without chaining errors: Price_{t+k} = base_price * (1 + r_k)
    y_p_price = base_test[:, None] * (1.0 + y_p_ret)
    y_t_price = base_test[:, None] * (1.0 + y_t_ret)
    
    # Price metrics across all steps
    price_mae = np.mean(np.abs(y_p_price - y_t_price))
    price_rmse = np.sqrt(np.mean((y_p_price - y_t_price) ** 2))
    
    # Return metrics directly on predicted vs true horizon-wise returns
    return_p_flat = torch.tensor(y_p_ret.reshape(-1, 1))
    return_t_flat = torch.tensor(y_t_ret.reshape(-1, 1))
    
    # Calculate metrics on returns
    mae, rmse, _ = All_Metrics(return_p_flat, return_t_flat, None, None)  # MAE/RMSE on returns
    IC = pearson_correlation(return_t_flat, return_p_flat)  # Pearson correlation
    RIC = rank_information_coefficient(return_t_flat[:, 0], return_p_flat[:, 0])  # Rank correlation
    
    print(f"Final Results:")  # Header
    print(f"MAE: {mae:.4f}")  # Print MAE
    print(f"RMSE: {rmse:.4f}")  # Print RMSE
    print(f"Information Coefficient (IC): {IC:.4f}")  # Print IC
    print(f"Rank Information Coefficient (RIC): {RIC:.4f}")  # Print RIC
    
    # Save results
    result_train_file = os.path.join("SAMBA_Model", "results")  # Path for results
    os.makedirs(result_train_file, exist_ok=True)  # Create directory if missing
    
    with open('samba_results.txt', 'a') as f:  # Open results file in append mode
        f.write(f"IC: {np.array(IC)}\n")  # Write IC
        f.write(f"RIC: {np.array(RIC)}\n")  # Write RIC
        f.write(f"MAE: {np.array(mae)}\n")  # Write MAE
        f.write(f"RMSE: {np.array(rmse)}\n\n")  # Write RMSE and blank line
        f.write(f"Price_MAE: {price_mae:.4f}\n")  # Write price MAE
        f.write(f"Price_RMSE: {price_rmse:.4f}\n\n")  # Write price RMSE
    
    print("Training completed successfully!")  # Completion message


if __name__ == "__main__":
    main()  # Run main when script is executed directly
