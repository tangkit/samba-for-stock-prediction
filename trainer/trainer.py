# -*- coding: utf-8 -*-
"""
Trainer class for SAMBA model
"""

import os  # Import os for path handling
import time  # Import time to measure training duration
import copy  # Import copy to deep copy model states
import torch  # Import torch for tensor operations
import torch.nn as nn  # Import neural network utilities
import numpy as np  # Import numpy for numerical operations
from utils.logger import get_logger  # Import logger utility
from utils.metrics import All_Metrics  # Import metric helper


class Trainer:
    """Trainer class for SAMBA model"""
    
    def __init__(self, model, loss, optimizer, train_loader, val_loader, test_loader, args, lr_scheduler=None):
        super(Trainer, self).__init__()  # Initialize parent object
        self.model = model  # Store model to train
        self.loss = loss  # Store loss function
        self.optimizer = optimizer  # Store optimizer
        self.train_loader = train_loader  # DataLoader for training data
        self.val_loader = val_loader  # DataLoader for validation data
        self.test_loader = test_loader  # DataLoader for test data
        self.args = args  # Store configuration dictionary
        self.lr_scheduler = lr_scheduler  # Store optional learning-rate scheduler
        self.train_per_epoch = len(train_loader)  # Number of batches per training epoch
        
        if val_loader is not None:  # If validation loader exists
            self.val_per_epoch = len(val_loader)  # Number of batches per validation epoch
        
        self.best_path = os.path.join(self.args.get('log_dir'), 'best_model.pth')  # Path to save best model
        self.loss_figure_path = os.path.join(self.args.get('log_dir'), 'loss.png')  # Placeholder path for loss plot
        
        # Setup logging
        if os.path.isdir(args.get('log_dir')) == False and not args.get('debug'):  # If log dir missing and not in debug
            os.makedirs(args.get('log_dir'), exist_ok=True)  # Create log directory
        self.logger = get_logger(args.get('log_dir'), name=args.get('model'), debug=args.get('debug'))  # Create logger
        self.logger.info('Experiment log path in: {}'.format(args.get('log_dir')))  # Log path info
    
    def val_epoch(self, epoch, val_dataloader):
        """Validation epoch"""
        self.model.eval()  # Switch model to evaluation mode
        total_val_loss = 0  # Accumulator for validation loss
        
        with torch.no_grad():  # Disable gradient computation
            for batch_idx, (data, target) in enumerate(val_dataloader):  # Loop through validation batches
                data = data.to(self.args.get('device'))  # Input batch
                label = target.to(self.args.get('device'))  # Ground truth batch
                output = self.model(data)  # Forward pass
                loss = self.loss(output, label)  # Compute loss
                
                # A whole batch of Metr_LA is filtered
                if not torch.isnan(loss):  # Ensure loss is valid
                    total_val_loss += loss.item()  # Accumulate loss
        
        val_loss = total_val_loss / len(val_dataloader)  # Average validation loss
        self.logger.info('**********Val Epoch {}: average Loss: {:.6f}'.format(epoch, val_loss))  # Log validation loss
        return val_loss  # Return validation loss
    
    def train_epoch(self, epoch):
        """Training epoch"""
        self.model.train()  # Set model to training mode
        total_loss = 0  # Accumulator for training loss
        loss_values = []  # List to store loss per batch
        
        for batch_idx, (data, target) in enumerate(self.train_loader):  # Iterate over training batches
            data = data.to(self.args.get('device'))  # Input batch
            label = target.to(self.args.get('device'))  # (..., 1) Ground truth batch
            self.optimizer.zero_grad()  # Reset gradients
            
            # Data and target shape: B, T, N, F; output shape: B, T, N, F
            output = self.model(data)  # Forward pass through model
            loss = self.loss(output, label)  # Compute loss
            loss.backward()  # Backpropagate gradients
            
            # Add max grad clipping
            if self.args.get('grad_norm'):  # If gradient clipping is enabled
                torch.nn.utils.clip_grad_norm_(self.model.parameters(), self.args.get('max_grad_norm'))  # Clip gradients
            
            self.optimizer.step()  # Update model parameters
            total_loss += loss.item()  # Accumulate loss
            loss_values.append(loss.item())  # Store loss for analysis
            
            # Log information
            if batch_idx % self.args.get('log_step') == 0:  # If it's time to log
                self.logger.info('Train Epoch {}: {}/{} Loss: {:.6f}'.format(
                    epoch, batch_idx, self.train_per_epoch, loss.item()))  # Log batch progress
        
        train_epoch_loss = total_loss / self.train_per_epoch  # Average loss for the epoch
        self.logger.info('**********Train Epoch {}: averaged Loss: {:.6f}'.format(epoch, train_epoch_loss))  # Log average loss
        
        # Learning rate decay
        if self.args.get('lr_decay'):  # If LR decay is enabled
            self.lr_scheduler.step()  # Step the scheduler
        
        return train_epoch_loss  # Return training loss
    
    def train(self):
        """Main training loop"""
        best_model = copy.deepcopy(self.model.state_dict())  # Initialize best model state
        best_loss = float('inf')  # Initialize best loss to infinity
        not_improved_count = 0  # Counter for early stopping
        train_loss_list = []  # Track training losses
        val_loss_list = []  # Track validation losses
        start_time = time.time()  # Record start time
        
        for epoch in range(1, self.args.get('epochs') + 1):  # Loop over epochs
            train_epoch_loss = self.train_epoch(epoch)  # Run training epoch
            
            if self.val_loader is None:  # If no validation set
                val_dataloader = self.test_loader  # Use test loader for validation
            else:
                val_dataloader = self.val_loader  # Use provided validation loader
            
            val_epoch_loss = self.val_epoch(epoch, val_dataloader)  # Run validation
            
            train_loss_list.append(train_epoch_loss)  # Store training loss
            val_loss_list.append(val_epoch_loss)  # Store validation loss
            
            if train_epoch_loss > 1e6:  # Check for gradient explosion
                self.logger.warning('Gradient explosion detected. Ending...')  # Warn user
                break  # Stop training
            
            if val_epoch_loss < best_loss:  # If validation improved
                best_loss = val_epoch_loss  # Update best loss
                not_improved_count = 0  # Reset counter
                best_state = True  # Mark this epoch as best
            else:
                not_improved_count += 1  # Increment counter when no improvement
                best_state = False  # Mark as not best
            
            # Early stop
            if self.args.get('early_stop'):  # If early stopping is enabled
                if not_improved_count == self.args.get('early_stop_patience'):  # Check patience
                    self.logger.info("Validation performance didn't improve for {} epochs. "
                                     "Training stops.".format(self.args.get('early_stop_patience')))  # Log stop
                    break  # Exit training loop
            
            # Save the best state
            if best_state:  # If this is the best epoch
                self.logger.info('*********************************Current best model saved!')  # Log saving
                best_model = copy.deepcopy(self.model.state_dict())  # Deep copy model weights
        
        training_time = time.time() - start_time  # Compute total training time
        self.logger.info("Total training time: {:.4f}min, best loss: {:.6f}".format((training_time / 60), best_loss))  # Log training summary
        
        # Save the best model to file
        # Save the best model to file
        if not self.args.get('debug'):  # If not in debug mode
            os.makedirs(os.path.dirname(self.best_path) or ".", exist_ok=True)
            torch.save(best_model, self.best_path)  # Save best model weights
            self.logger.info("Saving current best model to " + self.best_path)  # Log save path
        
        # Test
        self.model.load_state_dict(best_model)  # Load best model weights into model
        y1, y2 = self.test(self.model, self.args, self.test_loader, self.logger)  # Evaluate on test set
        
        return y1, y2  # Return predictions and truths
    
    def save_checkpoint(self):
        """Save training checkpoint"""
        state = {
            'state_dict': self.model.state_dict(),
            'optimizer': self.optimizer.state_dict(),
            'config': self.args
        }  # Build checkpoint dictionary
        torch.save(state, self.best_path)  # Save checkpoint to disk
        self.logger.info("Saving current best model to " + self.best_path)  # Log save action
    
    @staticmethod
    def test(model, args, data_loader, logger, path=None):
        """Test the model"""
        if path is not None:  # If a checkpoint path is provided
            check_point = torch.load(path)  # Load checkpoint
            state_dict = check_point['state_dict']  # Extract model weights
            args = check_point['config']  # Extract configuration
            model.load_state_dict(state_dict)  # Load weights into model
            model.to(args.get('device'))  # Move model to correct device
        
        model.eval()  # Set model to eval mode
        y_pred = []  # Collect predictions
        y_true = []  # Collect true labels
        
        with torch.no_grad():  # Disable gradients
            for batch_idx, (data, target) in enumerate(data_loader):  # Iterate over test data
                data = data  # Input batch
                label = target  # Ground truth batch
                output = model(data)  # Forward pass
                
                y_true.append(label)  # Store true labels
                y_pred.append(output)  # Store predictions
        
        y_pred = torch.cat(y_pred, dim=0)  # Concatenate predictions
        y_true = torch.cat(y_true, dim=0)  # Concatenate truths
        
        mae, rmse, _ = All_Metrics(y_pred, y_true, args.get('mae_thresh'), args.get('mape_thresh'))  # Compute metrics
        logger.info("Average Horizon (normalized), MAE: {:.4f}, MSE: {:.4f}".format(mae, rmse))  # Log metrics
        
        # Optional price-scale metrics if provided
        price_min = args.get('price_min')
        price_max = args.get('price_max')
        if price_min is not None and price_max is not None:
            scale = price_max - price_min
            yp_price = y_pred * scale + price_min
            yt_price = y_true * scale + price_min
            price_mae = torch.mean(torch.abs(yp_price - yt_price)).item()
            price_rmse = torch.sqrt(torch.mean((yp_price - yt_price) ** 2)).item()
            logger.info("Average Horizon (price), MAE: {:.4f}, RMSE: {:.4f}".format(price_mae, price_rmse))
        
        return y_pred, y_true  # Return predictions and truths
    
    @staticmethod
    def _compute_sampling_threshold(global_step, k):
        """Compute the sampling probability for scheduled sampling using inverse sigmoid."""
        import math  # Import math for exponential calculation
        return k / (k + math.exp(global_step / k))  # Return inverse sigmoid probability
