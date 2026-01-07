# -*- coding: utf-8 -*-
"""
Configuration module for SAMBA traffic prediction model
"""

from .model_config import ModelArgs, TrainingConfig  # Re-export configuration classes for easy import

__all__ = ['ModelArgs', 'TrainingConfig']  # Define what gets imported when using * syntax
