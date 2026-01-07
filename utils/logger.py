# -*- coding: utf-8 -*-
"""
Logging utilities
"""

import os  # Import os for file path handling
import logging  # Import logging to create loggers


def get_logger(root, name=None, debug=True):
    """
    Create a logger for training and evaluation
    
    Args:
        root: Root directory for log files
        name: Logger name
        debug: If True, show DEBUG and INFO in screen; if False, show DEBUG in file and info in both screen&file
    
    Returns:
        logger: Configured logger instance
    """
    # Create a logger
    logger = logging.getLogger(name)  # Create or fetch a logger with the given name
    # critical > error > warning > info > debug > notset
    logger.setLevel(logging.DEBUG)  # Set the lowest level to capture all messages
    
    # Define the format
    formatter = logging.Formatter('%(asctime)s: %(message)s', "%Y-%m-%d %H:%M")  # Timestamped format
    
    # Create another handler for output log to console
    console_handler = logging.StreamHandler()  # Handler that writes to stdout
    if debug:
        console_handler.setLevel(logging.DEBUG)  # Show debug info on console
    else:
        console_handler.setLevel(logging.INFO)  # Show only info and above on console
        # Create a handler for write log to file
        logfile = os.path.join(root, 'run.log')  # Build path to log file
        print('Creat Log File in: ', logfile)  # Notify user about log file location
        file_handler = logging.FileHandler(logfile, mode='w')  # Handler that writes to file
        file_handler.setLevel(logging.DEBUG)  # File captures debug level
        file_handler.setFormatter(formatter)  # Apply format to file handler
    
    console_handler.setFormatter(formatter)  # Apply format to console handler
    
    # Add Handler to logger
    logger.addHandler(console_handler)  # Attach console handler
    if not debug:
        logger.addHandler(file_handler)  # Attach file handler when not in debug
    
    return logger  # Return configured logger
