"""
Data acquisition and preprocessing module.

This module handles:
- Downloading datasets from NASA Exoplanet Archive
- Cleaning and preprocessing raw data
- Handling missing values and outliers
- Train/validation/test splits
"""

from .download import (
    fetch_koi_data, 
    fetch_k2_data, 
    fetch_tess_data,
    fetch_dataset,
    get_dataset_info
)
from .preprocess import clean_data, split_data

__all__ = [
    'fetch_koi_data',
    'fetch_k2_data',
    'fetch_tess_data',
    'fetch_dataset',
    'get_dataset_info',
    'clean_data',
    'split_data',
]

