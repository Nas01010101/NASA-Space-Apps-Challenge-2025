"""
Feature engineering module.

This module handles:
- Extracting features from raw exoplanet data
- Creating derived features
- Feature selection and transformation
"""

from .engineering import engineer_features, select_features, get_available_features

__all__ = [
    'engineer_features',
    'select_features',
    'get_available_features',
]

