"""
Feature engineering utilities for exoplanet classification.

Functions for creating, transforming, and selecting features from raw data.
"""

import pandas as pd
import numpy as np
from typing import List, Optional, Tuple
from sklearn.preprocessing import StandardScaler, RobustScaler


def engineer_features(
    df: pd.DataFrame,
    target_col: str = 'koi_disposition'
) -> Tuple[pd.DataFrame, pd.Series]:
    """
    Engineer features from raw exoplanet data.
    
    Creates derived features including:
    - Transit depth ratios
    - Orbital characteristics
    - Stellar density estimates
    - SNR-based features
    
    Args:
        df: Cleaned DataFrame
        target_col: Name of target column
        
    Returns:
        Tuple of (feature_df, target_series)
        
    Example:
        >>> X, y = engineer_features(clean_df)
        >>> print(X.shape, y.shape)
    """
    # TODO: Implement feature engineering
    # Key features to create:
    # 1. Transit depth / stellar radius ratio
    # 2. Orbital semi-major axis (Kepler's 3rd law)
    # 3. Planet equilibrium temperature
    # 4. Stellar density proxy
    # 5. SNR-based confidence metrics
    
    print("TODO: Implement feature engineering")
    print(f"Input shape: {df.shape}")
    
    # Placeholder
    X = df.drop(columns=[target_col], errors='ignore')
    y = df[target_col] if target_col in df.columns else None
    
    return X, y


def select_features(
    X: pd.DataFrame,
    y: Optional[pd.Series] = None,
    method: str = 'manual',
    k: int = 20,
    feature_names: Optional[List[str]] = None
) -> List[str]:
    """
    Select features either automatically or manually.
    
    Args:
        X: Feature DataFrame
        y: Target Series (required for automatic methods)
        method: Selection method:
            - 'manual': User-specified features (requires feature_names)
            - 'all': Return all features
            - 'mutual_info': Automatic selection by mutual information
            - 'f_classif': Automatic selection by F-statistic
        k: Number of top features (for automatic methods)
        feature_names: Specific feature names (for manual selection)
        
    Returns:
        List of selected feature names
        
    Examples:
        >>> # Manual selection
        >>> selected = select_features(X, method='manual', 
        ...     feature_names=['koi_period', 'koi_depth'])
        
        >>> # Automatic selection
        >>> selected = select_features(X, y, method='mutual_info', k=15)
        
        >>> # All features
        >>> selected = select_features(X, method='all')
    """
    if method == 'manual':
        if feature_names is None:
            raise ValueError("feature_names required for manual selection")
        # Validate that requested features exist
        available = set(X.columns)
        requested = set(feature_names)
        missing = requested - available
        if missing:
            print(f"Warning: Features not found: {missing}")
        return [f for f in feature_names if f in available]
    
    elif method == 'all':
        return list(X.columns)
    
    else:
        # Automatic feature selection
        if y is None:
            raise ValueError(f"y (target) required for method '{method}'")
        # TODO: Implement automatic feature selection algorithms
        print(f"TODO: Implement automatic selection using {method}")
        return list(X.columns[:k])


def get_available_features(df: pd.DataFrame, exclude: Optional[List[str]] = None) -> List[str]:
    """
    Get list of available features, optionally excluding certain columns.
    
    Args:
        df: Input DataFrame
        exclude: List of column names to exclude (e.g., target, IDs)
        
    Returns:
        List of available feature names
        
    Example:
        >>> features = get_available_features(df, exclude=['koi_disposition', 'kepid'])
        >>> print(features)
    """
    if exclude is None:
        exclude = []
    return [col for col in df.columns if col not in exclude]


def scale_features(
    X_train: pd.DataFrame,
    X_val: Optional[pd.DataFrame] = None,
    X_test: Optional[pd.DataFrame] = None,
    method: str = 'standard'
) -> Tuple:
    """
    Scale features using specified method.
    
    Args:
        X_train: Training features
        X_val: Validation features (optional)
        X_test: Test features (optional)
        method: Scaling method ('standard', 'robust', 'minmax')
        
    Returns:
        Tuple of scaled DataFrames (train, val, test, scaler)
        
    Example:
        >>> X_train_s, X_val_s, X_test_s, scaler = scale_features(
        ...     X_train, X_val, X_test, method='robust'
        ... )
    """
    # TODO: Implement feature scaling
    print(f"TODO: Scale features using {method} scaler")
    
    scaler = StandardScaler() if method == 'standard' else RobustScaler()
    
    # Placeholder
    return X_train, X_val, X_test, scaler


def create_polynomial_features(
    df: pd.DataFrame,
    columns: List[str],
    degree: int = 2
) -> pd.DataFrame:
    """
    Create polynomial features for specified columns.
    
    Args:
        df: Input DataFrame
        columns: Columns to create polynomials for
        degree: Polynomial degree
        
    Returns:
        DataFrame with polynomial features added
        
    Example:
        >>> df_poly = create_polynomial_features(df, ['koi_period'], degree=2)
    """
    # TODO: Implement polynomial feature creation
    print(f"TODO: Create polynomial features (degree={degree})")
    return df.copy()

