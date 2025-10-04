"""
Data preprocessing and cleaning utilities.

Functions for handling missing values, outliers, and data splits.
"""

import pandas as pd
import numpy as np
from typing import Tuple, Optional, List
from sklearn.model_selection import train_test_split


def clean_data(
    df: pd.DataFrame,
    target_col: str = 'koi_disposition',
    drop_candidates: bool = True,
    positive_class: str = 'CONFIRMED',
    negative_class: str = 'FALSE POSITIVE',
    verbose: bool = True
) -> pd.DataFrame:
    """
    Clean and preprocess raw exoplanet data.
    
    Performs:
    1. Filter to binary classification (confirmed vs false positive)
    2. Remove duplicates
    3. Drop columns with excessive missing data
    4. Handle remaining missing values
    5. Remove obvious outliers
    
    Args:
        df: Raw DataFrame from NASA Archive
        target_col: Name of target column
        drop_candidates: If True, keep only confirmed and false positive classes
        positive_class: Label for confirmed planets (dataset-specific)
        negative_class: Label for false positives (dataset-specific)
        verbose: Print progress messages
        
    Returns:
        Cleaned DataFrame ready for feature engineering
        
    Example:
        >>> raw_df = fetch_koi_data()
        >>> clean_df = clean_data(raw_df, positive_class='CONFIRMED', 
        ...                       negative_class='FALSE POSITIVE')
        >>> clean_df['koi_disposition'].value_counts()
        CONFIRMED         2746
        FALSE POSITIVE    4839
    """
    if verbose:
        print(f"🧹 Cleaning data...")
        print(f"   Input shape: {df.shape}")
    
    df_clean = df.copy()
    
    # Step 1: Filter for binary classification
    if drop_candidates:
        original_len = len(df_clean)
        df_clean = df_clean[df_clean[target_col].isin([positive_class, negative_class])]
        if verbose:
            print(f"   ✓ Filtered to binary classes ({positive_class}/{negative_class}): {original_len} → {len(df_clean)} rows")
    
    # Step 2: Remove duplicates
    original_len = len(df_clean)
    df_clean = df_clean.drop_duplicates()
    if verbose and original_len != len(df_clean):
        print(f"   ✓ Removed {original_len - len(df_clean)} duplicates")
    
    # Step 3: Drop columns with >80% missing data
    missing_threshold = 0.8
    original_cols = len(df_clean.columns)
    missing_pct = df_clean.isna().mean()
    cols_to_keep = missing_pct[missing_pct <= missing_threshold].index
    df_clean = df_clean[cols_to_keep]
    if verbose:
        dropped = original_cols - len(df_clean.columns)
        if dropped > 0:
            print(f"   ✓ Dropped {dropped} columns with >{missing_threshold*100}% missing data")
    
    # Step 4: Handle missing values in remaining columns
    # For numeric columns, fill with median
    numeric_cols = df_clean.select_dtypes(include=[np.number]).columns
    numeric_cols = [col for col in numeric_cols if col != target_col]
    
    for col in numeric_cols:
        if df_clean[col].isna().sum() > 0:
            df_clean[col] = df_clean[col].fillna(df_clean[col].median())
    
    if verbose:
        remaining_missing = df_clean[numeric_cols].isna().sum().sum()
        if remaining_missing == 0:
            print(f"   ✓ Filled missing values in numeric columns")
    
    # Step 5: Remove outliers (optional - using IQR method on key features)
    # We'll be conservative and only remove extreme outliers
    key_features = ['koi_period', 'koi_depth', 'koi_prad', 'koi_model_snr']
    available_features = [f for f in key_features if f in df_clean.columns]
    
    original_len = len(df_clean)
    for feat in available_features:
        Q1 = df_clean[feat].quantile(0.01)
        Q3 = df_clean[feat].quantile(0.99)
        IQR = Q3 - Q1
        lower = Q1 - 3 * IQR  # Very conservative (3x IQR instead of 1.5x)
        upper = Q3 + 3 * IQR
        df_clean = df_clean[(df_clean[feat] >= lower) & (df_clean[feat] <= upper)]
    
    if verbose and original_len != len(df_clean):
        print(f"   ✓ Removed {original_len - len(df_clean)} extreme outliers")
    
    if verbose:
        print(f"   ✓ Final shape: {df_clean.shape}")
        print(f"   ✓ Class balance:")
        print(f"      {df_clean[target_col].value_counts().to_dict()}")
    
    return df_clean


def handle_missing_values(
    df: pd.DataFrame,
    strategy: str = 'median',
    threshold: float = 0.5
) -> pd.DataFrame:
    """
    Handle missing values in dataset.
    
    Args:
        df: Input DataFrame
        strategy: Imputation strategy ('median', 'mean', 'mode', 'drop')
        threshold: Max fraction of missing values before dropping column
        
    Returns:
        DataFrame with missing values handled
        
    Example:
        >>> df_clean = handle_missing_values(df, strategy='median')
    """
    # TODO: Implement missing value handling
    print(f"TODO: Handle missing values with strategy: {strategy}")
    return df.copy()


def remove_outliers(
    df: pd.DataFrame,
    columns: Optional[List[str]] = None,
    method: str = 'iqr',
    threshold: float = 3.0
) -> pd.DataFrame:
    """
    Remove outliers from specified columns.
    
    Args:
        df: Input DataFrame
        columns: Columns to check for outliers (None = all numeric)
        method: Outlier detection method ('iqr', 'zscore')
        threshold: Threshold for outlier detection
        
    Returns:
        DataFrame with outliers removed
        
    Example:
        >>> df_clean = remove_outliers(df, method='iqr')
    """
    # TODO: Implement outlier removal
    print(f"TODO: Remove outliers using method: {method}")
    return df.copy()


def split_data(
    df: pd.DataFrame,
    target_col: str = 'target',
    test_size: float = 0.15,
    val_size: float = 0.15,
    random_state: int = 42,
    stratify: bool = True,
    verbose: bool = True
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """
    Split data into train, validation, and test sets.
    
    Performs stratified splitting to maintain class balance across all sets.
    
    Args:
        df: Input DataFrame (should have binary target)
        target_col: Target column for stratification
        test_size: Fraction for test set (default: 0.15)
        val_size: Fraction for validation set (default: 0.15)
        random_state: Random seed for reproducibility
        stratify: If True, maintain class balance across splits
        verbose: Print split statistics
        
    Returns:
        Tuple of (train_df, val_df, test_df)
        
    Example:
        >>> train, val, test = split_data(df)
        >>> print(f"Train: {len(train)}, Val: {len(val)}, Test: {len(test)}")
        Train: 5306, Val: 1138, Test: 1138
    """
    if target_col not in df.columns:
        raise ValueError(f"Target column '{target_col}' not found in DataFrame")
    
    # First split: separate out test set
    stratify_col = df[target_col] if stratify else None
    train_val_df, test_df = train_test_split(
        df,
        test_size=test_size,
        random_state=random_state,
        stratify=stratify_col
    )
    
    # Second split: separate train and validation
    # Adjust val_size to be fraction of remaining data
    val_size_adjusted = val_size / (1 - test_size)
    stratify_col = train_val_df[target_col] if stratify else None
    train_df, val_df = train_test_split(
        train_val_df,
        test_size=val_size_adjusted,
        random_state=random_state,
        stratify=stratify_col
    )
    
    if verbose:
        print(f"\n📊 Data Split:")
        print(f"   Train: {len(train_df):,} ({len(train_df)/len(df)*100:.1f}%)")
        print(f"   Val:   {len(val_df):,} ({len(val_df)/len(df)*100:.1f}%)")
        print(f"   Test:  {len(test_df):,} ({len(test_df)/len(df)*100:.1f}%)")
        
        print(f"\n   Class distribution:")
        for split_name, split_df in [('Train', train_df), ('Val', val_df), ('Test', test_df)]:
            counts = split_df[target_col].value_counts()
            pos_pct = counts.get(1, 0) / len(split_df) * 100
            print(f"      {split_name}: {counts.get(1, 0)} positive ({pos_pct:.1f}%), "
                  f"{counts.get(0, 0)} negative ({100-pos_pct:.1f}%)")
    
    return train_df, val_df, test_df


def encode_target(
    df: pd.DataFrame,
    target_col: str = 'koi_disposition',
    positive_class: str = 'CONFIRMED',
    new_col_name: str = 'target'
) -> pd.DataFrame:
    """
    Encode target variable as binary (1 = exoplanet, 0 = false positive).
    
    Creates a new binary column where:
    - 1 = positive_class (CONFIRMED exoplanet)
    - 0 = negative class (FALSE POSITIVE)
    
    Args:
        df: Input DataFrame
        target_col: Name of target column
        positive_class: Label for positive class (typically 'CONFIRMED')
        new_col_name: Name for new binary column
        
    Returns:
        DataFrame with binary target column added
        
    Example:
        >>> df_encoded = encode_target(df)
        >>> print(df_encoded['target'].value_counts())
        0    4839  # FALSE POSITIVE
        1    2746  # CONFIRMED
    """
    df_encoded = df.copy()
    df_encoded[new_col_name] = (df_encoded[target_col] == positive_class).astype(int)
    return df_encoded

