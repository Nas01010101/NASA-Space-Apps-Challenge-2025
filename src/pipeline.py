"""
Simplified end-to-end pipeline for exoplanet classification.

This module provides a streamlined pipeline that:
1. Downloads and preprocesses data
2. Engineers features
3. Trains XGBoost model
4. Evaluates performance

Everything in one place for simplicity.
"""

import pandas as pd
import numpy as np
from pathlib import Path
from typing import Tuple, Dict, Any, Optional, List
import joblib

from sklearn.preprocessing import StandardScaler
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    roc_auc_score, confusion_matrix, classification_report
)
from xgboost import XGBClassifier

from .data.download import fetch_dataset, get_dataset_info
from .data.preprocess import clean_data, encode_target, split_data


def run_full_pipeline(
    dataset_name: str = 'kepler',
    use_cached_data: bool = True,
    save_model: bool = True,
    verbose: bool = True,
    selected_features: Optional[List[str]] = None
) -> Dict[str, Any]:
    """
    Run the complete pipeline from data download to model evaluation.
    
    Args:
        dataset_name: Which dataset to use ('kepler', 'tess', or 'k2')
        use_cached_data: Use cached data if available
        save_model: Save trained model to disk
        verbose: Print progress messages
        
    Returns:
        Dictionary containing all pipeline results:
        - data: preprocessed dataframes
        - model: trained XGBoost model
        - metrics: evaluation metrics
        - predictions: test set predictions
    """
    results = {}
    
    # Step 1: Download data
    if verbose:
        print("\n" + "=" * 80)
        print(f"EXOPLANET-AI PIPELINE - {dataset_name.upper()}")
        print("=" * 80)
        print(f"\n[1/5] 📥 Downloading {dataset_name} data...")
    
    # Get dataset info
    dataset_info = get_dataset_info(dataset_name)
    df_raw = fetch_dataset(dataset_name, use_cache=use_cached_data, verbose=verbose)
    results['raw_data_shape'] = df_raw.shape
    results['dataset_name'] = dataset_name
    results['dataset_info'] = dataset_info
    
    # Step 2: Preprocess
    if verbose:
        print("\n[2/5] 🧹 Preprocessing data...")
    
    target_col = dataset_info['disposition_col']
    positive_class = dataset_info['positive_class']
    negative_class = dataset_info['negative_class']
    
    df_clean = clean_data(df_raw, target_col=target_col,
                          positive_class=positive_class,
                          negative_class=negative_class,
                          verbose=verbose)
    df_encoded = encode_target(df_clean, target_col=target_col, positive_class=positive_class)
    train_df, val_df, test_df = split_data(df_encoded, verbose=verbose)
    
    results['clean_data_shape'] = df_clean.shape
    results['class_distribution'] = df_encoded['target'].value_counts().to_dict()
    
    # Step 3: Feature engineering
    if verbose:
        print("\n[3/5] ⚙️ Engineering features...")
    
    # Use selected features if provided, otherwise use default feature set
    if selected_features is not None:
        # Use user-selected features
        feature_cols = [col for col in selected_features if col in train_df.columns]
        if verbose:
            print(f"   ✓ Using {len(feature_cols)} user-selected features")
    else:
        # Use default feature set (dataset-agnostic)
        feature_cols = [
            'koi_period', 'koi_depth', 'koi_duration', 'koi_model_snr',
            'koi_steff', 'koi_srad', 'koi_prad', 'koi_teq', 'koi_insol',
            # TESS equivalents
            'period', 'depth', 'duration', 'snr', 'teff', 'srad', 'prad', 'teq', 'insol',
            # K2 equivalents  
            'pl_orbper', 'pl_trandep', 'pl_trandur', 'pl_snr', 'st_teff', 'st_rad', 'pl_rade', 'pl_eqt', 'pl_insol'
        ]
        
        # Use only available features
        feature_cols = [col for col in feature_cols if col in train_df.columns]
    
    X_train = train_df[feature_cols]
    y_train = train_df['target']
    X_val = val_df[feature_cols]
    y_val = val_df['target']
    X_test = test_df[feature_cols]
    y_test = test_df['target']
    
    if verbose:
        print(f"   ✓ Selected {len(feature_cols)} features")
        print(f"   Features: {feature_cols}")
    
    # Scale features
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_val_scaled = scaler.transform(X_val)
    X_test_scaled = scaler.transform(X_test)
    
    if verbose:
        print(f"   ✓ Scaled features using StandardScaler")
    
    results['features'] = feature_cols
    results['scaler'] = scaler
    
    # Step 4: Train model
    if verbose:
        print("\n[4/5] 🤖 Training XGBoost model...")
    
    # Calculate scale_pos_weight for class imbalance
    n_neg = (y_train == 0).sum()
    n_pos = (y_train == 1).sum()
    scale_pos_weight = n_neg / n_pos
    
    model = XGBClassifier(
        n_estimators=200,
        max_depth=6,
        learning_rate=0.1,
        scale_pos_weight=scale_pos_weight,
        random_state=42,
        eval_metric='logloss'
    )
    
    model.fit(
        X_train_scaled, y_train,
        eval_set=[(X_val_scaled, y_val)],
        verbose=False
    )
    
    if verbose:
        print(f"   ✓ Model trained on {len(X_train)} samples")
    
    results['model'] = model
    
    # Step 5: Evaluate
    if verbose:
        print("\n[5/5] 📊 Evaluating model...")
    
    # Predictions
    y_pred_train = model.predict(X_train_scaled)
    y_pred_val = model.predict(X_val_scaled)
    y_pred_test = model.predict(X_test_scaled)
    
    y_pred_proba_test = model.predict_proba(X_test_scaled)[:, 1]
    
    # Metrics
    metrics = {
        'train': {
            'accuracy': accuracy_score(y_train, y_pred_train),
            'precision': precision_score(y_train, y_pred_train),
            'recall': recall_score(y_train, y_pred_train),
            'f1': f1_score(y_train, y_pred_train),
        },
        'val': {
            'accuracy': accuracy_score(y_val, y_pred_val),
            'precision': precision_score(y_val, y_pred_val),
            'recall': recall_score(y_val, y_pred_val),
            'f1': f1_score(y_val, y_pred_val),
        },
        'test': {
            'accuracy': accuracy_score(y_test, y_pred_test),
            'precision': precision_score(y_test, y_pred_test),
            'recall': recall_score(y_test, y_pred_test),
            'f1': f1_score(y_test, y_pred_test),
            'roc_auc': roc_auc_score(y_test, y_pred_proba_test),
        }
    }
    
    results['metrics'] = metrics
    results['confusion_matrix'] = confusion_matrix(y_test, y_pred_test)
    results['predictions'] = {
        'y_test': y_test.values,
        'y_pred': y_pred_test,
        'y_pred_proba': y_pred_proba_test
    }
    
    if verbose:
        print(f"\n   Test Set Results:")
        print(f"   ✓ Accuracy:  {metrics['test']['accuracy']:.3f}")
        print(f"   ✓ Precision: {metrics['test']['precision']:.3f}")
        print(f"   ✓ Recall:    {metrics['test']['recall']:.3f}")
        print(f"   ✓ F1 Score:  {metrics['test']['f1']:.3f}")
        print(f"   ✓ ROC-AUC:   {metrics['test']['roc_auc']:.3f}")
    
    # Save model
    if save_model:
        model_path = Path(__file__).parent.parent / "models" / f"xgboost_{dataset_name}_model.joblib"
        model_path.parent.mkdir(parents=True, exist_ok=True)
        
        # Save model and scaler together
        joblib.dump({
            'model': model,
            'scaler': scaler,
            'features': feature_cols,
            'dataset_name': dataset_name,
            'dataset_info': dataset_info
        }, model_path)
        
        if verbose:
            print(f"\n   ✓ Model saved to {model_path}")
    
    if verbose:
        print("\n" + "=" * 80)
        print("✅ PIPELINE COMPLETE!")
        print("=" * 80)
    
    return results


def load_trained_model(model_path: str = None):
    """
    Load a trained model from disk.
    
    Args:
        model_path: Path to saved model (default: models/xgboost_model.joblib)
        
    Returns:
        Dictionary with model, scaler, and feature list
    """
    if model_path is None:
        model_path = Path(__file__).parent.parent / "models" / "xgboost_model.joblib"
    
    model_data = joblib.load(model_path)
    return model_data


def predict_single(
    model_data: Dict,
    features: Dict[str, float]
) -> Tuple[int, float]:
    """
    Make prediction for a single exoplanet candidate.
    
    Args:
        model_data: Dictionary from load_trained_model()
        features: Dictionary of feature values
        
    Returns:
        Tuple of (prediction, probability)
        prediction: 0 = FALSE POSITIVE, 1 = CONFIRMED
        probability: confidence score (0-1)
    """
    model = model_data['model']
    scaler = model_data['scaler']
    feature_names = model_data['features']
    
    # Create feature vector in correct order
    X = np.array([[features[f] for f in feature_names]])
    
    # Scale and predict
    X_scaled = scaler.transform(X)
    prediction = model.predict(X_scaled)[0]
    probability = model.predict_proba(X_scaled)[0, 1]
    
    return int(prediction), float(probability)

