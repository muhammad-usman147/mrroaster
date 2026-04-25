"""Feature extraction and engineering."""
import numpy as np
import pandas as pd
from typing import List, Dict, Tuple


def build_feature_matrix(df: pd.DataFrame) -> np.ndarray:
    """
    Build feature matrix from preprocessed DataFrame.
    
    Selects relevant numeric and encoded features for ML training.
    
    Args:
        df: Preprocessed DataFrame with all columns
        
    Returns:
        Feature matrix (n_samples, n_features)
    """
    # Select feature columns (exclude target and IDs)
    exclude_cols = {'roasting_batch_id', 'origin_id', 'id', 'quality_tier', 'total_cup_points'}
    
    # Numeric and encoded features (all except strings)
    feature_cols = [
        col for col in df.columns 
        if col not in exclude_cols 
        and df[col].dtype in [np.number]
    ]
    
    print(f"Using {len(feature_cols)} features for ML training:")
    print(f"  {feature_cols}")
    
    return df[feature_cols].values, feature_cols


def define_feature_set() -> Dict[str, List[str]]:
    """
    Define the complete feature set used for model training.
    
    Returns:
        Dict mapping feature categories to feature names
    """
    features = {
        "origin_features": [
            "altitude_meters",
        ],
        "harvest_features": [
            "harvest_year",
            "crop_age_years",
        ],
        "roast_features": [
            "charge_temp_c",
            "end_temp_c",
            "total_time_min",
            "development_time_sec",
            "development_time_ratio_pct",
            "rate_of_rise_c_per_min",
            "airflow_pct",
            "drum_speed_rpm",
        ],
        "sensory_features": [
            "aroma",
            "flavor",
            "aftertaste",
            "acidity",
            "body",
            "balance",
            "sweetness",
            "uniformity",
            "clean_cup",
            "cupper_points",
        ],
        "green_bean_features": [
            "green_bean_moisture_pct",
            "category_1_defects",
            "category_2_defects",
        ],
        "categorical_encoded": [
            "country",
            "altitude_category",
            "variety",
            "species",
            "bean_color",
            "processing_method",
            "roast_level",
            "brew_method_category",
        ],
    }
    
    return features


def compute_derived_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Compute derived/engineered features from base features.
    
    Args:
        df: DataFrame with base features
        
    Returns:
        DataFrame with added derived features
    """
    df_derived = df.copy()
    
    # Roast-related derived features
    if 'charge_temp_c' in df.columns and 'end_temp_c' in df.columns:
        df_derived['roast_intensity'] = df['charge_temp_c'] - df['end_temp_c']
    
    if 'total_time_min' in df.columns and 'development_time_sec' in df.columns:
        df_derived['drying_time_sec'] = (df['total_time_min'] * 60) - df['development_time_sec']
    
    # Sensory-derived features
    sensory_cols = ['aroma', 'flavor', 'aftertaste', 'acidity', 'body', 'balance', 'sweetness']
    sensory_cols_present = [col for col in sensory_cols if col in df.columns]
    if sensory_cols_present:
        df_derived['sensory_avg'] = df[sensory_cols_present].mean(axis=1)
        df_derived['sensory_std'] = df[sensory_cols_present].std(axis=1, min_count=1)
    
    # Green bean quality score (lower is better)
    if 'category_1_defects' in df.columns and 'category_2_defects' in df.columns:
        df_derived['total_defects'] = df['category_1_defects'] + df['category_2_defects']
    
    print(f"Added {len(df_derived.columns) - len(df.columns)} derived features")
    
    return df_derived


def validate_feature_matrix(
    X: np.ndarray, y: np.ndarray | None = None, feature_names: List[str] | None = None
) -> bool:
    """
    Validate feature matrix for ML readiness.
    
    Args:
        X: Feature matrix (n_samples, n_features)
        y: Target vector (optional)
        feature_names: Feature names (optional, for debugging)
        
    Returns:
        True if valid, False otherwise
    """
    print("Validating feature matrix...")
    
    # Check shape
    if len(X.shape) != 2:
        print(f"✗ Invalid shape: {X.shape} (expected 2D)")
        return False
    
    # Check data types
    if not np.issubdtype(X.dtype, np.number):
        print(f"✗ Invalid dtype: {X.dtype} (expected numeric)")
        return False
    
    # Check for NaNs
    nan_count = np.isnan(X).sum()
    if nan_count > 0:
        print(f"✗ Found {nan_count} NaN values")
        return False
    
    # Check for Inf
    inf_count = np.isinf(X).sum()
    if inf_count > 0:
        print(f"✗ Found {inf_count} Inf values")
        return False
    
    # Check sample count
    n_samples, n_features = X.shape
    print(f"✓ Matrix shape: ({n_samples}, {n_features})")
    
    if y is not None:
        if len(y) != n_samples:
            print(f"✗ Target length {len(y)} doesn't match X samples {n_samples}")
            return False
        print(f"✓ Target shape: ({len(y)},)")
    
    # Feature statistics
    print(f"✓ Feature ranges:")
    print(f"  Min: {X.min(axis=0).min():.3f}")
    print(f"  Max: {X.max(axis=0).max():.3f}")
    print(f"  Mean: {X.mean(axis=0).mean():.3f}")
    print(f"  Std: {X.std(axis=0).mean():.3f}")
    
    return True


def get_feature_importances(
    feature_names: List[str], importances: np.ndarray, top_n: int = 15
) -> pd.DataFrame:
    """
    Create DataFrame of feature importances sorted by importance.
    
    Args:
        feature_names: List of feature names
        importances: Array of importance values
        top_n: Number of top features to return
        
    Returns:
        DataFrame with feature names and importances
    """
    importance_df = pd.DataFrame({
        'feature': feature_names,
        'importance': importances,
    }).sort_values('importance', ascending=False)
    
    return importance_df.head(top_n)
