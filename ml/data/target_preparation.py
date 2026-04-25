"""Target variable preparation for different model types."""
import numpy as np
import pandas as pd
from sklearn.preprocessing import LabelEncoder
from typing import Tuple, Dict


def prepare_quality_targets(df: pd.DataFrame) -> Tuple[np.ndarray, LabelEncoder]:
    """
    Prepare quality tier classification targets.
    
    Converts quality_tier strings to numeric labels (0, 1, 2, 3).
    
    Args:
        df: DataFrame with 'quality_tier' column
        
    Returns:
        Tuple of (encoded targets array, LabelEncoder)
    """
    le = LabelEncoder()
    y_quality = le.fit_transform(df['quality_tier'])
    
    print(f"Quality tier classes: {le.classes_}")
    print(f"Class distribution:")
    unique, counts = np.unique(y_quality, return_counts=True)
    for cls_name, cls_idx, count in zip(le.classes_, unique, counts):
        print(f"  {cls_name}: {count} ({100*count/len(y_quality):.1f}%)")
    
    return y_quality, le


def prepare_points_targets(df: pd.DataFrame) -> np.ndarray:
    """
    Prepare cupper points regression targets.
    
    Uses total_cup_points as regression target (0-100 scale).
    
    Args:
        df: DataFrame with 'total_cup_points' column
        
    Returns:
        Target vector for regression
    """
    y_points = df['total_cup_points'].values
    
    print(f"Cupper points target statistics:")
    print(f"  Min: {y_points.min():.2f}")
    print(f"  Max: {y_points.max():.2f}")
    print(f"  Mean: {y_points.mean():.2f}")
    print(f"  Std: {y_points.std():.2f}")
    print(f"  Median: {np.median(y_points):.2f}")
    
    return y_points


def prepare_origin_clustering_features(
    df: pd.DataFrame, sensory_cols: list[str] | None = None
) -> np.ndarray:
    """
    Prepare features for origin clustering (unsupervised learning).
    
    Aggregates sensory scores by origin to discover origin groupings.
    
    Args:
        df: DataFrame
        sensory_cols: List of sensory column names
        
    Returns:
        Feature matrix for clustering
    """
    if sensory_cols is None:
        sensory_cols = [
            'aroma', 'flavor', 'body', 'acidity', 'balance'
        ]
    
    # Group by origin and aggregate sensory features
    origin_groups = df.groupby('country')
    
    agg_features = []
    origin_names = []
    
    for origin, group in origin_groups:
        origin_names.append(origin)
        
        # Aggregate sensory scores
        sensory_means = [
            group[col].mean() if col in group.columns else 0
            for col in sensory_cols
        ]
        
        # Add origin altitude
        altitude = group['altitude_meters'].mean() if 'altitude_meters' in group.columns else 0
        
        # Add roast level distribution (encoded)
        features = sensory_means + [altitude, len(group)]
        agg_features.append(features)
    
    X_clustering = np.array(agg_features)
    
    print(f"Clustering features prepared for {len(origin_names)} origins")
    print(f"  Feature matrix shape: {X_clustering.shape}")
    
    return X_clustering, origin_names


def prepare_pre_roast_features(df: pd.DataFrame) -> np.ndarray:
    """
    Prepare features available BEFORE roasting (for real-time prediction).
    
    Excludes sensory scores which are only available post-roast.
    
    Args:
        df: DataFrame
        
    Returns:
        Feature matrix with only pre-roast features
    """
    pre_roast_cols = [
        'altitude_meters',
        'crop_age_years',
        'green_bean_moisture_pct',
        'category_1_defects',
        'category_2_defects',
        # Encoded categoricals
        'country',
        'variety',
        'species',
        'processing_method',
    ]
    
    available_cols = [col for col in pre_roast_cols if col in df.columns]
    X_pre_roast = df[available_cols].values
    
    print(f"Pre-roast features ({len(available_cols)} columns):")
    print(f"  {available_cols}")
    
    return X_pre_roast


def prepare_post_roast_features(df: pd.DataFrame) -> np.ndarray:
    """
    Prepare features available AFTER roasting (for analysis/feedback).
    
    Includes roast parameters and sensory scores.
    
    Args:
        df: DataFrame
        
    Returns:
        Feature matrix with roast + sensory features
    """
    post_roast_cols = [
        'charge_temp_c',
        'end_temp_c',
        'total_time_min',
        'development_time_sec',
        'development_time_ratio_pct',
        'rate_of_rise_c_per_min',
        'airflow_pct',
        'drum_speed_rpm',
        # Sensory
        'aroma',
        'flavor',
        'aftertaste',
        'acidity',
        'body',
        'balance',
        'sweetness',
        'uniformity',
        'clean_cup',
        'cupper_points',
    ]
    
    available_cols = [col for col in post_roast_cols if col in df.columns]
    X_post_roast = df[available_cols].values
    
    print(f"Post-roast features ({len(available_cols)} columns):")
    print(f"  {available_cols}")
    
    return X_post_roast
