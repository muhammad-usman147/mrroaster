"""Data preprocessing, cleaning, and feature engineering."""
import numpy as np
import pandas as pd
from typing import Dict, Tuple, Any
from sklearn.preprocessing import StandardScaler, MinMaxScaler, LabelEncoder


def handle_missing_values(df: pd.DataFrame, strategy: str = "mean") -> pd.DataFrame:
    """
    Handle missing values in dataset.
    
    Args:
        df: Input DataFrame
        strategy: 'mean', 'median', or 'drop'
        
    Returns:
        DataFrame with missing values handled
    """
    if strategy == "mean":
        numeric_cols = df.select_dtypes(include=[np.number]).columns
        df[numeric_cols] = df[numeric_cols].fillna(df[numeric_cols].mean())
    elif strategy == "median":
        numeric_cols = df.select_dtypes(include=[np.number]).columns
        df[numeric_cols] = df[numeric_cols].fillna(df[numeric_cols].median())
    elif strategy == "drop":
        df = df.dropna()
    
    print(f"Missing values after handling: {df.isna().sum().sum()}")
    return df


def remove_outliers(df: pd.DataFrame, method: str = "iqr", threshold: float = 1.5) -> pd.DataFrame:
    """
    Remove outliers from numeric columns.
    
    Args:
        df: Input DataFrame
        method: 'iqr' (Interquartile Range) or 'zscore'
        threshold: For IQR method: multiplier (1.5 = standard); for z-score: std deviations (3.0 = standard)
        
    Returns:
        DataFrame with outliers removed
    """
    numeric_cols = df.select_dtypes(include=[np.number]).columns
    
    if method == "iqr":
        Q1 = df[numeric_cols].quantile(0.25)
        Q3 = df[numeric_cols].quantile(0.75)
        IQR = Q3 - Q1
        
        # Keep rows where all numeric values are within IQR bounds
        mask = ~((df[numeric_cols] < (Q1 - threshold * IQR)) | 
                 (df[numeric_cols] > (Q3 + threshold * IQR))).any(axis=1)
        
    elif method == "zscore":
        z_scores = np.abs((df[numeric_cols] - df[numeric_cols].mean()) / df[numeric_cols].std())
        mask = (z_scores < threshold).all(axis=1)
    
    original_len = len(df)
    df_cleaned = df[mask].reset_index(drop=True)
    removed = original_len - len(df_cleaned)
    
    print(f"Outliers removed: {removed} records ({100*removed/original_len:.1f}%)")
    return df_cleaned


def encode_categorical(
    df: pd.DataFrame, categorical_cols: list[str], fit_encoders: bool = True
) -> Tuple[pd.DataFrame, Dict[str, LabelEncoder]]:
    """
    Encode categorical variables using LabelEncoder.
    
    Args:
        df: Input DataFrame
        categorical_cols: List of categorical column names
        fit_encoders: If True, fit new encoders; if False, assumes encoders already fit
        
    Returns:
        Tuple of (encoded DataFrame, dict of encoders)
    """
    encoders = {}
    df_encoded = df.copy()
    
    for col in categorical_cols:
        if col not in df.columns:
            print(f"Warning: Column '{col}' not found in DataFrame")
            continue
        
        encoder = LabelEncoder()
        df_encoded[col] = encoder.fit_transform(df[col].astype(str))
        encoders[col] = encoder
        
        print(f"Encoded '{col}': {len(encoder.classes_)} unique values")
    
    return df_encoded, encoders


def scale_numeric_features(
    df: pd.DataFrame, numeric_cols: list[str], method: str = "standard"
) -> Tuple[pd.DataFrame, Any]:
    """
    Scale numeric features.
    
    Args:
        df: Input DataFrame
        numeric_cols: List of numeric column names
        method: 'standard' (StandardScaler) or 'minmax' (MinMaxScaler)
        
    Returns:
        Tuple of (scaled DataFrame, scaler object)
    """
    df_scaled = df.copy()
    
    if method == "standard":
        scaler = StandardScaler()
    elif method == "minmax":
        scaler = MinMaxScaler()
    else:
        raise ValueError(f"Unknown scaling method: {method}")
    
    # Select only columns that exist
    cols_to_scale = [col for col in numeric_cols if col in df.columns]
    df_scaled[cols_to_scale] = scaler.fit_transform(df[cols_to_scale])
    
    print(f"Scaled {len(cols_to_scale)} numeric features using {method} scaler")
    
    return df_scaled, scaler


def preprocess_pipeline(
    df: pd.DataFrame,
    categorical_cols: list[str],
    numeric_cols: list[str],
    scaling_method: str = "standard",
) -> Tuple[pd.DataFrame, Dict[str, LabelEncoder], Any]:
    """
    Complete preprocessing pipeline: clean → encode → scale.
    
    Args:
        df: Input DataFrame
        categorical_cols: Categorical column names
        numeric_cols: Numeric column names
        scaling_method: Scaling method ('standard' or 'minmax')
        
    Returns:
        Tuple of (preprocessed DataFrame, categorical encoders, numeric scaler)
    """
    print("Starting preprocessing pipeline...")
    
    # 1. Handle missing values
    df = handle_missing_values(df, strategy="median")
    
    # 2. Remove outliers
    df = remove_outliers(df, method="iqr", threshold=1.5)
    
    # 3. Encode categorical
    df, encoders = encode_categorical(df, categorical_cols)
    
    # 4. Scale numeric
    df, scaler = scale_numeric_features(df, numeric_cols, method=scaling_method)
    
    print("✓ Preprocessing complete")
    
    return df, encoders, scaler
