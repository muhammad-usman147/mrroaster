"""Prepare training data from splits for ML model training.

Orchestrates the complete preprocessing pipeline:
1. Load train.csv from data/splits/
2. Apply preprocessing (missing values, outliers, encoding, scaling)
3. Build feature matrices
4. Prepare targets
5. Save preprocessed datasets and preprocessing artifacts
"""
import pickle
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.preprocessing import LabelEncoder, StandardScaler

# Add project root to path
project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))

from ml.data.config import (
    CATEGORICAL_FEATURES,
    NUMERIC_FEATURES,
    SCALING_METHOD,
)
from ml.data.data_splits import create_stratified_split
from ml.data.feature_engineering import (
    build_feature_matrix,
    compute_derived_features,
    validate_feature_matrix,
)
from ml.data.preprocessor import preprocess_pipeline
from ml.data.target_preparation import (
    prepare_origin_clustering_features,
    prepare_points_targets,
    prepare_pre_roast_features,
    prepare_post_roast_features,
    prepare_quality_targets,
)


def main():
    """Orchestrate full preprocessing pipeline."""
    print("\n" + "=" * 80)
    print("PREPARING TRAINING DATA FOR ML MODELS")
    print("=" * 80)
    
    # Paths
    splits_dir = project_root / "data" / "splits"
    processed_dir = project_root / "data" / "processed"
    train_csv = splits_dir / "train.csv"
    processed_dir.mkdir(parents=True, exist_ok=True)
    
    # =========================================================================
    # 1. LOAD TRAINING DATA
    # =========================================================================
    print("\n[1/7] Loading training data from splits...")
    
    if not train_csv.exists():
        print(f"✗ ERROR: {train_csv} not found.")
        print("   Run scripts/load_dataset.py first to populate database and create splits.")
        sys.exit(1)
    
    df_train = pd.read_csv(train_csv)
    print(f"✓ Loaded {len(df_train)} training records")
    print(f"  Columns: {len(df_train.columns)}")
    
    # =========================================================================
    # 2. APPLY PREPROCESSING PIPELINE
    # =========================================================================
    print("\n[2/7] Applying preprocessing pipeline...")
    print(f"  Strategy: {SCALING_METHOD} scaling, IQR outlier removal")
    
    df_preprocessed, encoders, scaler = preprocess_pipeline(
        df=df_train,
        categorical_cols=CATEGORICAL_FEATURES,
        numeric_cols=NUMERIC_FEATURES,
        scaling_method=SCALING_METHOD,
    )
    print(f"✓ Preprocessing complete. Data shape: {df_preprocessed.shape}")
    
    # =========================================================================
    # 3. COMPUTE DERIVED FEATURES
    # =========================================================================
    print("\n[3/7] Computing derived features...")
    
    df_features = compute_derived_features(df_preprocessed)
    print(f"✓ Feature matrix ready. Shape: {df_features.shape}")
    
    # =========================================================================
    # 4. BUILD FEATURE MATRIX
    # =========================================================================
    print("\n[4/7] Building feature matrix...")
    
    X_train, feature_names = build_feature_matrix(df_features)
    print(f"✓ Feature matrix shape: {X_train.shape}")
    print(f"  {X_train.shape[1]} features")
    
    # =========================================================================
    # 5. PREPARE TARGETS
    # =========================================================================
    print("\n[5/7] Preparing target variables...")
    
    # Quality tier classification target
    y_quality, le_quality = prepare_quality_targets(df_features)
    print(f"✓ Quality tier targets: {y_quality.shape}")
    
    # Cupper points regression target
    y_points = prepare_points_targets(df_features)
    print(f"✓ Cupper points targets: {y_points.shape}")
    
    # Origin clustering features
    X_origin_clustering, origin_names = prepare_origin_clustering_features(df_features)
    print(f"✓ Origin clustering features: {X_origin_clustering.shape}")
    
    # Pre-roast features (for real-time prediction)
    X_pre_roast = prepare_pre_roast_features(df_features)
    print(f"✓ Pre-roast features: {X_pre_roast.shape}")
    
    # Post-roast features (for analysis)
    X_post_roast = prepare_post_roast_features(df_features)
    print(f"✓ Post-roast features: {X_post_roast.shape}")
    
    # =========================================================================
    # 6. VALIDATE FEATURE MATRICES
    # =========================================================================
    print("\n[6/7] Validating feature matrices...")
    
    if not validate_feature_matrix(X_train, y_quality, feature_names):
        print("✗ Validation failed!")
        sys.exit(1)
    print("✓ Feature matrix validation passed")
    
    # =========================================================================
    # 7. SAVE PREPROCESSED DATA & ARTIFACTS
    # =========================================================================
    print("\n[7/7] Saving preprocessed data and artifacts...")
    
    # Save feature matrices
    np.save(processed_dir / "X_train.npy", X_train)
    print(f"✓ X_train.npy ({X_train.nbytes / 1e6:.1f} MB)")
    
    # Save targets
    np.save(processed_dir / "y_train_quality.npy", y_quality)
    np.save(processed_dir / "y_train_points.npy", y_points)
    np.save(processed_dir / "X_train_origin_clustering.npy", X_origin_clustering)
    np.save(processed_dir / "X_train_pre_roast.npy", X_pre_roast)
    np.save(processed_dir / "X_train_post_roast.npy", X_post_roast)
    print(f"✓ Target arrays saved (npy format)")
    
    # Save encoders and scaler
    preprocessing_artifacts = {
        "encoders": encoders,  # Dict[str, LabelEncoder]
        "scaler": scaler,      # StandardScaler or MinMaxScaler
        "feature_names": feature_names,  # List[str]
        "categorical_features": CATEGORICAL_FEATURES,
        "numeric_features": NUMERIC_FEATURES,
        "scaling_method": SCALING_METHOD,
        "quality_tier_encoder": le_quality,  # LabelEncoder for quality_tier
        "origin_names": origin_names,
    }
    
    with open(processed_dir / "preprocessing_artifacts.pkl", "wb") as f:
        pickle.dump(preprocessing_artifacts, f)
    print(f"✓ preprocessing_artifacts.pkl")
    
    # Save feature names for reference
    with open(processed_dir / "feature_names.txt", "w") as f:
        f.write("\n".join(feature_names))
    print(f"✓ feature_names.txt ({len(feature_names)} features)")
    
    # =========================================================================
    # SUMMARY STATISTICS
    # =========================================================================
    print("\n" + "=" * 80)
    print("PREPROCESSING COMPLETE ✓")
    print("=" * 80)
    print(f"\nDataset Summary:")
    print(f"  Training samples: {len(X_train)}")
    print(f"  Features: {X_train.shape[1]}")
    print(f"  Quality tier classes: {le_quality.classes_}")
    print(f"  Cupper points range: [{y_points.min():.1f}, {y_points.max():.1f}]")
    print(f"  Origins for clustering: {len(origin_names)}")
    
    print(f"\nOutputs saved to: {processed_dir}")
    print(f"  X_train.npy")
    print(f"  y_train_quality.npy")
    print(f"  y_train_points.npy")
    print(f"  X_train_origin_clustering.npy")
    print(f"  X_train_pre_roast.npy")
    print(f"  X_train_post_roast.npy")
    print(f"  preprocessing_artifacts.pkl")
    print(f"  feature_names.txt")
    
    print(f"\nReady for Phase 6: Model Training ✓")
    print("=" * 80 + "\n")


if __name__ == "__main__":
    main()
