"""Orchestrate training of all ML models."""
import pickle
import sys
from pathlib import Path
from datetime import datetime

import numpy as np
import joblib

# Add project root to path
project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))

from ml.training.train_quality import train_quality_classifier
from ml.training.train_points import train_points_regressor
from ml.training.train_origin_clustering import train_origin_clustering
from ml.training.evaluate import (
    generate_evaluation_report,
    save_model_metrics,
)
from ml.data.config import (
    QUALITY_MODEL_ID,
    POINTS_MODEL_ID,
    CLUSTERING_MODEL_ID,
)


def load_training_data():
    """Load preprocessed training data."""
    processed_dir = project_root / "data" / "processed"
    
    print("Loading preprocessed training data...")
    
    # Load feature matrix and targets
    X_train = np.load(processed_dir / "X_train.npy")
    y_quality = np.load(processed_dir / "y_train_quality.npy")
    y_points = np.load(processed_dir / "y_train_points.npy")
    X_origin_clustering = np.load(processed_dir / "X_train_origin_clustering.npy")
    
    # Load preprocessing artifacts
    with open(processed_dir / "preprocessing_artifacts.pkl", "rb") as f:
        artifacts = pickle.load(f)
    
    print(f"✓ Loaded X_train: {X_train.shape}")
    print(f"✓ Loaded y_quality: {y_quality.shape}")
    print(f"✓ Loaded y_points: {y_points.shape}")
    print(f"✓ Loaded X_origin_clustering: {X_origin_clustering.shape}")
    
    return X_train, y_quality, y_points, X_origin_clustering, artifacts


def save_model(model, model_id: str, output_dir: Path):
    """Save trained model to disk."""
    output_dir.mkdir(parents=True, exist_ok=True)
    model_path = output_dir / f"{model_id}.pkl"
    joblib.dump(model, model_path)
    print(f"✓ Model saved: {model_path}")
    return model_path


def create_model_registry(
    models_info: dict,
    output_path: Path,
):
    """
    Create model registry with metadata.
    
    Args:
        models_info: Dict with model metadata
        output_path: Path to save registry JSON
    """
    import json
    
    output_path.parent.mkdir(parents=True, exist_ok=True)
    
    # Convert numpy types for JSON serialization
    def convert_to_serializable(obj):
        if isinstance(obj, np.ndarray):
            return obj.tolist()
        elif isinstance(obj, (np.integer, np.floating)):
            return float(obj)
        elif isinstance(obj, dict):
            return {k: convert_to_serializable(v) for k, v in obj.items()}
        elif isinstance(obj, list):
            return [convert_to_serializable(item) for item in obj]
        return obj
    
    registry_data = {
        'created_at': datetime.now().isoformat(),
        'models': {
            model_id: convert_to_serializable(info)
            for model_id, info in models_info.items()
        }
    }
    
    with open(output_path, 'w') as f:
        json.dump(registry_data, f, indent=2)
    
    print(f"✓ Model registry saved: {output_path}")


def main():
    """Main training orchestration."""
    print("\n" + "=" * 80)
    print("MR ROASTER ML PIPELINE — PHASE 6: MODEL TRAINING")
    print("=" * 80)
    
    # =========================================================================
    # Setup
    # =========================================================================
    models_dir = project_root / "ml" / "models"
    reports_dir = project_root / "reports"
    
    print(f"\nOutput directories:")
    print(f"  Models: {models_dir}")
    print(f"  Reports: {reports_dir}")
    
    # =========================================================================
    # Load Data
    # =========================================================================
    print("\n[0/3] Loading training data...")
    X_train, y_quality, y_points, X_origin_clustering, artifacts = load_training_data()
    origin_names = artifacts.get('origin_names', [])
    
    models_info = {}
    
    # =========================================================================
    # Train Quality Classifier
    # =========================================================================
    print("\n" + "=" * 80)
    print("MODEL 1/3: QUALITY TIER CLASSIFIER")
    print("=" * 80)
    
    quality_model, quality_results = train_quality_classifier(
        X_train=X_train,
        y_train=y_quality,
        tune_hyperparams=True,
        cv_folds=5,
    )
    
    quality_path = save_model(quality_model, QUALITY_MODEL_ID, models_dir)
    
    models_info[QUALITY_MODEL_ID] = {
        'model_type': 'XGBoost Classifier',
        'task': 'Quality Tier Classification',
        'file_path': str(quality_path),
        'best_params': quality_results['best_params'],
        'train_accuracy': quality_results['train_accuracy'],
        'version': '1.0',
        'trained_at': datetime.now().isoformat(),
    }
    
    # Generate report
    quality_report = generate_evaluation_report(
        model_id=QUALITY_MODEL_ID,
        model_type=quality_results['model_type'],
        task=quality_results['task'],
        metrics={'accuracy': quality_results['train_accuracy']},
        best_params=quality_results['best_params'],
    )
    
    report_path = reports_dir / f"{QUALITY_MODEL_ID}_evaluation.md"
    report_path.parent.mkdir(parents=True, exist_ok=True)
    with open(report_path, 'w') as f:
        f.write(quality_report)
    print(f"✓ Report saved: {report_path}")
    
    # =========================================================================
    # Train Points Regressor
    # =========================================================================
    print("\n" + "=" * 80)
    print("MODEL 2/3: CUPPER POINTS REGRESSOR")
    print("=" * 80)
    
    points_model, points_results = train_points_regressor(
        X_train=X_train,
        y_train=y_points,
        tune_hyperparams=True,
        cv_folds=5,
    )
    
    points_path = save_model(points_model, POINTS_MODEL_ID, models_dir)
    
    models_info[POINTS_MODEL_ID] = {
        'model_type': 'XGBoost Regressor',
        'task': 'Cupper Points Regression',
        'file_path': str(points_path),
        'best_params': points_results['best_params'],
        'train_r2': points_results['train_r2'],
        'train_rmse': points_results['train_rmse'],
        'train_mae': points_results['train_mae'],
        'version': '1.0',
        'trained_at': datetime.now().isoformat(),
    }
    
    # Generate report
    points_report = generate_evaluation_report(
        model_id=POINTS_MODEL_ID,
        model_type=points_results['model_type'],
        task=points_results['task'],
        metrics={
            'r2_score': points_results['train_r2'],
            'rmse': points_results['train_rmse'],
            'mae': points_results['train_mae'],
        },
        best_params=points_results['best_params'],
    )
    
    report_path = reports_dir / f"{POINTS_MODEL_ID}_evaluation.md"
    with open(report_path, 'w') as f:
        f.write(points_report)
    print(f"✓ Report saved: {report_path}")
    
    # =========================================================================
    # Train Origin Clustering
    # =========================================================================
    print("\n" + "=" * 80)
    print("MODEL 3/3: ORIGIN CLUSTERING")
    print("=" * 80)
    
    clustering_model, clustering_results = train_origin_clustering(
        X_origin=X_origin_clustering,
        origin_names=origin_names,
        n_components=3,
        max_clusters=10,
    )
    
    clustering_path = save_model(clustering_model, CLUSTERING_MODEL_ID, models_dir)
    
    models_info[CLUSTERING_MODEL_ID] = {
        'model_type': 'K-Means Clustering',
        'task': 'Origin Grouping',
        'file_path': str(clustering_path),
        'n_clusters': int(clustering_results['n_clusters']),
        'silhouette_score': clustering_results['silhouette_score'],
        'davies_bouldin_score': clustering_results['davies_bouldin_score'],
        'version': '1.0',
        'trained_at': datetime.now().isoformat(),
    }
    
    # Generate report
    clustering_report = generate_evaluation_report(
        model_id=CLUSTERING_MODEL_ID,
        model_type=clustering_results['model_type'],
        task=clustering_results['task'],
        metrics={
            'silhouette_score': clustering_results['silhouette_score'],
            'davies_bouldin_score': clustering_results['davies_bouldin_score'],
        },
        best_params={'n_clusters': clustering_results['n_clusters']},
    )
    
    report_path = reports_dir / f"{CLUSTERING_MODEL_ID}_evaluation.md"
    with open(report_path, 'w') as f:
        f.write(clustering_report)
    print(f"✓ Report saved: {report_path}")
    
    # =========================================================================
    # Save Model Registry
    # =========================================================================
    print("\n[3/3] Creating model registry...")
    registry_path = models_dir / "registry.json"
    create_model_registry(models_info, registry_path)
    
    # =========================================================================
    # Summary
    # =========================================================================
    print("\n" + "=" * 80)
    print("PHASE 6 COMPLETE ✅")
    print("=" * 80)
    
    print("\nModels trained and saved:")
    print(f"  1. {QUALITY_MODEL_ID} — Quality Tier Classifier")
    print(f"     Accuracy: {quality_results['train_accuracy']:.4f}")
    print(f"  2. {POINTS_MODEL_ID} — Cupper Points Regressor")
    print(f"     R²: {points_results['train_r2']:.4f}, RMSE: {points_results['train_rmse']:.4f}")
    print(f"  3. {CLUSTERING_MODEL_ID} — Origin Clustering (k={clustering_results['n_clusters']})")
    print(f"     Silhouette: {clustering_results['silhouette_score']:.4f}")
    
    print(f"\nFiles saved:")
    print(f"  Models: {models_dir}/")
    print(f"  Reports: {reports_dir}/")
    print(f"  Registry: {registry_path}")
    
    print(f"\nNext: Phase 7 - Model Evaluation & Phase 8 - Inference Integration")
    print("=" * 80 + "\n")


if __name__ == "__main__":
    main()
