"""Orchestrate comprehensive model evaluation and reporting."""
import pickle
import sys
import json
from pathlib import Path
from datetime import datetime

import numpy as np
import joblib

# Add project root to path
project_root = Path(__file__).parent.parent.parent
sys.path.insert(0, str(project_root))

from ml.training.advanced_evaluation import (
    ClassifierEvaluator,
    RegressorEvaluator,
    analyze_feature_importance,
    check_model_stability,
)
from ml.training.generate_reports import (
    generate_quality_report,
    generate_points_report,
    generate_clustering_report,
    generate_summary_report,
)
from ml.data.config import (
    QUALITY_MODEL_ID,
    POINTS_MODEL_ID,
    CLUSTERING_MODEL_ID,
)


def load_test_data():
    """Load test split data."""
    splits_dir = project_root / "data" / "splits"
    test_csv = splits_dir / "test.csv"
    
    if not test_csv.exists():
        print(f"ERROR: {test_csv} not found")
        print("Run scripts/load_dataset.py to create data splits")
        sys.exit(1)
    
    import pandas as pd
    df_test = pd.read_csv(test_csv)
    
    # Replicate preprocessing from training
    processed_dir = project_root / "data" / "processed"
    with open(processed_dir / "preprocessing_artifacts.pkl", "rb") as f:
        artifacts = pickle.load(f)
    
    # For now, use raw test data - in production would apply same preprocessing
    print(f"✓ Loaded test data: {df_test.shape}")
    
    return df_test, artifacts


def main():
    """Main evaluation orchestration."""
    print("\n" + "=" * 80)
    print("MR ROASTER ML PIPELINE — PHASE 7: MODEL EVALUATION & REPORTS")
    print("=" * 80)
    
    # =========================================================================
    # Setup
    # =========================================================================
    models_dir = project_root / "ml" / "models"
    reports_dir = project_root / "reports"
    
    print(f"\nInput/Output directories:")
    print(f"  Models: {models_dir}")
    print(f"  Reports: {reports_dir}")
    
    # =========================================================================
    # Load Models
    # =========================================================================
    print("\n[0/3] Loading trained models...")
    
    try:
        quality_model = joblib.load(models_dir / f"{QUALITY_MODEL_ID}.pkl")
        points_model = joblib.load(models_dir / f"{POINTS_MODEL_ID}.pkl")
        clustering_model = joblib.load(models_dir / f"{CLUSTERING_MODEL_ID}.pkl")
        
        print(f"✓ Loaded {QUALITY_MODEL_ID}")
        print(f"✓ Loaded {POINTS_MODEL_ID}")
        print(f"✓ Loaded {CLUSTERING_MODEL_ID}")
    except FileNotFoundError as e:
        print(f"ERROR: Model file not found: {e}")
        print("Run scripts/train_all_models.py first")
        sys.exit(1)
    
    # Load model registry
    with open(models_dir / "registry.json", "r") as f:
        registry = json.load(f)
    
    # Load test data
    df_test, artifacts = load_test_data()
    feature_names = artifacts.get('feature_names', [])
    le_quality = artifacts.get('quality_tier_encoder')
    
    # Prepare test features and targets
    from ml.data.preprocessor import preprocess_pipeline
    from ml.data.feature_engineering import build_feature_matrix, compute_derived_features
    from ml.data.target_preparation import prepare_quality_targets, prepare_points_targets
    
    print("\n[1/3] Preparing test data...")
    
    # Preprocess test data (apply same transformations as training)
    X_test_preprocessed, _, _ = preprocess_pipeline(
        df=df_test,
        categorical_cols=artifacts['categorical_features'],
        numeric_cols=artifacts['numeric_features'],
        scaling_method=artifacts['scaling_method'],
    )
    
    # Feature engineering
    X_test_features = compute_derived_features(X_test_preprocessed)
    X_test, _ = build_feature_matrix(X_test_features)
    
    # Targets
    y_test_quality, _ = prepare_quality_targets(X_test_features)
    y_test_points = prepare_points_targets(X_test_features)
    
    print(f"✓ Test data ready: X_test {X_test.shape}, y_quality {y_test_quality.shape}, y_points {y_test_points.shape}")
    
    # =========================================================================
    # Evaluate Quality Classifier
    # =========================================================================
    print("\n[2/3] Evaluating Quality Tier Classifier...")
    
    quality_evaluator = ClassifierEvaluator(
        quality_model,
        X_test,
        y_test_quality,
        class_names=le_quality.classes_ if le_quality else None,
    )
    
    quality_metrics = quality_evaluator.get_metrics()
    quality_warnings = quality_evaluator.get_diagnostic_warnings()
    quality_importances = analyze_feature_importance(quality_model, feature_names, top_n=15)
    quality_stability = check_model_stability(quality_model, X_test, y_test_quality, cv=5)
    
    print(f"✓ Accuracy: {quality_metrics['overall']['accuracy']:.2%}")
    print(f"✓ F1 (weighted): {quality_metrics['overall']['f1_weighted']:.4f}")
    if quality_warnings:
        print(f"⚠️  {len(quality_warnings)} diagnostic warning(s)")
    
    # =========================================================================
    # Evaluate Points Regressor
    # =========================================================================
    print("\n[2/3] Evaluating Cupper Points Regressor...")
    
    points_evaluator = RegressorEvaluator(points_model, X_test, y_test_points)
    points_metrics = points_evaluator.get_metrics()
    points_warnings = points_evaluator.get_diagnostic_warnings()
    points_importances = analyze_feature_importance(points_model, feature_names, top_n=15)
    points_stability = check_model_stability(points_model, X_test, y_test_points, cv=5)
    
    print(f"✓ R² Score: {points_metrics['r2_score']:.4f}")
    print(f"✓ RMSE: {points_metrics['rmse']:.2f}")
    if points_warnings:
        print(f"⚠️  {len(points_warnings)} diagnostic warning(s)")
    
    # =========================================================================
    # Generate Reports
    # =========================================================================
    print("\n[3/3] Generating detailed evaluation reports...")
    
    quality_report_path = generate_quality_report(
        model_id=QUALITY_MODEL_ID,
        metrics=quality_metrics,
        best_params=registry['models'][QUALITY_MODEL_ID]['best_params'],
        feature_importances=quality_importances,
        cv_results=quality_stability,
        warnings=quality_warnings,
        output_dir=reports_dir,
    )
    print(f"✓ Quality report: {quality_report_path.name}")
    
    points_report_path = generate_points_report(
        model_id=POINTS_MODEL_ID,
        metrics=points_metrics,
        best_params=registry['models'][POINTS_MODEL_ID]['best_params'],
        feature_importances=points_importances,
        cv_results=points_stability,
        warnings=points_warnings,
        output_dir=reports_dir,
    )
    print(f"✓ Points report: {points_report_path.name}")
    
    clustering_report_path = generate_clustering_report(
        model_id=CLUSTERING_MODEL_ID,
        metrics={
            'n_clusters': registry['models'][CLUSTERING_MODEL_ID]['n_clusters'],
            'silhouette_score': registry['models'][CLUSTERING_MODEL_ID]['silhouette_score'],
            'davies_bouldin_score': registry['models'][CLUSTERING_MODEL_ID]['davies_bouldin_score'],
        },
        cluster_profiles={},
        output_dir=reports_dir,
    )
    print(f"✓ Clustering report: {clustering_report_path.name}")
    
    # =========================================================================
    # Generate Summary Report
    # =========================================================================
    summary_report_path = generate_summary_report(
        all_metrics={
            'quality_accuracy': f"{quality_metrics['overall']['accuracy']:.2%}",
            'points_r2': f"{points_metrics['r2_score']:.4f}",
            'clustering_silhouette': f"{registry['models'][CLUSTERING_MODEL_ID]['silhouette_score']:.4f}",
        },
        all_warnings={
            'quality': quality_warnings,
            'points': points_warnings,
            'clustering': [],
        },
        output_dir=reports_dir,
    )
    print(f"✓ Summary report: {summary_report_path.name}")
    
    # =========================================================================
    # Save Evaluation Metrics to JSON
    # =========================================================================
    print("\nSaving evaluation metrics...")
    
    eval_metrics = {
        'evaluation_date': datetime.now().isoformat(),
        'test_set_size': len(X_test),
        'models': {
            QUALITY_MODEL_ID: {
                'accuracy': float(quality_metrics['overall']['accuracy']),
                'f1_weighted': float(quality_metrics['overall']['f1_weighted']),
                'per_class_metrics': quality_metrics['per_class'],
                'stability_cv_mean': quality_stability['metrics']['accuracy']['mean'],
                'stability_cv_std': quality_stability['metrics']['accuracy']['std'],
            },
            POINTS_MODEL_ID: {
                'r2_score': float(points_metrics['r2_score']),
                'rmse': float(points_metrics['rmse']),
                'mae': float(points_metrics['mae']),
                'stability_cv_mean': points_stability['metrics']['r2']['mean'],
                'stability_cv_std': points_stability['metrics']['r2']['std'],
            },
            CLUSTERING_MODEL_ID: {
                'silhouette_score': registry['models'][CLUSTERING_MODEL_ID]['silhouette_score'],
                'davies_bouldin_score': registry['models'][CLUSTERING_MODEL_ID]['davies_bouldin_score'],
            },
        },
    }
    
    metrics_path = reports_dir / "evaluation_metrics.json"
    with open(metrics_path, 'w') as f:
        json.dump(eval_metrics, f, indent=2)
    print(f"✓ Metrics saved: {metrics_path.name}")
    
    # =========================================================================
    # Summary
    # =========================================================================
    print("\n" + "=" * 80)
    print("PHASE 7 COMPLETE ✅")
    print("=" * 80)
    
    print("\nEvaluation Results:")
    print(f"  1. Quality Classifier: Accuracy {quality_metrics['overall']['accuracy']:.2%}")
    print(f"  2. Points Regressor: R² {points_metrics['r2_score']:.4f}, RMSE {points_metrics['rmse']:.2f}")
    print(f"  3. Origin Clustering: Silhouette {registry['models'][CLUSTERING_MODEL_ID]['silhouette_score']:.4f}")
    
    print(f"\nReports generated:")
    print(f"  {quality_report_path.name}")
    print(f"  {points_report_path.name}")
    print(f"  {clustering_report_path.name}")
    print(f"  {summary_report_path.name}")
    print(f"  {metrics_path.name}")
    
    production_ready = (
        quality_metrics['overall']['accuracy'] >= 0.75
        and points_metrics['r2_score'] >= 0.60
        and registry['models'][CLUSTERING_MODEL_ID]['silhouette_score'] >= 0.30
    )
    
    print(f"\n{'✅ ALL MODELS READY FOR PRODUCTION' if production_ready else '⚠️ REVIEW NEEDED BEFORE PRODUCTION'}")
    
    print(f"\nNext: Phase 8 - Inference Layer & API Integration")
    print("=" * 80 + "\n")


if __name__ == "__main__":
    main()
