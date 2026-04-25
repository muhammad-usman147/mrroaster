"""Train quality tier classifier model."""
import numpy as np
from xgboost import XGBClassifier
from sklearn.model_selection import cross_validate, StratifiedKFold
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    classification_report,
)
from typing import Tuple, Dict, Any

from ml.training.hyperparameter_tuning import tune_quality_classifier


def get_default_quality_params() -> Dict[str, Any]:
    """Get default XGBoost classifier parameters."""
    return {
        'objective': 'multi:softmax',
        'num_class': 4,
        'max_depth': 6,
        'learning_rate': 0.1,
        'n_estimators': 100,
        'subsample': 0.8,
        'colsample_bytree': 0.8,
        'gamma': 1.0,
        'min_child_weight': 1,
        'random_state': 42,
        'n_jobs': -1,
        'verbosity': 0,
    }


def get_quality_param_grid() -> Dict[str, list]:
    """Get hyperparameter grid for tuning."""
    return {
        'max_depth': [5, 6, 7, 8],
        'learning_rate': [0.05, 0.1, 0.2],
        'n_estimators': [100, 200, 300],
        'subsample': [0.7, 0.8, 0.9],
        'colsample_bytree': [0.7, 0.8, 0.9],
    }


def train_quality_classifier(
    X_train: np.ndarray,
    y_train: np.ndarray,
    tune_hyperparams: bool = True,
    cv_folds: int = 5,
) -> Tuple[XGBClassifier, Dict[str, Any]]:
    """
    Train quality tier classifier.
    
    Args:
        X_train: Training features
        y_train: Training targets (encoded 0-3)
        tune_hyperparams: Whether to perform hyperparameter tuning
        cv_folds: Number of CV folds
        
    Returns:
        Tuple of (trained_model, training_results)
    """
    print("\n" + "=" * 80)
    print("TRAINING QUALITY TIER CLASSIFIER")
    print("=" * 80)
    
    print(f"\nDataset:")
    print(f"  Samples: {len(X_train)}")
    print(f"  Features: {X_train.shape[1]}")
    print(f"  Classes: {len(np.unique(y_train))}")
    
    # =========================================================================
    # Hyperparameter Tuning
    # =========================================================================
    if tune_hyperparams:
        print("\n[1/2] Hyperparameter Tuning...")
        print(f"  CV Folds: {cv_folds}")
        print(f"  Metric: Accuracy (F1-weighted secondary)")
        
        model, tune_results = tune_quality_classifier(
            model_class=XGBClassifier,
            X_train=X_train,
            y_train=y_train,
            param_grid=get_quality_param_grid(),
            cv=cv_folds,
            n_jobs=-1,
        )
        best_params = tune_results['best_params']
    else:
        print("\n[1/2] Using default parameters...")
        best_params = get_default_quality_params()
        model = XGBClassifier(**best_params)
        tune_results = {'best_params': best_params}
    
    # =========================================================================
    # Cross-Validation Evaluation
    # =========================================================================
    print(f"\n[2/2] Cross-Validation Evaluation ({cv_folds}-fold)...")
    
    cv_splitter = StratifiedKFold(n_splits=cv_folds, shuffle=True, random_state=42)
    
    scoring = {
        'accuracy': 'accuracy',
        'precision_weighted': 'precision_weighted',
        'recall_weighted': 'recall_weighted',
        'f1_weighted': 'f1_weighted',
    }
    
    cv_results = cross_validate(
        model,
        X_train,
        y_train,
        cv=cv_splitter,
        scoring=scoring,
        return_train_score=True,
    )
    
    # Print results
    print("\nCross-Validation Results:")
    for metric in scoring.keys():
        test_scores = cv_results[f'test_{metric}']
        train_scores = cv_results[f'train_{metric}']
        print(f"  {metric}:")
        print(f"    Train: {train_scores.mean():.4f} (+/- {train_scores.std():.4f})")
        print(f"    Test:  {test_scores.mean():.4f} (+/- {test_scores.std():.4f})")
    
    # =========================================================================
    # Final Model Training
    # =========================================================================
    print("\n[3/3] Final Model Training (all data)...")
    
    final_model = XGBClassifier(**best_params)
    final_model.fit(X_train, y_train, verbose=False)
    
    # Training set predictions
    y_pred = final_model.predict(X_train)
    train_accuracy = accuracy_score(y_train, y_pred)
    
    print(f"\nFinal Model Training Accuracy: {train_accuracy:.4f}")
    
    # Confusion matrix
    cm = confusion_matrix(y_train, y_pred)
    print("\nConfusion Matrix:")
    print(cm)
    
    # Classification report
    print("\nClassification Report:")
    print(classification_report(y_train, y_pred, zero_division=0))
    
    # Feature importances
    importances = final_model.feature_importances_
    top_features_idx = np.argsort(importances)[-5:][::-1]
    print("\nTop 5 Feature Importances:")
    for idx in top_features_idx:
        print(f"  Feature {idx}: {importances[idx]:.4f}")
    
    # Compile results
    training_results = {
        'model_type': 'XGBoost Classifier',
        'task': 'Quality Tier Classification',
        'best_params': best_params,
        'cv_results': cv_results,
        'train_accuracy': float(train_accuracy),
        'feature_importances': importances,
        'confusion_matrix': cm,
    }
    
    print("\n" + "=" * 80)
    print("TRAINING COMPLETE ✓")
    print("=" * 80 + "\n")
    
    return final_model, training_results
