"""Hyperparameter tuning utilities for ML models."""
import numpy as np
from sklearn.model_selection import GridSearchCV, StratifiedKFold, KFold
from sklearn.metrics import make_scorer, accuracy_score, f1_score, mean_squared_error, r2_score
from typing import Dict, Any, Tuple


def create_stratified_cv_splits(n_splits: int = 5):
    """Create stratified K-Fold splits for classification."""
    return StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=42)


def create_cv_splits(n_splits: int = 5):
    """Create K-Fold splits for regression."""
    return KFold(n_splits=n_splits, shuffle=True, random_state=42)


def tune_quality_classifier(
    model_class,
    X_train: np.ndarray,
    y_train: np.ndarray,
    param_grid: Dict[str, list],
    cv: int = 5,
    n_jobs: int = -1,
) -> Tuple[Any, Dict[str, Any]]:
    """
    Hyperparameter tuning for quality tier classifier.
    
    Args:
        model_class: XGBoost classifier class
        X_train: Training features
        y_train: Training targets (encoded quality tiers)
        param_grid: GridSearchCV parameter grid
        cv: Cross-validation folds
        n_jobs: Number of parallel jobs
        
    Returns:
        Tuple of (best_model, best_params)
    """
    cv_splitter = create_stratified_cv_splits(n_splits=cv)
    
    # Scoring metrics
    scoring = {
        'accuracy': make_scorer(accuracy_score),
        'f1_weighted': make_scorer(f1_score, average='weighted', zero_division=0),
    }
    
    grid_search = GridSearchCV(
        model_class(),
        param_grid,
        cv=cv_splitter,
        scoring=scoring,
        refit='accuracy',  # Optimize for accuracy primarily
        n_jobs=n_jobs,
        verbose=2,
    )
    
    grid_search.fit(X_train, y_train)
    
    print(f"\n✓ Best parameters: {grid_search.best_params_}")
    print(f"✓ Best CV accuracy: {grid_search.best_score_:.4f}")
    
    results = {
        'best_params': grid_search.best_params_,
        'best_score': grid_search.best_score_,
        'cv_results': grid_search.cv_results_,
    }
    
    return grid_search.best_estimator_, results


def tune_points_regressor(
    model_class,
    X_train: np.ndarray,
    y_train: np.ndarray,
    param_grid: Dict[str, list],
    cv: int = 5,
    n_jobs: int = -1,
) -> Tuple[Any, Dict[str, Any]]:
    """
    Hyperparameter tuning for cupper points regressor.
    
    Args:
        model_class: XGBoost regressor class
        X_train: Training features
        y_train: Training targets (points 0-100)
        param_grid: GridSearchCV parameter grid
        cv: Cross-validation folds
        n_jobs: Number of parallel jobs
        
    Returns:
        Tuple of (best_model, best_params)
    """
    cv_splitter = create_cv_splits(n_splits=cv)
    
    # Scoring metrics
    scoring = {
        'r2': make_scorer(r2_score),
        'rmse': make_scorer(lambda y_true, y_pred: -np.sqrt(mean_squared_error(y_true, y_pred))),
    }
    
    grid_search = GridSearchCV(
        model_class(),
        param_grid,
        cv=cv_splitter,
        scoring=scoring,
        refit='r2',  # Optimize for R² primarily
        n_jobs=n_jobs,
        verbose=2,
    )
    
    grid_search.fit(X_train, y_train)
    
    print(f"\n✓ Best parameters: {grid_search.best_params_}")
    print(f"✓ Best CV R²: {grid_search.best_score_:.4f}")
    
    results = {
        'best_params': grid_search.best_params_,
        'best_score': grid_search.best_score_,
        'cv_results': grid_search.cv_results_,
    }
    
    return grid_search.best_estimator_, results
