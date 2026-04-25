"""Train cupper points regression model."""
import numpy as np
from xgboost import XGBRegressor
from sklearn.model_selection import cross_validate, KFold
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
from typing import Tuple, Dict, Any

from ml.training.hyperparameter_tuning import tune_points_regressor


def get_default_points_params() -> Dict[str, Any]:
    """Get default XGBoost regressor parameters."""
    return {
        'objective': 'reg:squarederror',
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


def get_points_param_grid() -> Dict[str, list]:
    """Get hyperparameter grid for tuning."""
    return {
        'max_depth': [5, 6, 7, 8],
        'learning_rate': [0.05, 0.1, 0.2],
        'n_estimators': [100, 200, 300],
        'subsample': [0.7, 0.8, 0.9],
        'colsample_bytree': [0.7, 0.8, 0.9],
    }


def train_points_regressor(
    X_train: np.ndarray,
    y_train: np.ndarray,
    tune_hyperparams: bool = True,
    cv_folds: int = 5,
) -> Tuple[XGBRegressor, Dict[str, Any]]:
    """
    Train cupper points regression model.
    
    Args:
        X_train: Training features
        y_train: Training targets (points 0-100)
        tune_hyperparams: Whether to perform hyperparameter tuning
        cv_folds: Number of CV folds
        
    Returns:
        Tuple of (trained_model, training_results)
    """
    print("\n" + "=" * 80)
    print("TRAINING CUPPER POINTS REGRESSOR")
    print("=" * 80)
    
    print(f"\nDataset:")
    print(f"  Samples: {len(X_train)}")
    print(f"  Features: {X_train.shape[1]}")
    print(f"  Target range: [{y_train.min():.1f}, {y_train.max():.1f}]")
    print(f"  Target mean: {y_train.mean():.1f} (+/- {y_train.std():.1f})")
    
    # =========================================================================
    # Hyperparameter Tuning
    # =========================================================================
    if tune_hyperparams:
        print("\n[1/2] Hyperparameter Tuning...")
        print(f"  CV Folds: {cv_folds}")
        print(f"  Metric: R² (RMSE secondary)")
        
        model, tune_results = tune_points_regressor(
            model_class=XGBRegressor,
            X_train=X_train,
            y_train=y_train,
            param_grid=get_points_param_grid(),
            cv=cv_folds,
            n_jobs=-1,
        )
        best_params = tune_results['best_params']
    else:
        print("\n[1/2] Using default parameters...")
        best_params = get_default_points_params()
        model = XGBRegressor(**best_params)
        tune_results = {'best_params': best_params}
    
    # =========================================================================
    # Cross-Validation Evaluation
    # =========================================================================
    print(f"\n[2/2] Cross-Validation Evaluation ({cv_folds}-fold)...")
    
    cv_splitter = KFold(n_splits=cv_folds, shuffle=True, random_state=42)
    
    scoring = {
        'r2': 'r2',
        'neg_mse': 'neg_mean_squared_error',
        'neg_mae': 'neg_mean_absolute_error',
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
    
    # R² scores
    r2_train = cv_results['train_r2']
    r2_test = cv_results['test_r2']
    print(f"  R²:")
    print(f"    Train: {r2_train.mean():.4f} (+/- {r2_train.std():.4f})")
    print(f"    Test:  {r2_test.mean():.4f} (+/- {r2_test.std():.4f})")
    
    # RMSE (converted from MSE)
    rmse_train = np.sqrt(-cv_results['train_neg_mse'])
    rmse_test = np.sqrt(-cv_results['test_neg_mse'])
    print(f"  RMSE:")
    print(f"    Train: {rmse_train.mean():.4f} (+/- {rmse_train.std():.4f})")
    print(f"    Test:  {rmse_test.mean():.4f} (+/- {rmse_test.std():.4f})")
    
    # MAE
    mae_train = -cv_results['train_neg_mae']
    mae_test = -cv_results['test_neg_mae']
    print(f"  MAE:")
    print(f"    Train: {mae_train.mean():.4f} (+/- {mae_train.std():.4f})")
    print(f"    Test:  {mae_test.mean():.4f} (+/- {mae_test.std():.4f})")
    
    # =========================================================================
    # Final Model Training
    # =========================================================================
    print("\n[3/3] Final Model Training (all data)...")
    
    final_model = XGBRegressor(**best_params)
    final_model.fit(X_train, y_train, verbose=False)
    
    # Training set predictions
    y_pred = final_model.predict(X_train)
    train_r2 = r2_score(y_train, y_pred)
    train_rmse = np.sqrt(mean_squared_error(y_train, y_pred))
    train_mae = mean_absolute_error(y_train, y_pred)
    
    print(f"\nFinal Model Training Metrics:")
    print(f"  R²: {train_r2:.4f}")
    print(f"  RMSE: {train_rmse:.4f}")
    print(f"  MAE: {train_mae:.4f}")
    
    # Residuals analysis
    residuals = y_train - y_pred
    print(f"\nResiduals Analysis:")
    print(f"  Mean: {residuals.mean():.4f}")
    print(f"  Std: {residuals.std():.4f}")
    print(f"  Min: {residuals.min():.4f}")
    print(f"  Max: {residuals.max():.4f}")
    
    # Feature importances
    importances = final_model.feature_importances_
    top_features_idx = np.argsort(importances)[-5:][::-1]
    print("\nTop 5 Feature Importances:")
    for idx in top_features_idx:
        print(f"  Feature {idx}: {importances[idx]:.4f}")
    
    # Compile results
    training_results = {
        'model_type': 'XGBoost Regressor',
        'task': 'Cupper Points Regression',
        'best_params': best_params,
        'cv_results': cv_results,
        'train_r2': float(train_r2),
        'train_rmse': float(train_rmse),
        'train_mae': float(train_mae),
        'feature_importances': importances,
        'residuals': residuals,
    }
    
    print("\n" + "=" * 80)
    print("TRAINING COMPLETE ✓")
    print("=" * 80 + "\n")
    
    return final_model, training_results
