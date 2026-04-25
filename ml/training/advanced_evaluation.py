"""Advanced model evaluation and analysis utilities."""
import numpy as np
import json
from pathlib import Path
from sklearn.metrics import (
    accuracy_score,
    precision_recall_curve,
    roc_curve,
    auc,
    confusion_matrix,
    classification_report,
    mean_squared_error,
    mean_absolute_error,
    r2_score,
    median_absolute_error,
)
from sklearn.model_selection import cross_val_predict
import warnings
warnings.filterwarnings('ignore')


class ClassifierEvaluator:
    """Advanced classification model evaluator."""
    
    def __init__(self, model, X_test, y_test, class_names=None):
        self.model = model
        self.X_test = X_test
        self.y_test = y_test
        self.class_names = class_names or [f"Class {i}" for i in range(len(np.unique(y_test)))]
        self.y_pred = model.predict(X_test)
        self.y_pred_proba = model.predict_proba(X_test) if hasattr(model, 'predict_proba') else None
    
    def get_metrics(self):
        """Compute comprehensive classification metrics."""
        cm = confusion_matrix(self.y_test, self.y_pred)
        
        # Per-class metrics
        report = classification_report(
            self.y_test,
            self.y_pred,
            output_dict=True,
            zero_division=0,
        )
        
        # Overall metrics
        accuracy = accuracy_score(self.y_test, self.y_pred)
        
        # Identify problematic classes
        per_class_recall = report['weighted avg']['recall']
        
        metrics = {
            'overall': {
                'accuracy': float(accuracy),
                'precision_weighted': float(report['weighted avg']['precision']),
                'recall_weighted': float(report['weighted avg']['recall']),
                'f1_weighted': float(report['weighted avg']['f1-score']),
            },
            'per_class': {},
            'confusion_matrix': cm.tolist(),
        }
        
        # Per-class breakdown
        for i, class_name in enumerate(self.class_names):
            if str(i) in report:
                metrics['per_class'][class_name] = {
                    'precision': float(report[str(i)]['precision']),
                    'recall': float(report[str(i)]['recall']),
                    'f1_score': float(report[str(i)]['f1-score']),
                    'support': int(report[str(i)]['support']),
                }
        
        return metrics
    
    def get_diagnostic_warnings(self):
        """Identify potential model issues."""
        warnings_list = []
        
        # Check for overfitting (would need train metrics)
        # Check for class imbalance
        unique, counts = np.unique(self.y_test, return_counts=True)
        min_class_count = counts.min()
        max_class_count = counts.max()
        imbalance_ratio = max_class_count / min_class_count
        
        if imbalance_ratio > 3:
            warnings_list.append(
                f"⚠️  Severe class imbalance detected (ratio: {imbalance_ratio:.1f}:1). "
                "Consider using stratified evaluation or class weights."
            )
        elif imbalance_ratio > 2:
            warnings_list.append(
                f"⚠️  Class imbalance detected (ratio: {imbalance_ratio:.1f}:1). "
                "Monitor minority class performance."
            )
        
        # Check for low recall on minority classes
        metrics = self.get_metrics()
        for class_name, class_metrics in metrics['per_class'].items():
            if class_metrics['recall'] < 0.60:
                warnings_list.append(
                    f"⚠️  Low recall for '{class_name}' ({class_metrics['recall']:.2%}). "
                    "Model may miss instances of this class."
                )
        
        # Check overall accuracy
        if metrics['overall']['accuracy'] < 0.70:
            warnings_list.append(
                f"⚠️  Model accuracy below 70% ({metrics['overall']['accuracy']:.2%}). "
                "Consider reviewing feature engineering or model complexity."
            )
        
        return warnings_list


class RegressorEvaluator:
    """Advanced regression model evaluator."""
    
    def __init__(self, model, X_test, y_test):
        self.model = model
        self.X_test = X_test
        self.y_test = y_test
        self.y_pred = model.predict(X_test)
        self.residuals = y_test - self.y_pred
    
    def get_metrics(self):
        """Compute comprehensive regression metrics."""
        mse = mean_squared_error(self.y_test, self.y_pred)
        rmse = np.sqrt(mse)
        mae = mean_absolute_error(self.y_test, self.y_pred)
        median_ae = median_absolute_error(self.y_test, self.y_pred)
        r2 = r2_score(self.y_test, self.y_pred)
        
        # MAPE
        mape = np.mean(np.abs((self.y_test - self.y_pred) / (np.abs(self.y_test) + 1e-8))) * 100
        
        # Residual statistics
        residual_mean = self.residuals.mean()
        residual_std = self.residuals.std()
        
        metrics = {
            'r2_score': float(r2),
            'rmse': float(rmse),
            'mae': float(mae),
            'median_ae': float(median_ae),
            'mape': float(mape),
            'residuals': {
                'mean': float(residual_mean),
                'std': float(residual_std),
                'min': float(self.residuals.min()),
                'max': float(self.residuals.max()),
                'median': float(np.median(self.residuals)),
            },
        }
        
        return metrics
    
    def get_diagnostic_warnings(self):
        """Identify potential model issues."""
        warnings_list = []
        
        metrics = self.get_metrics()
        
        # Check for low R²
        if metrics['r2_score'] < 0.50:
            warnings_list.append(
                f"⚠️  Low R² score ({metrics['r2_score']:.3f}). "
                "Model explains less than 50% of variance."
            )
        
        # Check for high MAPE
        if metrics['mape'] > 15:
            warnings_list.append(
                f"⚠️  High MAPE ({metrics['mape']:.1f}%). "
                "Average prediction error is significant relative to target values."
            )
        
        # Check for biased residuals (mean should be ~0)
        if abs(metrics['residuals']['mean']) > metrics['residuals']['std'] * 0.5:
            warnings_list.append(
                f"⚠️  Biased residuals (mean: {metrics['residuals']['mean']:.3f}). "
                "Model may be systematically over/underpredicting."
            )
        
        # Check for high residual variance
        if metrics['residuals']['std'] > 10:  # For 0-100 scale
            warnings_list.append(
                f"⚠️  High residual variance (std: {metrics['residuals']['std']:.2f}). "
                "Predictions are scattered around actual values."
            )
        
        return warnings_list


def analyze_feature_importance(model, feature_names, top_n=15):
    """Analyze and rank feature importances."""
    if hasattr(model, 'feature_importances_'):
        importances = model.feature_importances_
    elif hasattr(model, 'coef_'):
        importances = np.abs(model.coef_).ravel()
    else:
        return None
    
    # Sort by importance
    indices = np.argsort(importances)[::-1]
    
    importance_data = []
    for i in range(min(top_n, len(indices))):
        idx = indices[i]
        importance_data.append({
            'feature': feature_names[idx] if idx < len(feature_names) else f"Feature {idx}",
            'importance': float(importances[idx]),
            'rank': i + 1,
        })
    
    return importance_data


def check_model_stability(model, X_data, y_data, cv=5):
    """Check model performance across CV folds for stability."""
    from sklearn.model_selection import cross_validate, StratifiedKFold, KFold
    
    # Determine if classification or regression
    is_classification = len(np.unique(y_data)) < 20  # Heuristic
    
    cv_splitter = StratifiedKFold(n_splits=cv, shuffle=True, random_state=42) if is_classification else KFold(n_splits=cv, shuffle=True, random_state=42)
    
    if is_classification:
        scoring = {'accuracy': 'accuracy', 'f1_weighted': 'f1_weighted'}
    else:
        scoring = {'r2': 'r2', 'rmse': lambda y_true, y_pred: -np.sqrt(mean_squared_error(y_true, y_pred))}
    
    cv_results = cross_validate(model, X_data, y_data, cv=cv_splitter, scoring=scoring)
    
    stability = {
        'cv_folds': cv,
        'metrics': {}
    }
    
    for metric, scores in cv_results.items():
        if metric.startswith('test_'):
            metric_name = metric.replace('test_', '')
            scores_values = scores if metric_name != 'rmse' else -scores  # Convert back from negative
            stability['metrics'][metric_name] = {
                'mean': float(scores_values.mean()),
                'std': float(scores_values.std()),
                'min': float(scores_values.min()),
                'max': float(scores_values.max()),
                'cv_scores': scores_values.tolist(),
            }
    
    return stability
