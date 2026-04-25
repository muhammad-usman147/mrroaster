"""Evaluation utilities for ML models."""
import numpy as np
import json
from pathlib import Path
from datetime import datetime
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    mean_squared_error,
    mean_absolute_error,
    r2_score,
    classification_report,
)


def evaluate_classifier(
    model,
    X_test: np.ndarray,
    y_test: np.ndarray,
    class_names: list[str] | None = None,
) -> dict:
    """
    Evaluate classification model.
    
    Args:
        model: Trained classifier
        X_test: Test features
        y_test: Test targets
        class_names: Optional class names for reporting
        
    Returns:
        Dict with evaluation metrics
    """
    y_pred = model.predict(X_test)
    
    metrics = {
        'accuracy': float(accuracy_score(y_test, y_pred)),
        'precision_weighted': float(precision_score(y_test, y_pred, average='weighted', zero_division=0)),
        'recall_weighted': float(recall_score(y_test, y_pred, average='weighted', zero_division=0)),
        'f1_weighted': float(f1_score(y_test, y_pred, average='weighted', zero_division=0)),
        'confusion_matrix': confusion_matrix(y_test, y_pred).tolist(),
        'classification_report': classification_report(y_test, y_pred, zero_division=0),
    }
    
    return metrics


def evaluate_regressor(
    model,
    X_test: np.ndarray,
    y_test: np.ndarray,
) -> dict:
    """
    Evaluate regression model.
    
    Args:
        model: Trained regressor
        X_test: Test features
        y_test: Test targets
        
    Returns:
        Dict with evaluation metrics
    """
    y_pred = model.predict(X_test)
    residuals = y_test - y_pred
    
    metrics = {
        'r2_score': float(r2_score(y_test, y_pred)),
        'rmse': float(np.sqrt(mean_squared_error(y_test, y_pred))),
        'mae': float(mean_absolute_error(y_test, y_pred)),
        'mape': float(np.mean(np.abs((y_test - y_pred) / (y_test + 1e-8))) * 100),
        'residuals_mean': float(residuals.mean()),
        'residuals_std': float(residuals.std()),
        'min_error': float(residuals.min()),
        'max_error': float(residuals.max()),
    }
    
    return metrics


def save_model_metrics(
    metrics: dict,
    model_id: str,
    output_dir: Path,
) -> Path:
    """
    Save model metrics to JSON file.
    
    Args:
        metrics: Dict with metrics
        model_id: Model identifier
        output_dir: Output directory for metrics file
        
    Returns:
        Path to saved metrics file
    """
    output_dir.mkdir(parents=True, exist_ok=True)
    
    metrics_file = output_dir / f"{model_id}_metrics.json"
    
    # Convert non-JSON-serializable types
    metrics_json = {}
    for key, value in metrics.items():
        if isinstance(value, np.ndarray):
            metrics_json[key] = value.tolist()
        elif isinstance(value, (np.integer, np.floating)):
            metrics_json[key] = float(value)
        else:
            metrics_json[key] = value
    
    with open(metrics_file, 'w') as f:
        json.dump(metrics_json, f, indent=2)
    
    return metrics_file


def generate_evaluation_report(
    model_id: str,
    model_type: str,
    task: str,
    metrics: dict,
    best_params: dict,
    cv_results: dict | None = None,
    feature_importances: np.ndarray | None = None,
) -> str:
    """
    Generate markdown evaluation report.
    
    Args:
        model_id: Model identifier
        model_type: Type of model (e.g., XGBoost Classifier)
        task: Task description
        metrics: Test set metrics
        best_params: Model parameters
        cv_results: Cross-validation results dict
        feature_importances: Feature importance array
        
    Returns:
        Markdown report string
    """
    report = f"""# Model Evaluation Report: {model_id}

**Generated**: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}

## Overview
- **Model Type**: {model_type}
- **Task**: {task}
- **Model ID**: {model_id}

## Best Parameters
```
{json.dumps(best_params, indent=2)}
```

## Test Set Metrics
"""
    
    # Add metrics section
    if 'accuracy' in metrics:
        # Classification metrics
        report += f"""
### Classification Metrics
- **Accuracy**: {metrics['accuracy']:.4f}
- **Precision (weighted)**: {metrics.get('precision_weighted', 'N/A')}
- **Recall (weighted)**: {metrics.get('recall_weighted', 'N/A')}
- **F1 Score (weighted)**: {metrics.get('f1_weighted', 'N/A')}
"""
        if 'confusion_matrix' in metrics:
            report += f"""

### Confusion Matrix
```
{np.array(metrics['confusion_matrix'])}
```
"""
    else:
        # Regression metrics
        report += f"""
### Regression Metrics
- **R² Score**: {metrics.get('r2_score', 'N/A'):.4f}
- **RMSE**: {metrics.get('rmse', 'N/A'):.4f}
- **MAE**: {metrics.get('mae', 'N/A'):.4f}
- **MAPE**: {metrics.get('mape', 'N/A'):.2f}%

### Residuals
- **Mean**: {metrics.get('residuals_mean', 'N/A'):.4f}
- **Std**: {metrics.get('residuals_std', 'N/A'):.4f}
- **Range**: [{metrics.get('min_error', 'N/A'):.4f}, {metrics.get('max_error', 'N/A'):.4f}]
"""
    
    # Cross-validation summary
    if cv_results:
        report += f"""

## Cross-Validation Summary
Cross-validation was performed during hyperparameter tuning.
See metrics file for full CV results.
"""
    
    # Feature importances
    if feature_importances is not None:
        top_n = min(10, len(feature_importances))
        top_indices = np.argsort(feature_importances)[-top_n:][::-1]
        
        report += f"""

## Top {top_n} Feature Importances
"""
        for i, idx in enumerate(top_indices, 1):
            report += f"- Feature {idx}: {feature_importances[idx]:.4f}\n"
    
    report += f"""

---
*Report generated by Mr Roaster ML Pipeline*
"""
    
    return report
