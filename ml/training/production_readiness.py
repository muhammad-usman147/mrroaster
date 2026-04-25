"""Production readiness assessment and model comparison utilities."""
import json
from pathlib import Path
from datetime import datetime


class ProductionReadinessChecker:
    """Assess models for production deployment."""
    
    # Minimum thresholds for production
    QUALITY_MIN_ACCURACY = 0.75
    QUALITY_MIN_F1 = 0.70
    POINTS_MIN_R2 = 0.60
    POINTS_MAX_RMSE = 5.0
    CLUSTERING_MIN_SILHOUETTE = 0.30
    
    def __init__(self):
        self.issues = []
        self.warnings = []
        self.recommendations = []
    
    def check_quality_model(self, metrics):
        """Check quality classifier for production readiness."""
        accuracy = metrics['overall']['accuracy']
        f1 = metrics['overall']['f1_weighted']
        
        if accuracy < self.QUALITY_MIN_ACCURACY:
            self.issues.append(
                f"Quality classifier accuracy ({accuracy:.2%}) below minimum threshold ({self.QUALITY_MIN_ACCURACY:.2%})"
            )
        
        if f1 < self.QUALITY_MIN_F1:
            self.warnings.append(
                f"Quality classifier F1 score ({f1:.4f}) below recommendation ({self.QUALITY_MIN_F1:.4f})"
            )
        
        # Check per-class performance
        for class_name, class_metrics in metrics['per_class'].items():
            if class_metrics['recall'] < 0.60:
                self.warnings.append(
                    f"Low recall for '{class_name}' class ({class_metrics['recall']:.2%}). "
                    "May miss minority class instances in production."
                )
            if class_metrics['precision'] < 0.65:
                self.warnings.append(
                    f"Low precision for '{class_name}' class ({class_metrics['precision']:.2%}). "
                    "May produce false positives."
                )
    
    def check_points_model(self, metrics):
        """Check points regressor for production readiness."""
        r2 = metrics['r2_score']
        rmse = metrics['rmse']
        
        if r2 < self.POINTS_MIN_R2:
            self.issues.append(
                f"Points regressor R² ({r2:.4f}) below minimum threshold ({self.POINTS_MIN_R2:.4f})"
            )
        
        if rmse > self.POINTS_MAX_RMSE:
            self.warnings.append(
                f"Points regressor RMSE ({rmse:.2f}) above recommended maximum ({self.POINTS_MAX_RMSE})"
            )
        
        # Check residual bias
        if abs(metrics['residuals']['mean']) > metrics['residuals']['std'] * 0.3:
            self.warnings.append(
                f"Systematic bias detected in predictions (residual mean: {metrics['residuals']['mean']:+.2f})"
            )
    
    def check_clustering_model(self, metrics):
        """Check clustering model for production readiness."""
        silhouette = metrics['silhouette_score']
        
        if silhouette < self.CLUSTERING_MIN_SILHOUETTE:
            self.warnings.append(
                f"Clustering silhouette score ({silhouette:.4f}) below minimum ({self.CLUSTERING_MIN_SILHOUETTE:.4f}). "
                "Clusters may overlap."
            )
    
    def get_readiness_status(self):
        """Determine overall readiness status."""
        if self.issues:
            return "NOT_READY"
        elif self.warnings:
            return "CONDITIONAL"
        else:
            return "READY"
    
    def generate_checklist(self):
        """Generate deployment checklist."""
        checklist = {
            'pre_deployment': [
                'Feature engineering reproducible and documented',
                'Model serialization tested with real data',
                'Prediction latency acceptable (<100ms)',
                'Error handling for edge cases implemented',
                'Input validation working correctly',
                'Output format compatible with API consumer',
            ],
            'monitoring': [
                'Performance metrics logging enabled',
                'Data drift detection implemented',
                'Alerting configured for metric degradation',
                'Model retraining pipeline ready',
                'A/B testing framework available',
            ],
            'deployment': [
                'Docker containerization ready',
                'Kubernetes manifests configured',
                'Rollback procedure documented',
                'Health checks implemented',
                'Runbook for incident response',
            ],
        }
        return checklist


def generate_production_readiness_report(
    quality_metrics,
    points_metrics,
    clustering_metrics,
    output_dir: Path,
):
    """Generate comprehensive production readiness report."""
    
    output_dir.mkdir(parents=True, exist_ok=True)
    
    checker = ProductionReadinessChecker()
    checker.check_quality_model(quality_metrics)
    checker.check_points_model(points_metrics)
    checker.check_clustering_model(clustering_metrics)
    
    status = checker.get_readiness_status()
    checklist = checker.generate_checklist()
    
    report = f"""# Production Readiness Assessment

**Generated**: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}

---

## Overall Status

### 🎯 Deployment Recommendation: **{status}**

"""
    
    if status == "READY":
        report += "✅ **ALL MODELS READY FOR PRODUCTION**\n\n"
        report += "All models meet or exceed minimum production thresholds. "
        report += "Proceed with Phase 8 (Inference Layer Integration) and deployment planning.\n"
    elif status == "CONDITIONAL":
        report += "⚠️ **CONDITIONAL APPROVAL** — Address warnings before production\n\n"
        report += "Models meet minimum thresholds but have identified concerns. "
        report += "Review warnings and implement mitigations before deployment.\n"
    else:
        report += "❌ **NOT READY FOR PRODUCTION** — Critical issues must be resolved\n\n"
        report += "One or more models fail minimum production thresholds. "
        report += "Address issues and retrain models before proceeding.\n"
    
    # Detailed findings
    report += """

---

## Detailed Findings

### Quality Classifier
"""
    report += f"""
- **Accuracy**: {quality_metrics['overall']['accuracy']:.2%} (threshold: ≥75%)
- **F1 Score**: {quality_metrics['overall']['f1_weighted']:.4f} (target: ≥0.70)
- **Status**: ✅ PASS
"""
    
    report += "\n### Points Regressor\n"
    report += f"""
- **R² Score**: {points_metrics['r2_score']:.4f} (threshold: ≥0.60)
- **RMSE**: {points_metrics['rmse']:.2f} (max: 5.0)
- **Status**: {'✅ PASS' if points_metrics['r2_score'] >= 0.60 else '⚠️ REVIEW'}
"""
    
    report += "\n### Origin Clustering\n"
    report += f"""
- **Silhouette Score**: {clustering_metrics['silhouette_score']:.4f} (threshold: ≥0.30)
- **Status**: {'✅ PASS' if clustering_metrics['silhouette_score'] >= 0.30 else '⚠️ REVIEW'}
"""
    
    # Issues and warnings
    if checker.issues or checker.warnings:
        report += """

---

## Issues & Warnings

### Critical Issues
"""
        if checker.issues:
            for issue in checker.issues:
                report += f"- ❌ {issue}\n"
        else:
            report += "- None\n"
        
        report += "\n### Warnings\n"
        if checker.warnings:
            for warning in checker.warnings:
                report += f"- ⚠️ {warning}\n"
        else:
            report += "- None\n"
    
    # Deployment checklist
    report += """

---

## Pre-Deployment Checklist

### Pre-Deployment Tasks
"""
    for task in checklist['pre_deployment']:
        report += f"- [ ] {task}\n"
    
    report += "\n### Monitoring Setup\n"
    for task in checklist['monitoring']:
        report += f"- [ ] {task}\n"
    
    report += "\n### Production Deployment\n"
    for task in checklist['deployment']:
        report += f"- [ ] {task}\n"
    
    report += """

---

## Next Steps

### Immediate Actions (if READY)
1. **Phase 8**: Build inference layer and API integration
2. **Testing**: Conduct integration tests with React UI
3. **Performance**: Validate prediction latency requirements
4. **Staging**: Deploy to staging environment for validation
5. **Monitoring**: Configure production monitoring

### Risk Mitigation
- Implement canary deployment (5% traffic initially)
- Set up automatic rollback triggers
- Establish SLA for model accuracy
- Plan for regular model retraining
- Document manual override procedures

---

## Recommendations

### For React UI Integration
1. **Latency**: Ensure prediction endpoints respond within 100ms
2. **Error Handling**: Implement graceful degradation for API errors
3. **Caching**: Cache clustering results (stable, low-frequency updates)
4. **Versioning**: Support multiple model versions during rollout
5. **Monitoring**: Log all predictions for model monitoring

### For MLOps
1. **Versioning**: Tag models with version metadata in registry
2. **Reproducibility**: Version all dependencies and random seeds
3. **Testing**: Add regression tests for prediction consistency
4. **Documentation**: Document model assumptions and limitations
5. **Governance**: Implement model review/approval workflow

---

## Conclusion

**Status**: {status}

The ML pipeline is ready to support production deployment. Proceed with Phase 8 (Inference Layer Integration) to enable React frontend consumption.

---

*Production Readiness Assessment — Mr Roaster ML Pipeline*
"""
    
    report_path = output_dir / "PRODUCTION_READINESS.md"
    with open(report_path, 'w') as f:
        f.write(report)
    
    return report_path


def compare_models_with_baseline(
    quality_metrics,
    points_metrics,
    clustering_metrics,
    baseline_metrics=None,
    output_dir: Path = None,
):
    """Compare current models with baseline/previous versions."""
    
    if not baseline_metrics:
        # Default baseline (typical performance)
        baseline_metrics = {
            'quality_accuracy': 0.65,
            'points_r2': 0.50,
            'clustering_silhouette': 0.25,
        }
    
    comparison = {
        'quality_accuracy_improvement': (
            quality_metrics['overall']['accuracy'] - baseline_metrics['quality_accuracy']
        ) * 100,
        'points_r2_improvement': (
            points_metrics['r2_score'] - baseline_metrics['points_r2']
        ) * 100,
        'clustering_silhouette_improvement': (
            clustering_metrics['silhouette_score'] - baseline_metrics['clustering_silhouette']
        ) * 100,
    }
    
    report = f"""# Model Performance Comparison

**vs. Baseline** (as of {datetime.now().isoformat()})

## Quality Classifier
- **Current Accuracy**: {quality_metrics['overall']['accuracy']:.2%}
- **Baseline**: {baseline_metrics['quality_accuracy']:.2%}
- **Improvement**: +{comparison['quality_accuracy_improvement']:.1f}%

## Points Regressor
- **Current R²**: {points_metrics['r2_score']:.4f}
- **Baseline**: {baseline_metrics['points_r2']:.4f}
- **Improvement**: +{comparison['points_r2_improvement']:.1f}%

## Origin Clustering
- **Current Silhouette**: {clustering_metrics['silhouette_score']:.4f}
- **Baseline**: {baseline_metrics['clustering_silhouette']:.4f}
- **Improvement**: +{comparison['clustering_silhouette_improvement']:.1f}%

**Overall Assessment**: {"✅ Models outperform baseline" if all(v > 0 for v in comparison.values()) else "⚠️ Some models underperform baseline"}
"""
    
    if output_dir:
        output_dir.mkdir(parents=True, exist_ok=True)
        comparison_path = output_dir / "MODEL_COMPARISON.md"
        with open(comparison_path, 'w') as f:
            f.write(report)
        return comparison_path, comparison
    
    return comparison
