"""
Models API endpoints - ML model management and status.
"""

from fastapi import APIRouter, Depends
from sqlalchemy.orm import Session
from pathlib import Path
import json
from app.database import get_db
from app.schemas import predictions as prediction_schemas

router = APIRouter()


@router.get("/status", response_model=prediction_schemas.ModelStatus)
def get_model_status(db: Session = Depends(get_db)):
    """
    Get status of all trained ML models.
    
    **Returns:**
    - `quality_model`: Status of quality tier classifier
    - `points_model`: Status of cup points regressor
    - `overall_status`: Overall readiness (ready/loading/not_trained)
    - `last_trained`: Timestamp of last training
    - `model_versions`: Version information
    """
    
    models_dir = Path("ml/models")
    registry_path = models_dir / "registry.json"
    
    quality_exists = (models_dir / "quality_tier_v1.0.pkl").exists()
    points_exists = (models_dir / "cupper_points_v1.0.pkl").exists()
    
    if quality_exists and points_exists and registry_path.exists():
        try:
            with open(registry_path) as f:
                registry = json.load(f)
            
            return prediction_schemas.ModelStatus(
                quality_model="ready",
                points_model="ready",
                overall_status="ready",
                last_trained=registry.get("trained_at", "unknown"),
                model_versions={
                    "quality": "v1.0",
                    "points": "v1.0"
                }
            )
        except:
            pass
    
    # Models not trained
    return prediction_schemas.ModelStatus(
        quality_model="not_trained",
        points_model="not_trained",
        overall_status="not_trained",
        last_trained=None,
        model_versions={}
    )


@router.get("/info", response_model=prediction_schemas.ModelInfo)
def get_model_info():
    """
    Get information about available models.
    
    **Returns:**
    - `models`: List of model descriptions
    - `input_features`: Expected input features
    - `output_format`: Expected output format
    """
    
    return prediction_schemas.ModelInfo(
        models=[
            {
                "name": "Quality Tier Classifier",
                "version": "v1.0",
                "type": "classification",
                "classes": ["Excellent", "Good", "Fair", "Poor"],
                "description": "Classifies roasting batch quality into 4 tiers"
            },
            {
                "name": "Cup Points Regressor",
                "version": "v1.0",
                "type": "regression",
                "output_range": "0-100",
                "description": "Predicts cup score (0-100) based on roast parameters"
            }
        ],
        input_features=[
            "charge_temp_c",
            "end_temp_c",
            "total_time_min",
            "development_time_ratio_pct",
            "rate_of_rise_c_per_min",
            "airflow_pct",
            "drum_speed_rpm"
        ],
        output_format={
            "predicted_cup_points": "float (0-100)",
            "quality_tier": "string (Excellent/Good/Fair/Poor)",
            "confidence": "float (0-1)",
            "explanation": "list[string]",
            "recommendations": "list[string]"
        }
    )


@router.get("/registry")
def get_registry():
    """
    Get model registry metadata.
    
    **Returns:** Complete registry.json content
    """
    
    registry_path = Path("ml/models/registry.json")
    
    if registry_path.exists():
        try:
            with open(registry_path) as f:
                registry = json.load(f)
            return registry
        except:
            pass
    
    return {"status": "no_registry", "message": "Models not trained yet"}
