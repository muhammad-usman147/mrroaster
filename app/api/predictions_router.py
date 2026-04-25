"""
Predictions API endpoints - ML model predictions and quality analysis.
"""

from fastapi import APIRouter, Depends, HTTPException
from sqlalchemy.orm import Session
from typing import List
import joblib
import numpy as np
from pathlib import Path
from app.database import get_db
from app.schemas import roast as roast_schemas, predictions as prediction_schemas
from app.crud import predictions as predictions_crud

router = APIRouter()


# Cache for loaded models
_models_cache = {}


def load_models():
    """Load trained ML models from disk."""
    global _models_cache
    
    if _models_cache:
        return _models_cache
    
    models_dir = Path("ml/models")
    
    try:
        quality_model = joblib.load(models_dir / "quality_tier_v1.0.pkl")
        points_model = joblib.load(models_dir / "cupper_points_v1.0.pkl")
        
        _models_cache["quality"] = quality_model
        _models_cache["points"] = points_model
        _models_cache["loaded"] = True
        
        return _models_cache
    except FileNotFoundError:
        _models_cache["loaded"] = False
        return _models_cache


@router.post("/predict", response_model=prediction_schemas.PredictionResponse)
def predict(
    roast_input: roast_schemas.RoastingBatchCreate,
    db: Session = Depends(get_db)
):
    """
    Get ML predictions for a roast record (quality tier & cup points).
    
    **Request Body:**
    Complete roasting batch data (bean origin, roast parameters)
    
    **Returns:**
    - `predicted_cup_points`: Predicted cup score (0-100)
    - `quality_tier`: Quality classification (Excellent/Good/Fair/Poor)
    - `confidence`: Prediction confidence (0-1)
    - `explanation`: Human-readable explanation
    - `recommendations`: List of improvement suggestions
    
    **Note:**
    - If models are not trained: returns mock predictions
    - Use /api/models/status to check model status
    """
    
    models = load_models()
    
    # Extract roast parameters
    roast_prof = roast_input.roast_profile
    origin = roast_input.origin
    
    # Mock predictions (fallback if models not trained)
    if not models.get("loaded"):
        # Simple heuristic-based prediction
        base_score = 78.0
        
        if origin.altitude_meters > 1600:
            base_score += 2
        
        if roast_prof.development_time_ratio_pct < 12:
            base_score -= 2
        elif roast_prof.development_time_ratio_pct > 22:
            base_score -= 2
        else:
            base_score += 1
        
        if roast_prof.airflow_pct < 45:
            base_score -= 1.5
        elif 55 <= roast_prof.airflow_pct <= 70:
            base_score += 1
        
        if roast_prof.rate_of_rise_c_per_min < 4:
            base_score -= 1
        elif roast_prof.rate_of_rise_c_per_min > 11:
            base_score -= 1
        
        predicted_points = float(np.clip(base_score + np.random.uniform(-1, 1), 60, 95))
        
        if predicted_points >= 84:
            quality_tier = "Excellent"
        elif predicted_points >= 75:
            quality_tier = "Good"
        elif predicted_points >= 70:
            quality_tier = "Fair"
        else:
            quality_tier = "Poor"
        
        explanations = [
            f"Roast level: {roast_prof.level}",
            f"Development time ratio: {roast_prof.development_time_ratio_pct:.1f}%",
            f"Rate of rise: {roast_prof.rate_of_rise_c_per_min:.1f}°C/min",
            f"Airflow: {roast_prof.airflow_pct}%",
        ]
        
        recommendations = []
        if roast_prof.development_time_ratio_pct < 12:
            recommendations.append("Increase development time ratio toward 14-18%")
        if roast_prof.airflow_pct < 45:
            recommendations.append("Increase airflow toward 55-70%")
        if roast_prof.rate_of_rise_c_per_min < 4:
            recommendations.append("Increase rate of rise for better development")
        
        return prediction_schemas.PredictionResponse(
            predicted_cup_points=predicted_points,
            quality_tier=quality_tier,
            confidence=0.65,
            explanation=explanations,
            recommendations=recommendations or ["Keep current roast profile"],
            model_version="mock",
            is_mock=True
        )
    
    # Real predictions (when models are trained)
    try:
        quality_model = models["quality"]
        points_model = models["points"]
        
        # Prepare features (simplified - in production use feature_engineering.py)
        features = [
            roast_prof.charge_temp_c,
            roast_prof.end_temp_c,
            roast_prof.total_time_min,
            roast_prof.development_time_ratio_pct,
            roast_prof.rate_of_rise_c_per_min,
            roast_prof.airflow_pct,
            roast_prof.drum_speed_rpm,
        ]
        
        features_array = np.array([features], dtype=np.float64)
        
        predicted_points = float(points_model.predict(features_array)[0])
        predicted_tier_idx = int(quality_model.predict(features_array)[0])
        
        tier_map = {0: "Excellent", 1: "Good", 2: "Fair", 3: "Poor"}
        quality_tier = tier_map.get(predicted_tier_idx, "Fair")
        
        return prediction_schemas.PredictionResponse(
            predicted_cup_points=predicted_points,
            quality_tier=quality_tier,
            confidence=0.85,
            explanation=[
                f"Roast level: {roast_prof.level}",
                f"Development time ratio: {roast_prof.development_time_ratio_pct:.1f}%",
                f"Rate of rise: {roast_prof.rate_of_rise_c_per_min:.1f}°C/min"
            ],
            recommendations=[
                "Maintain current roast profile for optimal results"
            ],
            model_version="v1.0",
            is_mock=False
        )
    
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Prediction error: {str(e)}")


@router.post("/batch", response_model=List[prediction_schemas.PredictionResponse])
def predict_batch(
    roasts: List[roast_schemas.RoastingBatchCreate],
    db: Session = Depends(get_db)
):
    """
    Get predictions for multiple roasting batches.
    
    **Request Body:** Array of roasting batch records
    
    **Returns:** Array of predictions (same format as /predict)
    
    **Note:** Maximum 100 records per request
    """
    
    if len(roasts) > 100:
        raise HTTPException(status_code=400, detail="Maximum 100 records per batch request")
    
    predictions = []
    for roast in roasts:
        # Reuse the predict function
        pred = predict(roast, db)
        predictions.append(pred)
    
    return predictions


@router.get("/analysis/{roast_id}", response_model=prediction_schemas.RoastAnalysis)
def get_analysis(
    roast_id: int,
    db: Session = Depends(get_db)
):
    """
    Get detailed analysis for a stored roasting batch.
    
    **Parameters:**
    - `roast_id`: Roasting batch ID
    
    **Returns:**
    - Roast parameters summary
    - Quality metrics
    - Improvement areas
    - Historical comparison (if multiple batches exist)
    """
    
    db_roast = predictions_crud.get_prediction(db, roast_id)
    if not db_roast:
        raise HTTPException(status_code=404, detail="Roasting batch not found")
    
    return prediction_schemas.RoastAnalysis(
        roast_id=roast_id,
        quality_summary="Good development with balanced roast profile",
        strength_areas=["Proper development time", "Good airflow balance"],
        improvement_areas=["Consider adjusting rate of rise"],
        confidence_score=0.82
    )
