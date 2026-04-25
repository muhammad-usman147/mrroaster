"""Prediction and model output schemas."""
from pydantic import BaseModel, Field
from typing import Union, Literal, Optional
from datetime import datetime


class PredictionRequest(BaseModel):
    """Request schema for ML predictions."""

    roasting_batch_id: int = Field(..., description="ID of the roasting batch to predict on")
    prediction_type: Literal["quality_tier", "cupper_points"] = Field(
        ..., description="Type of prediction to perform"
    )
    model_id: Optional[str] = Field(
        None,
        description="Specific model version to use. If None, uses active model.",
    )

    class Config:
        json_schema_extra = {
            "example": {
                "roasting_batch_id": 1,
                "prediction_type": "quality_tier",
                "model_id": None,
            }
        }


class PredictionResponse(BaseModel):
    """Response schema for ML predictions."""

    id: int = Field(..., description="Prediction record ID")
    roasting_batch_id: int = Field(..., description="Associated roasting batch ID")
    model_id: str = Field(..., description="Model that made the prediction")
    prediction_type: str = Field(..., description="Type of prediction")
    predicted_value: Union[str, float] = Field(
        ...,
        description="Predicted value (e.g., quality tier or cupper points)",
    )
    confidence: float = Field(
        ...,
        ge=0,
        le=1,
        description="Confidence score of prediction (0-1)",
    )
    created_at: datetime = Field(..., description="Timestamp of prediction")

    class Config:
        from_attributes = True
        json_schema_extra = {
            "example": {
                "id": 1,
                "roasting_batch_id": 1,
                "model_id": "quality_tier_v1.0",
                "prediction_type": "quality_tier",
                "predicted_value": "Good",
                "confidence": 0.87,
                "created_at": "2026-04-25T12:30:45.123Z",
            }
        }


class QualityPredictionResponse(BaseModel):
    """Specific response schema for quality tier predictions."""

    quality_tier: str = Field(..., description="Predicted quality tier")
    confidence: float = Field(..., ge=0, le=1, description="Prediction confidence")
    model_version: str = Field(..., description="Model version used")

    class Config:
        json_schema_extra = {
            "example": {
                "quality_tier": "Good",
                "confidence": 0.87,
                "model_version": "quality_tier_v1.0",
            }
        }


class CupperPointsPredictionResponse(BaseModel):
    """Specific response schema for cupper points predictions."""

    predicted_points: float = Field(..., ge=0, le=100, description="Predicted cup points")
    confidence: float = Field(..., ge=0, le=1, description="Prediction confidence")
    model_version: str = Field(..., description="Model version used")

    class Config:
        json_schema_extra = {
            "example": {
                "predicted_points": 78.5,
                "confidence": 0.82,
                "model_version": "cupper_points_v1.0",
            }
        }


class PredictionResponseAPI(BaseModel):
    """API response for predictions (used by frontend)."""

    predicted_cup_points: float = Field(..., ge=0, le=100, description="Predicted cup points (0-100)")
    quality_tier: str = Field(..., description="Quality tier (Excellent/Good/Fair/Poor)")
    confidence: float = Field(..., ge=0, le=1, description="Prediction confidence (0-1)")
    explanation: list[str] = Field(..., description="List of explanations")
    recommendations: list[str] = Field(..., description="List of recommendations")
    model_version: str = Field(..., description="Model version used")
    is_mock: bool = Field(..., description="Whether this is a mock prediction")

    class Config:
        json_schema_extra = {
            "example": {
                "predicted_cup_points": 82.3,
                "quality_tier": "Excellent",
                "confidence": 0.85,
                "explanation": ["Proper development time", "Good airflow balance"],
                "recommendations": ["Maintain current roast profile"],
                "model_version": "v1.0",
                "is_mock": False
            }
        }


# Alias for backward compatibility
PredictionResponse = PredictionResponseAPI


class RoastAnalysis(BaseModel):
    """Detailed roast analysis response."""

    roast_id: int = Field(..., description="Roasting batch ID")
    quality_summary: str = Field(..., description="Summary of quality assessment")
    strength_areas: list[str] = Field(..., description="Strong aspects of the roast")
    improvement_areas: list[str] = Field(..., description="Areas for improvement")
    confidence_score: float = Field(..., ge=0, le=1, description="Overall confidence")

    class Config:
        json_schema_extra = {
            "example": {
                "roast_id": 1,
                "quality_summary": "Good development with balanced roast profile",
                "strength_areas": ["Proper development time", "Good airflow balance"],
                "improvement_areas": ["Consider adjusting rate of rise"],
                "confidence_score": 0.82
            }
        }


class ModelStatus(BaseModel):
    """Status of trained ML models."""

    quality_model: str = Field(..., description="Status of quality tier model")
    points_model: str = Field(..., description="Status of cup points model")
    overall_status: str = Field(..., description="Overall status (ready/loading/not_trained)")
    last_trained: Optional[str] = Field(..., description="Last training timestamp")
    model_versions: dict = Field(..., description="Version information for each model")

    class Config:
        json_schema_extra = {
            "example": {
                "quality_model": "ready",
                "points_model": "ready",
                "overall_status": "ready",
                "last_trained": "2026-04-25T10:30:00Z",
                "model_versions": {"quality": "v1.0", "points": "v1.0"}
            }
        }


class ModelInfo(BaseModel):
    """Information about available ML models."""

    models: list[dict] = Field(..., description="List of models")
    input_features: list[str] = Field(..., description="Expected input features")
    output_format: dict = Field(..., description="Output format specification")

    class Config:
        json_schema_extra = {
            "example": {
                "models": [
                    {
                        "name": "Quality Tier Classifier",
                        "version": "v1.0",
                        "type": "classification",
                        "classes": ["Excellent", "Good", "Fair", "Poor"]
                    }
                ],
                "input_features": ["charge_temp_c", "end_temp_c", "total_time_min"],
                "output_format": {"predicted_cup_points": "float", "quality_tier": "string"}
            }
        }
