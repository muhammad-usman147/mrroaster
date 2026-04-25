"""Roasting batch schemas (create, read, update)."""
from datetime import datetime
from typing import Optional
from pydantic import BaseModel
from .shared import (
    OriginBase,
    HarvestBase,
    RoastProfileBase,
    SensoryProfileBase,
    GreenBeanQualityBase,
    ProcessingBase,
    BrewBase,
    QualityTier,
)


class RoastingBatchCreate(BaseModel):
    """Schema for creating a new roasting batch record."""

    origin: OriginBase
    harvest: HarvestBase
    processing: ProcessingBase
    roast_profile: RoastProfileBase
    sensory_profile: Optional[SensoryProfileBase] = None
    green_bean_quality: GreenBeanQualityBase
    brew: BrewBase
    quality_tier: QualityTier

    class Config:
        json_schema_extra = {
            "example": {
                "origin": {
                    "country": "Honduras",
                    "altitude_meters": 1114,
                    "altitude_category": "Medium",
                },
                "harvest": {
                    "year": 2019,
                    "crop_age_years": 6,
                    "variety": "Typica",
                    "species": "Arabica",
                    "color": "Brownish",
                },
                "processing": {
                    "method": "Natural",
                },
                "roast_profile": {
                    "level": "Light",
                    "charge_temp_c": 185.1,
                    "end_temp_c": 202.7,
                    "total_time_min": 9.6,
                    "development_time_sec": 78,
                    "development_time_ratio_pct": 13.5,
                    "rate_of_rise_c_per_min": 10.5,
                    "airflow_pct": 60,
                    "drum_speed_rpm": 57,
                },
                "sensory_profile": {
                    "aroma": 7.27,
                    "flavor": 7.15,
                    "aftertaste": 7.25,
                    "acidity": 7.36,
                    "body": 7.54,
                    "balance": 7.14,
                    "sweetness": 7.87,
                    "uniformity": 9.14,
                    "clean_cup": 8.92,
                    "cupper_points": 7.18,
                    "total_cup_points": 76.82,
                },
                "green_bean_quality": {
                    "moisture_pct": 11.0,
                    "category_1_defects": 0,
                    "category_2_defects": 0,
                },
                "brew": {
                    "method_category": "Filter",
                    "drink": "Drip Coffee",
                },
                "quality_tier": "Good",
            }
        }


class RoastingBatchRead(BaseModel):
    """Schema for reading a roasting batch record from the database."""

    id: int
    origin: OriginBase
    harvest: HarvestBase
    processing: ProcessingBase
    roast_profile: RoastProfileBase
    sensory_profile: Optional[SensoryProfileBase] = None
    green_bean_quality: GreenBeanQualityBase
    brew: BrewBase
    quality_tier: QualityTier
    created_at: datetime
    updated_at: datetime

    class Config:
        from_attributes = True


class RoastingBatchUpdate(BaseModel):
    """Schema for partial updates to a roasting batch."""

    quality_tier: Optional[QualityTier] = None
    sensory_profile: Optional[SensoryProfileBase] = None

    class Config:
        from_attributes = True
