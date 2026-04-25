"""Shared domain types and base schemas for Mr Roaster."""
from pydantic import BaseModel, Field
from typing import Optional
from enum import Enum


class CoffeeSpecies(str, Enum):
    """Coffee species enumeration."""

    ARABICA = "Arabica"
    ROBUSTA = "Robusta"


class RoastLevel(str, Enum):
    """Coffee roast level enumeration."""

    LIGHT = "Light"
    MEDIUM = "Medium"
    DARK = "Dark"


class AltitudeCategory(str, Enum):
    """Altitude category enumeration."""

    LOW = "Low"
    MEDIUM = "Medium"
    HIGH = "High"


class ProcessingMethod(str, Enum):
    """Coffee processing method enumeration."""

    NATURAL = "Natural"
    WASHED = "Washed"
    PULPED_NATURAL = "Pulped Natural"
    WET_HULLED = "Wet-Hulled"
    HONEY = "Honey"


class BrewMethodCategory(str, Enum):
    """Brew method category enumeration."""

    FILTER = "Filter"
    ESPRESSO = "Espresso"
    IMMERSION = "Immersion"
    PERCOLATION = "Percolation"


class QualityTier(str, Enum):
    """Coffee quality tier enumeration."""

    EXCELLENT = "Excellent"
    GOOD = "Good"
    FAIR = "Fair"
    POOR = "Poor"


# ===================== Shared Sub-Schemas =====================


class OriginBase(BaseModel):
    """Origin information (country, altitude, etc.)."""

    country: str = Field(..., min_length=1, max_length=100, description="Country of origin")
    altitude_meters: int = Field(
        ...,
        ge=0,
        le=3000,
        description="Altitude in meters above sea level",
    )
    altitude_category: AltitudeCategory = Field(..., description="Categorized altitude")

    class Config:
        json_schema_extra = {
            "example": {
                "country": "Honduras",
                "altitude_meters": 1114,
                "altitude_category": "Medium",
            }
        }


class HarvestBase(BaseModel):
    """Harvest information (year, variety, species, etc.)."""

    year: int = Field(..., ge=1900, le=2100, description="Harvest year")
    crop_age_years: int = Field(
        ..., ge=0, le=50, description="Age of the coffee plant in years"
    )
    variety: str = Field(..., min_length=1, max_length=100, description="Coffee variety")
    species: CoffeeSpecies = Field(..., description="Coffee species")
    color: str = Field(
        ..., min_length=1, max_length=50, description="Green bean color"
    )

    class Config:
        json_schema_extra = {
            "example": {
                "year": 2019,
                "crop_age_years": 6,
                "variety": "Typica",
                "species": "Arabica",
                "color": "Brownish",
            }
        }


class RoastProfileBase(BaseModel):
    """Roast parameters and profile information."""

    level: RoastLevel = Field(..., description="Roast level")
    charge_temp_c: float = Field(
        ...,
        ge=150,
        le=250,
        description="Charge temperature in Celsius",
    )
    end_temp_c: float = Field(
        ..., ge=150, le=250, description="End of roast temperature in Celsius"
    )
    total_time_min: float = Field(
        ..., ge=1, le=30, description="Total roast time in minutes"
    )
    development_time_sec: int = Field(
        ..., ge=0, le=600, description="Development time in seconds"
    )
    development_time_ratio_pct: float = Field(
        ...,
        ge=0,
        le=100,
        description="Development time as % of total roast time",
    )
    rate_of_rise_c_per_min: float = Field(
        ...,
        ge=0,
        le=30,
        description="Rate of temperature rise in °C per minute",
    )
    airflow_pct: int = Field(
        ..., ge=0, le=100, description="Airflow percentage"
    )
    drum_speed_rpm: int = Field(
        ..., ge=0, le=100, description="Drum speed in RPM"
    )

    class Config:
        json_schema_extra = {
            "example": {
                "level": "Light",
                "charge_temp_c": 185.1,
                "end_temp_c": 202.7,
                "total_time_min": 9.6,
                "development_time_sec": 78,
                "development_time_ratio_pct": 13.5,
                "rate_of_rise_c_per_min": 10.5,
                "airflow_pct": 60,
                "drum_speed_rpm": 57,
            }
        }


class SensoryProfileBase(BaseModel):
    """Sensory evaluation scores (SCA cupping standards)."""

    aroma: float = Field(..., ge=0, le=10, description="Aroma score (0-10)")
    flavor: float = Field(..., ge=0, le=10, description="Flavor score (0-10)")
    aftertaste: float = Field(..., ge=0, le=10, description="Aftertaste score (0-10)")
    acidity: float = Field(..., ge=0, le=10, description="Acidity score (0-10)")
    body: float = Field(..., ge=0, le=10, description="Body score (0-10)")
    balance: float = Field(..., ge=0, le=10, description="Balance score (0-10)")
    sweetness: float = Field(..., ge=0, le=10, description="Sweetness score (0-10)")
    uniformity: float = Field(..., ge=0, le=10, description="Uniformity score (0-10)")
    clean_cup: float = Field(..., ge=0, le=10, description="Clean cup score (0-10)")
    cupper_points: float = Field(
        ..., ge=0, le=10, description="Cupper's subjective points (0-10)"
    )
    total_cup_points: float = Field(
        ..., ge=0, le=100, description="Total cup points (0-100)"
    )

    class Config:
        json_schema_extra = {
            "example": {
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
            }
        }


class GreenBeanQualityBase(BaseModel):
    """Green bean quality metrics."""

    moisture_pct: float = Field(
        ..., ge=0, le=20, description="Moisture percentage"
    )
    category_1_defects: int = Field(
        ..., ge=0, description="Count of category 1 defects"
    )
    category_2_defects: int = Field(
        ..., ge=0, description="Count of category 2 defects"
    )

    class Config:
        json_schema_extra = {
            "example": {
                "moisture_pct": 11.0,
                "category_1_defects": 0,
                "category_2_defects": 0,
            }
        }


class ProcessingBase(BaseModel):
    """Coffee processing method information."""

    method: ProcessingMethod = Field(..., description="Processing method")

    class Config:
        json_schema_extra = {
            "example": {
                "method": "Natural",
            }
        }


class BrewBase(BaseModel):
    """Brew pairing information."""

    method_category: BrewMethodCategory = Field(..., description="Brew method category")
    drink: str = Field(..., min_length=1, max_length=100, description="Specific drink type")

    class Config:
        json_schema_extra = {
            "example": {
                "method_category": "Filter",
                "drink": "Drip Coffee",
            }
        }
