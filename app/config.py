"""Configuration module for Mr Roaster application."""
from pydantic_settings import BaseSettings
from functools import lru_cache
from typing import Optional


class Settings(BaseSettings):
    """Application settings loaded from .env file."""

    # Database
    DATABASE_URL: str = "postgresql://user:pass@localhost/mrroaster"
    DATABASE_POOL_SIZE: int = 10
    DATABASE_MAX_OVERFLOW: int = 20
    DATABASE_POOL_RECYCLE: int = 3600

    # ML Model Configuration
    MODEL_REGISTRY_PATH: str = "./ml/models"
    ACTIVE_QUALITY_MODEL: str = "quality_tier_v1.0"
    ACTIVE_POINTS_MODEL: str = "cupper_points_v1.0"
    ACTIVE_CLUSTERING_MODEL: str = "origin_clustering_v1.0"

    # Feature Engineering
    FEATURE_SCALING_METHOD: str = "standard"  # 'standard', 'minmax'
    RANDOM_STATE: int = 42
    TEST_SIZE: float = 0.2

    # API Configuration
    API_TITLE: str = "Mr Roaster ML Pipeline API"
    API_VERSION: str = "1.0.0"
    DEBUG: bool = False
    LOG_LEVEL: str = "INFO"

    class Config:
        env_file = ".env"
        case_sensitive = True


@lru_cache()
def get_settings() -> Settings:
    """Get cached settings instance."""
    return Settings()
