"""MLModel registry ORM model."""
from datetime import datetime
from sqlalchemy import Column, String, DateTime, Integer, JSON
from app.database import Base


class MLModel(Base):
    """ML model registry — tracks trained models, versions, metrics, and active status."""

    __tablename__ = "ml_models"

    id = Column(String(100), primary_key=True, index=True)
    
    model_type = Column(String(50), nullable=False)  # 'xgboost', 'sklearn', 'kmeans'
    prediction_type = Column(String(50), nullable=False, index=True)  # 'quality_tier', 'cupper_points', etc.
    version = Column(String(20), nullable=False)
    
    # Model metadata (stored as JSON)
    metrics = Column(JSON, nullable=True)  # {accuracy, f1, rmse, r2, etc.}
    input_features = Column(JSON, nullable=True)  # List of feature names
    output_schema = Column(JSON, nullable=True)  # Output format definition
    dependencies = Column(JSON, nullable=True)  # {package: version}
    
    trained_at = Column(DateTime, nullable=False)
    file_path = Column(String(255), nullable=False)
    is_active = Column(Integer, default=0, nullable=False, index=True)  # 1 = active, 0 = inactive
    
    created_at = Column(DateTime, default=datetime.utcnow, nullable=False, index=True)
    updated_at = Column(DateTime, default=datetime.utcnow, onupdate=datetime.utcnow, nullable=False)

    def __repr__(self) -> str:
        return (
            f"<MLModel(id={self.id}, type={self.model_type}, "
            f"pred_type={self.prediction_type}, active={bool(self.is_active)})>"
        )
