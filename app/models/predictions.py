"""Prediction ORM model."""
from datetime import datetime
from sqlalchemy import Column, Integer, String, Float, ForeignKey, DateTime
from sqlalchemy.orm import relationship
from app.database import Base


class Prediction(Base):
    """ML prediction record model — stores inference results from trained models."""

    __tablename__ = "predictions"

    id = Column(Integer, primary_key=True, index=True)
    roasting_batch_id = Column(Integer, ForeignKey("roasting_batches.id"), nullable=False, index=True)
    
    model_id = Column(String(100), nullable=False, index=True)
    prediction_type = Column(String(50), nullable=False, index=True)
    predicted_value = Column(String(255), nullable=False)
    confidence = Column(Float, nullable=False)
    
    created_at = Column(DateTime, default=datetime.utcnow, nullable=False, index=True)

    # Relationships
    roasting_batch = relationship("RoastingBatch", back_populates="predictions")

    def __repr__(self) -> str:
        return (
            f"<Prediction(id={self.id}, batch_id={self.roasting_batch_id}, "
            f"model={self.model_id}, type={self.prediction_type}, "
            f"value={self.predicted_value}, confidence={self.confidence:.2f})>"
        )
