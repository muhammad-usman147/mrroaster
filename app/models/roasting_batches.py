"""RoastingBatch main ORM model."""
from datetime import datetime
from sqlalchemy import Column, Integer, String, Float, ForeignKey, DateTime, Index
from sqlalchemy.orm import relationship
from app.database import Base


class RoastingBatch(Base):
    """Main roasting batch model — central record containing all coffee roasting data."""

    __tablename__ = "roasting_batches"

    id = Column(Integer, primary_key=True, index=True)
    
    # Foreign keys
    origin_id = Column(Integer, ForeignKey("origins.id"), nullable=False)
    harvest_id = Column(Integer, ForeignKey("harvests.id"), nullable=False, unique=True)
    roast_profile_id = Column(Integer, ForeignKey("roast_profiles.id"), nullable=False, unique=True)
    sensory_profile_id = Column(Integer, ForeignKey("sensory_profiles.id"))
    
    # Denormalized fields for direct access
    processing_method = Column(String(50), nullable=False)
    green_bean_moisture_pct = Column(Float, nullable=False)
    green_bean_category_1_defects = Column(Integer, nullable=False, default=0)
    green_bean_category_2_defects = Column(Integer, nullable=False, default=0)
    brew_method_category = Column(String(50), nullable=False)
    brew_drink = Column(String(100), nullable=False)
    quality_tier = Column(String(50), nullable=False, index=True)
    
    created_at = Column(DateTime, default=datetime.utcnow, nullable=False, index=True)
    updated_at = Column(DateTime, default=datetime.utcnow, onupdate=datetime.utcnow, nullable=False)

    # Relationships
    origin = relationship("Origin", backref="roasts")
    harvest = relationship("Harvest", back_populates="roasting_batch", uselist=False)
    roast_profile = relationship("RoastProfile", back_populates="roasting_batch", uselist=False)
    sensory_profile = relationship("SensoryProfile", back_populates="roasting_batch", uselist=False)
    predictions = relationship("Prediction", back_populates="roasting_batch", cascade="all, delete-orphan")

    __table_args__ = (
        Index("ix_roasting_batches_quality_tier_created", "quality_tier", "created_at"),
    )

    def __repr__(self) -> str:
        return (
            f"<RoastingBatch(id={self.id}, origin_id={self.origin_id}, "
            f"tier={self.quality_tier}, created={self.created_at})>"
        )
