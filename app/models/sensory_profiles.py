"""Sensory Profile ORM model."""
from sqlalchemy import Column, Integer, Float, ForeignKey
from sqlalchemy.orm import relationship
from app.database import Base


class SensoryProfile(Base):
    """Sensory evaluation scores model — SCA cupping standards (aroma, flavor, etc.)."""

    __tablename__ = "sensory_profiles"

    id = Column(Integer, primary_key=True, index=True)
    roasting_batch_id = Column(Integer, ForeignKey("roasting_batches.id"), nullable=False, unique=True)
    
    aroma = Column(Float, nullable=False)
    flavor = Column(Float, nullable=False)
    aftertaste = Column(Float, nullable=False)
    acidity = Column(Float, nullable=False)
    body = Column(Float, nullable=False)
    balance = Column(Float, nullable=False)
    sweetness = Column(Float, nullable=False)
    uniformity = Column(Float, nullable=False)
    clean_cup = Column(Float, nullable=False)
    cupper_points = Column(Float, nullable=False)
    total_cup_points = Column(Float, nullable=False, index=True)

    # Relationships
    roasting_batch = relationship("RoastingBatch", back_populates="sensory_profile", uselist=False)

    def __repr__(self) -> str:
        return (
            f"<SensoryProfile(id={self.id}, batch_id={self.roasting_batch_id}, "
            f"cup_points={self.total_cup_points})>"
        )
