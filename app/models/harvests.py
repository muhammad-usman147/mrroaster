"""Harvest ORM model."""
from sqlalchemy import Column, Integer, String, ForeignKey
from sqlalchemy.orm import relationship
from app.database import Base


class Harvest(Base):
    """Harvest information model — variety, species, year, and plant age."""

    __tablename__ = "harvests"

    id = Column(Integer, primary_key=True, index=True)
    roasting_batch_id = Column(Integer, ForeignKey("roasting_batches.id"), nullable=False, unique=True)
    
    year = Column(Integer, nullable=False, index=True)
    crop_age_years = Column(Integer, nullable=False)
    variety = Column(String(100), nullable=False, index=True)
    species = Column(String(50), nullable=False)
    color = Column(String(50), nullable=False)

    # Relationships
    roasting_batch = relationship("RoastingBatch", back_populates="harvest", uselist=False)

    def __repr__(self) -> str:
        return (
            f"<Harvest(id={self.id}, batch_id={self.roasting_batch_id}, "
            f"variety={self.variety}, year={self.year})>"
        )
