"""Roast Profile ORM model."""
from sqlalchemy import Column, Integer, Float, ForeignKey, Index
from sqlalchemy.orm import relationship
from app.database import Base


class RoastProfile(Base):
    """Roast parameters model — temperatures, timing, airflow, drum speed."""

    __tablename__ = "roast_profiles"

    id = Column(Integer, primary_key=True, index=True)
    roasting_batch_id = Column(Integer, ForeignKey("roasting_batches.id"), nullable=False, unique=True)
    
    level = Column(String(50), nullable=False, index=True)
    charge_temp_c = Column(Float, nullable=False)
    end_temp_c = Column(Float, nullable=False)
    total_time_min = Column(Float, nullable=False)
    development_time_sec = Column(Integer, nullable=False)
    development_time_ratio_pct = Column(Float, nullable=False)
    rate_of_rise_c_per_min = Column(Float, nullable=False)
    airflow_pct = Column(Integer, nullable=False)
    drum_speed_rpm = Column(Integer, nullable=False)

    # Relationships
    roasting_batch = relationship("RoastingBatch", back_populates="roast_profile", uselist=False)

    __table_args__ = (
        Index("ix_roast_profiles_level", "level"),
    )

    def __repr__(self) -> str:
        return (
            f"<RoastProfile(id={self.id}, batch_id={self.roasting_batch_id}, "
            f"level={self.level}, time={self.total_time_min}min)>"
        )
