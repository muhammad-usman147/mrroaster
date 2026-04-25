"""Origin ORM model."""
from sqlalchemy import Column, Integer, String, Index
from app.database import Base


class Origin(Base):
    """Coffee origin model — country, altitude, and geographic classification."""

    __tablename__ = "origins"

    id = Column(Integer, primary_key=True, index=True)
    country = Column(String(100), nullable=False, index=True)
    altitude_meters = Column(Integer, nullable=False)
    altitude_category = Column(String(50), nullable=False)

    __table_args__ = (
        Index("ix_origins_country_altitude", "country", "altitude_meters"),
    )

    def __repr__(self) -> str:
        return f"<Origin(id={self.id}, country={self.country}, altitude={self.altitude_meters}m)>"
