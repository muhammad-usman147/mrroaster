"""CRUD operations for roasting batch data."""
from sqlalchemy.orm import Session
from sqlalchemy import and_
from app.models import (
    RoastingBatch,
    Origin,
    Harvest,
    RoastProfile,
    SensoryProfile,
)
from app.schemas.roast import (
    RoastingBatchCreate,
    RoastingBatchUpdate,
)


def create_origin(db: Session, country: str, altitude_meters: int, altitude_category: str) -> Origin:
    """Create and save a new origin record."""
    origin = Origin(
        country=country,
        altitude_meters=altitude_meters,
        altitude_category=altitude_category,
    )
    db.add(origin)
    db.commit()
    db.refresh(origin)
    return origin


def get_origin(db: Session, origin_id: int) -> Origin | None:
    """Retrieve origin by ID."""
    return db.query(Origin).filter(Origin.id == origin_id).first()


def get_origins_by_country(db: Session, country: str, limit: int = 100) -> list[Origin]:
    """Retrieve all origins from a specific country."""
    return db.query(Origin).filter(Origin.country == country).limit(limit).all()


def get_all_origins(db: Session) -> list[Origin]:
    """Retrieve all origins."""
    return db.query(Origin).all()


def create_roasting_batch(db: Session, roast_data: RoastingBatchCreate) -> RoastingBatch:
    """
    Create a complete roasting batch with all related records.
    
    This function handles the normalized schema — creates Origin, Harvest, 
    RoastProfile, and SensoryProfile records, then links them to RoastingBatch.
    """
    # Create or get origin
    origin = db.query(Origin).filter(
        and_(
            Origin.country == roast_data.origin.country,
            Origin.altitude_meters == roast_data.origin.altitude_meters,
        )
    ).first()
    
    if not origin:
        origin = Origin(
            country=roast_data.origin.country,
            altitude_meters=roast_data.origin.altitude_meters,
            altitude_category=roast_data.origin.altitude_category,
        )
        db.add(origin)
        db.flush()

    # Create harvest
    harvest = Harvest(
        year=roast_data.harvest.year,
        crop_age_years=roast_data.harvest.crop_age_years,
        variety=roast_data.harvest.variety,
        species=roast_data.harvest.species,
        color=roast_data.harvest.color,
    )
    db.add(harvest)
    db.flush()

    # Create roast profile
    roast_profile = RoastProfile(
        level=roast_data.roast_profile.level,
        charge_temp_c=roast_data.roast_profile.charge_temp_c,
        end_temp_c=roast_data.roast_profile.end_temp_c,
        total_time_min=roast_data.roast_profile.total_time_min,
        development_time_sec=roast_data.roast_profile.development_time_sec,
        development_time_ratio_pct=roast_data.roast_profile.development_time_ratio_pct,
        rate_of_rise_c_per_min=roast_data.roast_profile.rate_of_rise_c_per_min,
        airflow_pct=roast_data.roast_profile.airflow_pct,
        drum_speed_rpm=roast_data.roast_profile.drum_speed_rpm,
    )
    db.add(roast_profile)
    db.flush()

    # Create sensory profile (if provided)
    sensory_profile = None
    if roast_data.sensory_profile:
        sensory_profile = SensoryProfile(
            aroma=roast_data.sensory_profile.aroma,
            flavor=roast_data.sensory_profile.flavor,
            aftertaste=roast_data.sensory_profile.aftertaste,
            acidity=roast_data.sensory_profile.acidity,
            body=roast_data.sensory_profile.body,
            balance=roast_data.sensory_profile.balance,
            sweetness=roast_data.sensory_profile.sweetness,
            uniformity=roast_data.sensory_profile.uniformity,
            clean_cup=roast_data.sensory_profile.clean_cup,
            cupper_points=roast_data.sensory_profile.cupper_points,
            total_cup_points=roast_data.sensory_profile.total_cup_points,
        )
        db.add(sensory_profile)
        db.flush()

    # Create main roasting batch
    roasting_batch = RoastingBatch(
        origin_id=origin.id,
        harvest_id=harvest.id,
        roast_profile_id=roast_profile.id,
        sensory_profile_id=sensory_profile.id if sensory_profile else None,
        processing_method=roast_data.processing.method,
        green_bean_moisture_pct=roast_data.green_bean_quality.moisture_pct,
        green_bean_category_1_defects=roast_data.green_bean_quality.category_1_defects,
        green_bean_category_2_defects=roast_data.green_bean_quality.category_2_defects,
        brew_method_category=roast_data.brew.method_category,
        brew_drink=roast_data.brew.drink,
        quality_tier=roast_data.quality_tier,
    )
    
    db.add(roasting_batch)
    db.commit()
    db.refresh(roasting_batch)
    return roasting_batch


def get_roasting_batch(db: Session, batch_id: int) -> RoastingBatch | None:
    """Retrieve roasting batch by ID with all relationships."""
    return (
        db.query(RoastingBatch)
        .filter(RoastingBatch.id == batch_id)
        .first()
    )


def get_roasting_batches_by_quality_tier(
    db: Session, tier: str, limit: int = 100, offset: int = 0
) -> list[RoastingBatch]:
    """Retrieve roasting batches filtered by quality tier."""
    return (
        db.query(RoastingBatch)
        .filter(RoastingBatch.quality_tier == tier)
        .limit(limit)
        .offset(offset)
        .all()
    )


def get_roasting_batches_by_roast_level(
    db: Session, level: str, limit: int = 100, offset: int = 0
) -> list[RoastingBatch]:
    """Retrieve roasting batches filtered by roast level."""
    return (
        db.query(RoastingBatch)
        .join(RoastProfile, RoastingBatch.roast_profile_id == RoastProfile.id)
        .filter(RoastProfile.level == level)
        .limit(limit)
        .offset(offset)
        .all()
    )


def get_roasting_batches_by_origin(
    db: Session, country: str, limit: int = 100, offset: int = 0
) -> list[RoastingBatch]:
    """Retrieve roasting batches filtered by origin country."""
    return (
        db.query(RoastingBatch)
        .join(Origin, RoastingBatch.origin_id == Origin.id)
        .filter(Origin.country == country)
        .limit(limit)
        .offset(offset)
        .all()
    )


def get_all_roasting_batches(db: Session, limit: int = 1000) -> list[RoastingBatch]:
    """Retrieve all roasting batches."""
    return db.query(RoastingBatch).limit(limit).all()


def get_roasting_batches_count(db: Session) -> int:
    """Get total count of roasting batches."""
    return db.query(RoastingBatch).count()


def update_roasting_batch(
    db: Session, batch_id: int, update_data: RoastingBatchUpdate
) -> RoastingBatch | None:
    """Update roasting batch (supports partial updates)."""
    batch = db.query(RoastingBatch).filter(RoastingBatch.id == batch_id).first()
    if not batch:
        return None

    update_dict = update_data.model_dump(exclude_unset=True)

    # Handle sensory profile updates
    if "sensory_profile" in update_dict and update_dict["sensory_profile"]:
        sensory_data = update_dict.pop("sensory_profile")
        if batch.sensory_profile:
            for key, value in sensory_data.model_dump().items():
                setattr(batch.sensory_profile, key, value)
        else:
            sensory = SensoryProfile(
                roasting_batch_id=batch.id,
                **sensory_data.model_dump(),
            )
            db.add(sensory)

    # Update other fields
    for key, value in update_dict.items():
        setattr(batch, key, value)

    db.commit()
    db.refresh(batch)
    return batch


def delete_roasting_batch(db: Session, batch_id: int) -> bool:
    """Delete roasting batch and all related records (cascade handled by ORM)."""
    batch = db.query(RoastingBatch).filter(RoastingBatch.id == batch_id).first()
    if not batch:
        return False

    db.delete(batch)
    db.commit()
    return True
