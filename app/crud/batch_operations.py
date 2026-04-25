"""Batch operations and bulk utilities for data access."""
from sqlalchemy.orm import Session
from typing import List
import pandas as pd
from app.models import RoastingBatch
from app.schemas.roast import RoastingBatchCreate
from app.crud.roasts import create_roasting_batch


def bulk_insert_roasting_batches(
    db: Session, roast_records: List[RoastingBatchCreate]
) -> int:
    """
    Bulk insert multiple roasting batch records.
    
    Returns count of records successfully inserted.
    """
    count = 0
    for record in roast_records:
        try:
            create_roasting_batch(db, record)
            count += 1
        except Exception as e:
            # Log error but continue with next record
            print(f"Error inserting record: {e}")
            continue

    return count


def export_roasting_batches_to_df(
    db: Session, limit: int = 10000, offset: int = 0
) -> pd.DataFrame:
    """
    Export roasting batches to pandas DataFrame for ML processing.
    
    Returns flattened DataFrame with all relevant features.
    """
    batches = (
        db.query(RoastingBatch)
        .limit(limit)
        .offset(offset)
        .all()
    )

    # Flatten nested data into a single DataFrame
    data = []
    for batch in batches:
        row = {
            # Origin
            "origin_id": batch.origin_id,
            "country": batch.origin.country if batch.origin else None,
            "altitude_meters": batch.origin.altitude_meters if batch.origin else None,
            "altitude_category": batch.origin.altitude_category if batch.origin else None,
            # Harvest
            "harvest_year": batch.harvest.year if batch.harvest else None,
            "crop_age_years": batch.harvest.crop_age_years if batch.harvest else None,
            "variety": batch.harvest.variety if batch.harvest else None,
            "species": batch.harvest.species if batch.harvest else None,
            "bean_color": batch.harvest.color if batch.harvest else None,
            # Processing
            "processing_method": batch.processing_method,
            # Roast Profile
            "roast_level": batch.roast_profile.level if batch.roast_profile else None,
            "charge_temp_c": batch.roast_profile.charge_temp_c if batch.roast_profile else None,
            "end_temp_c": batch.roast_profile.end_temp_c if batch.roast_profile else None,
            "total_time_min": batch.roast_profile.total_time_min if batch.roast_profile else None,
            "development_time_sec": batch.roast_profile.development_time_sec if batch.roast_profile else None,
            "development_time_ratio_pct": batch.roast_profile.development_time_ratio_pct if batch.roast_profile else None,
            "rate_of_rise_c_per_min": batch.roast_profile.rate_of_rise_c_per_min if batch.roast_profile else None,
            "airflow_pct": batch.roast_profile.airflow_pct if batch.roast_profile else None,
            "drum_speed_rpm": batch.roast_profile.drum_speed_rpm if batch.roast_profile else None,
            # Sensory
            "aroma": batch.sensory_profile.aroma if batch.sensory_profile else None,
            "flavor": batch.sensory_profile.flavor if batch.sensory_profile else None,
            "aftertaste": batch.sensory_profile.aftertaste if batch.sensory_profile else None,
            "acidity": batch.sensory_profile.acidity if batch.sensory_profile else None,
            "body": batch.sensory_profile.body if batch.sensory_profile else None,
            "balance": batch.sensory_profile.balance if batch.sensory_profile else None,
            "sweetness": batch.sensory_profile.sweetness if batch.sensory_profile else None,
            "uniformity": batch.sensory_profile.uniformity if batch.sensory_profile else None,
            "clean_cup": batch.sensory_profile.clean_cup if batch.sensory_profile else None,
            "cupper_points": batch.sensory_profile.cupper_points if batch.sensory_profile else None,
            "total_cup_points": batch.sensory_profile.total_cup_points if batch.sensory_profile else None,
            # Green Bean Quality
            "green_bean_moisture_pct": batch.green_bean_moisture_pct,
            "category_1_defects": batch.green_bean_category_1_defects,
            "category_2_defects": batch.green_bean_category_2_defects,
            # Brew
            "brew_method_category": batch.brew_method_category,
            "brew_drink": batch.brew_drink,
            # Target
            "quality_tier": batch.quality_tier,
        }
        data.append(row)

    return pd.DataFrame(data)


def get_training_dataset(
    db: Session, filter_quality_tiers: List[str] | None = None, limit: int = 10000
) -> pd.DataFrame:
    """
    Get balanced training dataset with optional quality tier filtering.
    
    Returns DataFrame suitable for ML model training.
    """
    if filter_quality_tiers:
        query = db.query(RoastingBatch).filter(
            RoastingBatch.quality_tier.in_(filter_quality_tiers)
        )
    else:
        query = db.query(RoastingBatch)

    df = export_roasting_batches_to_df(db)
    
    # Drop rows with missing critical values
    critical_cols = [
        "roast_level",
        "charge_temp_c",
        "total_cup_points",
        "quality_tier",
    ]
    df = df.dropna(subset=critical_cols)

    return df.head(limit)


def get_statistics_by_origin(db: Session) -> dict:
    """
    Get summary statistics by origin country.
    
    Returns dict with statistics for each country.
    """
    batches = db.query(RoastingBatch).all()
    
    stats = {}
    for batch in batches:
        country = batch.origin.country if batch.origin else "Unknown"
        
        if country not in stats:
            stats[country] = {
                "count": 0,
                "avg_altitude": 0,
                "avg_cup_points": 0,
                "quality_tiers": {},
                "roast_levels": {},
            }
        
        stats[country]["count"] += 1
        stats[country]["avg_altitude"] = (
            batch.origin.altitude_meters if batch.origin else 0
        )
        
        if batch.sensory_profile:
            stats[country]["avg_cup_points"] = batch.sensory_profile.total_cup_points
        
        # Count quality tiers
        tier = batch.quality_tier
        stats[country]["quality_tiers"][tier] = (
            stats[country]["quality_tiers"].get(tier, 0) + 1
        )
        
        # Count roast levels
        level = batch.roast_profile.level if batch.roast_profile else "Unknown"
        stats[country]["roast_levels"][level] = (
            stats[country]["roast_levels"].get(level, 0) + 1
        )
    
    return stats
