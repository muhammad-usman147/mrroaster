"""
Roasts API endpoints - CRUD operations for roasting batches.
"""

from fastapi import APIRouter, Depends, HTTPException, Query
from sqlalchemy.orm import Session
from typing import List
from app.database import get_db
from app.schemas import roast as roast_schemas
from app.crud import roasts as roasts_crud

router = APIRouter()


@router.post("/", response_model=roast_schemas.RoastingBatchRead, status_code=201)
def create_roast(
    roast: roast_schemas.RoastingBatchCreate,
    db: Session = Depends(get_db)
):
    """
    Create a new roasting batch record.
    
    **Request Body:**
    - `origin_id`: ID of the coffee origin
    - `roast_date`: Date of roasting (ISO format)
    - `roast_level`: Light/Medium/Dark
    - `charge_temp_c`: Charge temperature
    - `end_temp_c`: End temperature
    - `total_time_min`: Total roast duration
    - `development_time_ratio_pct`: Development phase percentage
    - `rate_of_rise_c_per_min`: Rate of temperature rise
    - `airflow_pct`: Airflow percentage
    - `drum_speed_rpm`: Drum rotation speed
    
    **Returns:** Created roasting batch with ID and timestamps
    """
    try:
        db_roast = roasts_crud.create_roasting_batch(db, roast)
        return db_roast
    except Exception as e:
        raise HTTPException(status_code=400, detail=str(e))


@router.get("/{roast_id}", response_model=roast_schemas.RoastingBatchRead)
def read_roast(roast_id: int, db: Session = Depends(get_db)):
    """
    Get a specific roasting batch by ID.
    
    **Parameters:**
    - `roast_id`: Roasting batch ID
    
    **Returns:** Roasting batch details
    """
    db_roast = roasts_crud.get_roasting_batch(db, roast_id)
    if not db_roast:
        raise HTTPException(status_code=404, detail="Roasting batch not found")
    return db_roast


@router.get("/", response_model=List[roast_schemas.RoastingBatchRead])
def list_roasts(
    skip: int = Query(0, ge=0),
    limit: int = Query(100, ge=1, le=1000),
    db: Session = Depends(get_db)
):
    """
    List all roasting batches with pagination.
    
    **Parameters:**
    - `skip`: Number of records to skip (default: 0)
    - `limit`: Maximum records to return (default: 100, max: 1000)
    
    **Returns:** List of roasting batches
    """
    roasts = roasts_crud.get_roasting_batches(db, skip=skip, limit=limit)
    return roasts


@router.put("/{roast_id}", response_model=roast_schemas.RoastingBatchRead)
def update_roast(
    roast_id: int,
    roast: roast_schemas.RoastingBatchUpdate,
    db: Session = Depends(get_db)
):
    """
    Update a roasting batch.
    
    **Parameters:**
    - `roast_id`: Roasting batch ID
    
    **Request Body:** Fields to update (all optional)
    
    **Returns:** Updated roasting batch
    """
    db_roast = roasts_crud.get_roasting_batch(db, roast_id)
    if not db_roast:
        raise HTTPException(status_code=404, detail="Roasting batch not found")
    
    updated = roasts_crud.update_roasting_batch(db, roast_id, roast)
    return updated


@router.delete("/{roast_id}", status_code=204)
def delete_roast(roast_id: int, db: Session = Depends(get_db)):
    """
    Delete a roasting batch.
    
    **Parameters:**
    - `roast_id`: Roasting batch ID
    
    **Returns:** 204 No Content
    """
    db_roast = roasts_crud.get_roasting_batch(db, roast_id)
    if not db_roast:
        raise HTTPException(status_code=404, detail="Roasting batch not found")
    
    roasts_crud.delete_roasting_batch(db, roast_id)
    return None
