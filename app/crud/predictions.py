"""CRUD operations for prediction records."""
from sqlalchemy.orm import Session
from app.models import Prediction


def create_prediction(
    db: Session,
    roasting_batch_id: int,
    model_id: str,
    prediction_type: str,
    predicted_value: str,
    confidence: float,
) -> Prediction:
    """Create and save a new prediction record."""
    prediction = Prediction(
        roasting_batch_id=roasting_batch_id,
        model_id=model_id,
        prediction_type=prediction_type,
        predicted_value=predicted_value,
        confidence=confidence,
    )
    db.add(prediction)
    db.commit()
    db.refresh(prediction)
    return prediction


def get_prediction(db: Session, prediction_id: int) -> Prediction | None:
    """Retrieve prediction by ID."""
    return db.query(Prediction).filter(Prediction.id == prediction_id).first()


def get_predictions_by_batch(db: Session, roasting_batch_id: int) -> list[Prediction]:
    """Retrieve all predictions for a specific roasting batch."""
    return (
        db.query(Prediction)
        .filter(Prediction.roasting_batch_id == roasting_batch_id)
        .order_by(Prediction.created_at.desc())
        .all()
    )


def get_predictions_by_model(
    db: Session, model_id: str, limit: int = 1000, offset: int = 0
) -> list[Prediction]:
    """Retrieve predictions made by a specific model."""
    return (
        db.query(Prediction)
        .filter(Prediction.model_id == model_id)
        .order_by(Prediction.created_at.desc())
        .limit(limit)
        .offset(offset)
        .all()
    )


def get_predictions_by_type(
    db: Session, prediction_type: str, limit: int = 1000, offset: int = 0
) -> list[Prediction]:
    """Retrieve predictions of a specific type."""
    return (
        db.query(Prediction)
        .filter(Prediction.prediction_type == prediction_type)
        .order_by(Prediction.created_at.desc())
        .limit(limit)
        .offset(offset)
        .all()
    )


def delete_prediction(db: Session, prediction_id: int) -> bool:
    """Delete a prediction record."""
    prediction = db.query(Prediction).filter(Prediction.id == prediction_id).first()
    if not prediction:
        return False

    db.delete(prediction)
    db.commit()
    return True
