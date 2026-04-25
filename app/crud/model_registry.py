"""CRUD operations for ML model registry."""
from sqlalchemy.orm import Session
from sqlalchemy import JSON
from datetime import datetime
from app.models import MLModel


def register_model(
    db: Session,
    model_id: str,
    model_type: str,
    prediction_type: str,
    version: str,
    metrics: dict,
    input_features: list,
    output_schema: dict,
    dependencies: dict,
    trained_at: datetime,
    file_path: str,
) -> MLModel:
    """Register a new trained model in the registry."""
    model = MLModel(
        id=model_id,
        model_type=model_type,
        prediction_type=prediction_type,
        version=version,
        metrics=metrics,
        input_features=input_features,
        output_schema=output_schema,
        dependencies=dependencies,
        trained_at=trained_at,
        file_path=file_path,
        is_active=0,
    )
    db.add(model)
    db.commit()
    db.refresh(model)
    return model


def get_model_metadata(db: Session, model_id: str) -> MLModel | None:
    """Retrieve model metadata by ID."""
    return db.query(MLModel).filter(MLModel.id == model_id).first()


def list_models(db: Session, prediction_type: str | None = None) -> list[MLModel]:
    """List all registered models, optionally filtered by prediction type."""
    query = db.query(MLModel)
    if prediction_type:
        query = query.filter(MLModel.prediction_type == prediction_type)
    return query.order_by(MLModel.trained_at.desc()).all()


def list_active_models(db: Session) -> list[MLModel]:
    """List all active models."""
    return db.query(MLModel).filter(MLModel.is_active == 1).all()


def get_active_model(db: Session, prediction_type: str) -> MLModel | None:
    """Get the currently active model for a specific prediction type."""
    return (
        db.query(MLModel)
        .filter(
            (MLModel.prediction_type == prediction_type) & (MLModel.is_active == 1)
        )
        .first()
    )


def activate_model(db: Session, model_id: str) -> bool:
    """Activate a model (deactivates others for same prediction type)."""
    model = db.query(MLModel).filter(MLModel.id == model_id).first()
    if not model:
        return False

    # Deactivate all models of the same prediction type
    db.query(MLModel).filter(MLModel.prediction_type == model.prediction_type).update(
        {MLModel.is_active: 0}
    )

    # Activate the specified model
    model.is_active = 1
    db.commit()
    return True


def deactivate_model(db: Session, model_id: str) -> bool:
    """Deactivate a model."""
    model = db.query(MLModel).filter(MLModel.id == model_id).first()
    if not model:
        return False

    model.is_active = 0
    db.commit()
    return True


def delete_model_metadata(db: Session, model_id: str) -> bool:
    """Delete model metadata from registry (does not delete actual model files)."""
    model = db.query(MLModel).filter(MLModel.id == model_id).first()
    if not model:
        return False

    db.delete(model)
    db.commit()
    return True


def update_model_metrics(db: Session, model_id: str, new_metrics: dict) -> MLModel | None:
    """Update model metrics after evaluation."""
    model = db.query(MLModel).filter(MLModel.id == model_id).first()
    if not model:
        return None

    model.metrics = new_metrics
    db.commit()
    db.refresh(model)
    return model
