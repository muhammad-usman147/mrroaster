# Mr Roaster — AI-Powered Coffee Roasting Analysis Engine

Backend ML pipeline for analyzing coffee roasting parameters, predicting quality scores, and recommending roast profiles using scikit-learn and XGBoost models.

## Overview

Mr Roaster is a pure backend engine that ingests structured coffee roasting data and returns:
- **Quality predictions** (Excellent/Good/Fair/Poor)
- **Cupper points estimation** (0-100 scale)
- **Origin clustering analysis** (unsupervised learning)

Built with **Python (FastAPI)**, **PostgreSQL**, and **ML models (XGBoost/scikit-learn)**.

## Project Structure

```
MrRoaster/
├── app/                          # FastAPI application
│   ├── schemas/                  # Pydantic data contracts (shared with frontend)
│   ├── models/                   # SQLAlchemy ORM models
│   ├── crud/                     # Data access layer (Usman's responsibility)
│   ├── api/                      # Route handlers (Kawash's responsibility)
│   ├── services/                 # Business logic services
│   ├── config.py                 # Configuration settings
│   └── database.py               # Database connection
│
├── ml/                           # ML pipeline (Usman's responsibility)
│   ├── data/                     # Data loading & preprocessing
│   ├── training/                 # Model training & evaluation
│   ├── registry/                 # Model persistence & versioning
│   ├── inference/                # Model inference layer
│   └── models/                   # Trained model artifacts
│
├── alembic/                      # Database migrations
├── data/                         # Data directory (raw, processed, splits)
├── scripts/                      # Utility scripts (training, loading, etc.)
├── tests/                        # Unit and integration tests
├── reports/                      # Model evaluation reports
│
├── pyproject.toml                # Project metadata and dependencies
├── requirements.txt              # Pinned package versions
├── .env                          # Environment variables (DO NOT COMMIT)
├── SCHEMAS.md                    # Data schema documentation
└── README.md                     # This file
```

## Setup Instructions

### Prerequisites
- Python 3.10+
- PostgreSQL 12+
- Git

### 1. Clone & Setup Environment

```bash
cd MrRoaster
python -m venv venv
source venv/bin/activate  # Windows: venv\Scripts\activate
pip install -r requirements.txt
```

### 2. Configure Database

Edit `.env` with your PostgreSQL connection string:
```
DATABASE_URL=postgresql://user:password@localhost:5432/mrroaster_db
```

Create the database:
```bash
createdb mrroaster_db  # or use your preferred PostgreSQL tool
```

### 3. Initialize Database & Load Dataset

```bash
# Run migrations
alembic upgrade head

# Load the 5,000-record coffee dataset
python scripts/load_dataset.py

# Verify data loaded
python -c "from app.crud.roasts import get_roasting_batches_count; print(f'Loaded {get_roasting_batches_count()} roasts')"
```

### 4. Train Models

```bash
# Prepare training data (preprocessing, splits, feature engineering)
python scripts/prepare_training_data.py

# Train all 3 models (quality classifier, points regressor, origin clustering)
python scripts/train_all_models.py

# Generate evaluation reports
python scripts/generate_evaluation_reports.py
```

### 5. Run API Server (Kawash)

```bash
uvicorn app.main:app --reload --host 0.0.0.0 --port 8000
```

Navigate to http://localhost:8000/docs for interactive API documentation.

## Data Schemas

See [SCHEMAS.md](SCHEMAS.md) for complete data contract documentation including:
- All enumerations (RoastLevel, QualityTier, ProcessingMethod, etc.)
- Input schemas (RoastingBatchCreate)
- Output schemas (RoastingBatchRead, PredictionResponse)
- Integration guidelines for frontend

## Team Responsibilities

### Usman — Data & ML Engineer
- Data loading, cleaning, feature engineering
- SQLAlchemy ORM schema design + Alembic migrations
- Data Access Layer (CRUD operations, queries)
- ML model training (XGBoost, K-Means)
- Model evaluation, hyperparameter tuning
- Pydantic schema definitions (shared with Kawash)

### Kawash — API & Inference Engineer
- FastAPI route implementation
- ML model inference service
- API documentation (OpenAPI/Swagger)
- Error handling, authentication, CORS
- Integration testing
- Consumption of Usman's models + schemas

## Key Models

| Model | Type | Target | Metrics |
|-------|------|--------|---------|
| Quality Tier | XGBoost Classifier | QualityTier (Excellent/Good/Fair/Poor) | Accuracy >75%, F1 >0.70 |
| Cupper Points | XGBoost Regressor | total_cup_points (0-100) | R² >0.60, RMSE <5 |
| Origin Clustering | K-Means + PCA | Unsupervised grouping | Meaningful cluster profiles |

All models are serialized to disk and loaded into memory at app startup for low-latency inference.

## Dataset

5,000 synthetic coffee roasting records with:
- **Origin**: Country, altitude, altitude category
- **Harvest**: Year, crop age, variety, species, color
- **Roast**: Level, temperatures, timing, airflow, drum speed
- **Sensory**: Aroma, flavor, body, acidity, balance, sweetness, uniformity, clean cup, total points
- **Green Bean Quality**: Moisture %, defect counts
- **Brew**: Method category, drink type
- **Quality Tier**: Excellent/Good/Fair/Poor (classification target)

## API Endpoints (Kawash's Responsibility)

| Method | Path | Input | Output |
|--------|------|-------|--------|
| POST | `/analyze` | RoastingBatchCreate | Quality score + tier + sensory breakdown |
| POST | `/predict` | PredictionRequest | PredictionResponse |
| POST | `/recommend` | Origin + target flavor | Roast level + parameters |
| GET | `/origins` | Country filter (opt) | Quality stats by origin |
| POST | `/brew-pairing` | Roast level + drink type | Compatibility score + suggestions |
| POST | `/batch` | Array of roasts | Bulk analysis results |

## Testing

```bash
# Run unit tests
pytest tests/unit -v

# Run integration tests
pytest tests/integration -v

# Run with coverage
pytest tests --cov=app --cov=ml
```

## Logging

All application logs are written to `logs/app.log`. Severity level controlled by `LOG_LEVEL` in `.env`.

## Contributing

1. Create feature branch: `git checkout -b feature/your-feature`
2. Make changes and test: `pytest`
3. Format code: `black . && isort .`
4. Commit: `git commit -m "description"`
5. Push: `git push origin feature/your-feature`
6. Open pull request

## Documentation

- [SCHEMAS.md](SCHEMAS.md) — Data schema documentation
- `alembic/versions/` — Database migration history
- `reports/` — Model evaluation reports
- `ml/training/` — Training scripts with inline documentation

## Troubleshooting

### "Module not found" errors
```bash
pip install -r requirements.txt
export PYTHONPATH="${PYTHONPATH}:$(pwd)"
```

### PostgreSQL connection failed
```bash
# Check PostgreSQL is running
psql -U postgres -d mrroaster_db -c "SELECT 1;"

# Verify DATABASE_URL in .env
cat .env | grep DATABASE_URL
```

### Models not loading
```bash
# Verify model registry
cat ml/models/registry.json

# Check model files exist
ls -la ml/models/*.pkl
```

## License

MIT

## Contact

- **Usman** (Data & ML): usman@mrroaster.ai
- **Kawash** (API & Inference): kawash@mrroaster.ai
