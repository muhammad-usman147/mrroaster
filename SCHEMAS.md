# Mr Roaster Data Schemas — Shared Contract Documentation

This document defines all Pydantic schemas that represent the data contract between **Usman's Data & ML Layer** and **Kawash's API & Inference Layer**. 

⚠️ **Important**: Changes to these schemas require agreement between both engineers. Never modify unilaterally.

---

## Overview

### Schema Files Location
- `app/schemas/shared.py` — Enums and shared base schemas
- `app/schemas/roast.py` — Roasting batch input/output schemas
- `app/schemas/predictions.py` — ML prediction schemas

### Core Data Flow
```
RoastingBatchCreate (Kawash receives from frontend)
         ↓
   [Usman's DAL inserts into PostgreSQL]
         ↓
   RoastingBatchRead (Kawash retrieves from DB)
         ↓
   [Kawash sends to ML inference layer]
         ↓
   PredictionResponse (Kawash returns to frontend)
```

---

## Enumerations (shared.py)

All enumeration values are **fixed and must match exactly** between training and inference.

### CoffeeSpecies
```python
class CoffeeSpecies(str, Enum):
    ARABICA = "Arabica"
    ROBUSTA = "Robusta"
```

### RoastLevel
```python
class RoastLevel(str, Enum):
    LIGHT = "Light"
    MEDIUM = "Medium"
    DARK = "Dark"
```

### AltitudeCategory
```python
class AltitudeCategory(str, Enum):
    LOW = "Low"
    MEDIUM = "Medium"
    HIGH = "High"
```

### ProcessingMethod
```python
class ProcessingMethod(str, Enum):
    NATURAL = "Natural"
    WASHED = "Washed"
    PULPED_NATURAL = "Pulped Natural"
    WET_HULLED = "Wet-Hulled"
    HONEY = "Honey"
```

### BrewMethodCategory
```python
class BrewMethodCategory(str, Enum):
    FILTER = "Filter"
    ESPRESSO = "Espresso"
    IMMERSION = "Immersion"
    PERCOLATION = "Percolation"
```

### QualityTier
```python
class QualityTier(str, Enum):
    EXCELLENT = "Excellent"
    GOOD = "Good"
    FAIR = "Fair"
    POOR = "Poor"
```

---

## Shared Base Schemas (shared.py)

### OriginBase
```json
{
  "country": "Honduras",
  "altitude_meters": 1114,
  "altitude_category": "Medium"
}
```

**Fields:**
- `country` (str, 1-100 chars): Country of origin
- `altitude_meters` (int, 0-3000): Altitude in meters above sea level
- `altitude_category` (AltitudeCategory): Categorized altitude (Low/Medium/High)

---

### HarvestBase
```json
{
  "year": 2019,
  "crop_age_years": 6,
  "variety": "Typica",
  "species": "Arabica",
  "color": "Brownish"
}
```

**Fields:**
- `year` (int, 1900-2100): Harvest year
- `crop_age_years` (int, 0-50): Age of coffee plant in years
- `variety` (str, 1-100 chars): Coffee variety (e.g., Typica, Bourbon, Geisha)
- `species` (CoffeeSpecies): Arabica or Robusta
- `color` (str, 1-50 chars): Green bean color (e.g., Brownish, Green, Blue-Green)

---

### RoastProfileBase
```json
{
  "level": "Light",
  "charge_temp_c": 185.1,
  "end_temp_c": 202.7,
  "total_time_min": 9.6,
  "development_time_sec": 78,
  "development_time_ratio_pct": 13.5,
  "rate_of_rise_c_per_min": 10.5,
  "airflow_pct": 60,
  "drum_speed_rpm": 57
}
```

**Fields:**
- `level` (RoastLevel): Light/Medium/Dark
- `charge_temp_c` (float, 150-250°C): Charge temperature in Celsius
- `end_temp_c` (float, 150-250°C): End of roast temperature
- `total_time_min` (float, 1-30 min): Total roast duration
- `development_time_sec` (int, 0-600 sec): Development time (Maillard → first crack)
- `development_time_ratio_pct` (float, 0-100%): Development time as % of total time
- `rate_of_rise_c_per_min` (float, 0-30°C/min): Temperature rise rate
- `airflow_pct` (int, 0-100%): Airflow percentage
- `drum_speed_rpm` (int, 0-100 RPM): Drum speed in rotations per minute

---

### SensoryProfileBase
```json
{
  "aroma": 7.27,
  "flavor": 7.15,
  "aftertaste": 7.25,
  "acidity": 7.36,
  "body": 7.54,
  "balance": 7.14,
  "sweetness": 7.87,
  "uniformity": 9.14,
  "clean_cup": 8.92,
  "cupper_points": 7.18,
  "total_cup_points": 76.82
}
```

**Fields:** All are float values (0-10 for individual attributes, 0-100 for total_cup_points)
- `aroma` — Fragrance and aroma
- `flavor` — Flavor notes
- `aftertaste` — Lingering taste
- `acidity` — Perceived acidity
- `body` — Mouthfeel weight
- `balance` — Flavor balance
- `sweetness` — Sweetness perception
- `uniformity` — Consistency across cups
- `clean_cup` — Absence of defects
- `cupper_points` — Cupper's subjective points (0-10)
- `total_cup_points` — **Target variable for points regression model (0-100)**

**Note:** These follow SCA (Specialty Coffee Association) cupping standards.

---

### GreenBeanQualityBase
```json
{
  "moisture_pct": 11.0,
  "category_1_defects": 0,
  "category_2_defects": 0
}
```

**Fields:**
- `moisture_pct` (float, 0-20%): Green bean moisture percentage
- `category_1_defects` (int, ≥0): Count of critical defects
- `category_2_defects` (int, ≥0): Count of non-critical defects

---

### BrewBase
```json
{
  "method_category": "Filter",
  "drink": "Drip Coffee"
}
```

**Fields:**
- `method_category` (BrewMethodCategory): Broad brew category
- `drink` (str, 1-100 chars): Specific drink type (e.g., "Drip Coffee", "Espresso Shot", "French Press")

---

## Roasting Batch Schemas (roast.py)

### RoastingBatchCreate (Write)
Complete input schema for creating a new roasting batch record. Used when loading the dataset.

**Structure:**
```json
{
  "origin": { /* OriginBase */ },
  "harvest": { /* HarvestBase */ },
  "roast_profile": { /* RoastProfileBase */ },
  "sensory_profile": { /* SensoryProfileBase or null */ },
  "green_bean_quality": { /* GreenBeanQualityBase */ },
  "brew": { /* BrewBase */ },
  "quality_tier": "Good"
}
```

**Usage:** Kawash receives roast records from the frontend and validates against this schema before Usman's DAL persists them.

---

### RoastingBatchRead (Read)
Complete output schema when retrieving a roasting batch from the database.

**Structure:**
```json
{
  "id": 1,
  "origin": { /* OriginBase */ },
  "harvest": { /* HarvestBase */ },
  "roast_profile": { /* RoastProfileBase */ },
  "sensory_profile": { /* SensoryProfileBase or null */ },
  "green_bean_quality": { /* GreenBeanQualityBase */ },
  "brew": { /* BrewBase */ },
  "quality_tier": "Good",
  "created_at": "2026-04-25T12:30:45.123456Z",
  "updated_at": "2026-04-25T12:30:45.123456Z"
}
```

**Usage:** Kawash retrieves roasting batches from the DB using Usman's CRUD functions and gets back this schema.

---

### RoastingBatchUpdate (Partial Update)
Partial update schema for modifying existing records (e.g., after manual quality reassessment).

**Structure:**
```json
{
  "quality_tier": "Excellent",
  "sensory_profile": { /* optional SensoryProfileBase */ }
}
```

**All fields are optional.** Only provide fields to update.

---

## Prediction Schemas (predictions.py)

### PredictionRequest
```json
{
  "roasting_batch_id": 1,
  "prediction_type": "quality_tier",
  "model_id": null
}
```

**Fields:**
- `roasting_batch_id` (int): ID of the roasting batch to analyze
- `prediction_type` (Literal): One of `"quality_tier"` or `"cupper_points"`
- `model_id` (str or null): Specific model version (e.g., `"quality_tier_v1.0"`). If null, uses active model.

**Usage:** Kawash's `/predict` endpoint receives this and calls Usman's inference layer.

---

### PredictionResponse
Generic prediction response schema.

```json
{
  "id": 1,
  "roasting_batch_id": 1,
  "model_id": "quality_tier_v1.0",
  "prediction_type": "quality_tier",
  "predicted_value": "Good",
  "confidence": 0.87,
  "created_at": "2026-04-25T12:30:45.123456Z"
}
```

**Fields:**
- `id` (int): Database prediction record ID
- `roasting_batch_id` (int): Associated roasting batch
- `model_id` (str): Model that made the prediction (e.g., `"quality_tier_v1.0"`)
- `prediction_type` (str): Type of prediction (`"quality_tier"` or `"cupper_points"`)
- `predicted_value` (str or float): Prediction value (quality tier as string, points as float)
- `confidence` (float, 0-1): Prediction confidence score
- `created_at` (datetime): ISO timestamp of prediction

---

### QualityPredictionResponse (Specific)
Specific response for quality tier predictions (convenience schema for Kawash).

```json
{
  "quality_tier": "Good",
  "confidence": 0.87,
  "model_version": "quality_tier_v1.0"
}
```

---

### CupperPointsPredictionResponse (Specific)
Specific response for cupper points predictions (convenience schema for Kawash).

```json
{
  "predicted_points": 78.5,
  "confidence": 0.82,
  "model_version": "cupper_points_v1.0"
}
```

---

## Integration Checklist for Kawash

When integrating these schemas into your API routes:

- [ ] Validate all incoming requests against `RoastingBatchCreate`
- [ ] Store all responses as `RoastingBatchRead` (with timestamps)
- [ ] Return predictions using `PredictionResponse` or specific schemas
- [ ] Ensure all enum values match exactly (e.g., `"Light"` not `"light"`)
- [ ] Sensory profiles are optional on input but should be persisted
- [ ] All datetime fields use ISO 8601 format (auto-handled by Pydantic)
- [ ] Float validation ranges are enforced (e.g., 0-10 for sensory scores)
- [ ] Confidence scores in predictions are floats 0-1

---

## Version History

| Version | Date | Changes | Author |
|---------|------|---------|--------|
| 1.0 | 2026-04-25 | Initial schema definitions | Usman |

---

## Questions or Changes?

Contact: Usman (Data & ML Engineer) — Any schema changes must be discussed and approved by both Usman and Kawash.
