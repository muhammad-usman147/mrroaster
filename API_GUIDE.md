# 🚀 Mr Roaster ML Backend - API Guide & Integration Documentation

## Overview

This is the **FastAPI backend** for Mr Roaster ML pipeline. It exposes REST endpoints for:
- ☕ **Roasting batch management** (CRUD operations)
- 🔮 **ML predictions** (quality tier, cup points)
- 📊 **Model status & information**

Perfect for integration with **React UI** or other frontends.

---

## 🎯 Quick Start

### 1. Start the Server

```bash
cd c:\Users\Nutzer\Desktop\MrRoaster

# Install dependencies
pip install -r requirements.txt

# Run the FastAPI server
python -m uvicorn app.main:app --reload --host 0.0.0.0 --port 8000
```

**Output:**
```
INFO:     Uvicorn running on http://0.0.0.0:8000
INFO:     Application startup complete
INFO:     Uvicorn running on http://0.0.0.0:8000/docs (Swagger UI)
```

### 2. Access the API

- **API Docs**: http://localhost:8000/docs (interactive Swagger UI)
- **ReDoc**: http://localhost:8000/redoc (alternative documentation)
- **Health Check**: http://localhost:8000/ (status endpoint)

---

## 📡 API Endpoints

### Base URL
```
http://localhost:8000/api
```

---

## 1️⃣ **Roasts Endpoints** (`/api/roasts`)

### ✅ Create Roasting Batch
```
POST /api/roasts/
Content-Type: application/json

{
  "origin": {
    "country": "Honduras",
    "altitude_meters": 1114,
    "altitude_category": "Medium"
  },
  "harvest": {
    "year": 2024,
    "crop_age_years": 1,
    "variety": "Bourbon",
    "species": "Arabica",
    "color": "Greenish"
  },
  "processing": {
    "method": "Washed"
  },
  "roast_profile": {
    "level": "Medium",
    "charge_temp_c": 200.0,
    "end_temp_c": 215.0,
    "total_time_min": 11.5,
    "development_time_sec": 75,
    "development_time_ratio_pct": 15.5,
    "rate_of_rise_c_per_min": 8.5,
    "airflow_pct": 65,
    "drum_speed_rpm": 45
  },
  "sensory_profile": {
    "aroma": 7.5,
    "flavor": 7.2,
    "aftertaste": 7.1,
    "acidity": 7.4,
    "body": 7.6,
    "balance": 7.3,
    "sweetness": 7.8,
    "uniformity": 9.0,
    "clean_cup": 9.0,
    "cupper_points": 7.3,
    "total_cup_points": 78.9
  },
  "green_bean_quality": {
    "moisture_pct": 11.5,
    "category_1_defects": 1,
    "category_2_defects": 2
  },
  "brew": {
    "method_category": "Filter",
    "drink": "Drip Coffee"
  },
  "quality_tier": "Good"
}
```

**Response:**
```json
{
  "id": 1,
  "origin": {...},
  "harvest": {...},
  "processing": {...},
  "roast_profile": {...},
  "sensory_profile": {...},
  "green_bean_quality": {...},
  "brew": {...},
  "quality_tier": "Good",
  "created_at": "2026-04-25T10:30:00Z",
  "updated_at": "2026-04-25T10:30:00Z"
}
```

**Status**: `201 Created`

---

### 📖 Get Single Roasting Batch
```
GET /api/roasts/{roast_id}
```

**Example:** `GET /api/roasts/1`

**Response:** Same as create response

**Status**: `200 OK` or `404 Not Found`

---

### 📚 List All Roasting Batches
```
GET /api/roasts/?skip=0&limit=100
```

**Query Parameters:**
- `skip` (int): Number of records to skip (default: 0)
- `limit` (int): Max records to return (default: 100, max: 1000)

**Response:**
```json
[
  {roast_batch_1},
  {roast_batch_2},
  ...
]
```

**Status**: `200 OK`

---

### ✏️ Update Roasting Batch
```
PUT /api/roasts/{roast_id}
Content-Type: application/json

{
  "roast_profile": {
    "level": "Medium-Dark",
    "end_temp_c": 220.0,
    ...
  }
}
```

**Note:** All fields are optional. Only provide fields you want to update.

**Status**: `200 OK`

---

### 🗑️ Delete Roasting Batch
```
DELETE /api/roasts/{roast_id}
```

**Status**: `204 No Content`

---

## 2️⃣ **Predictions Endpoints** (`/api/predictions`)

### 🔮 Get Quality Prediction
```
POST /api/predictions/predict
Content-Type: application/json

{
  "origin": {
    "country": "Ethiopia",
    "altitude_meters": 1800,
    "altitude_category": "High"
  },
  "harvest": {
    "year": 2024,
    "crop_age_years": 1,
    "variety": "Yirgacheffe",
    "species": "Arabica",
    "color": "Greenish"
  },
  "processing": {
    "method": "Washed"
  },
  "roast_profile": {
    "level": "Light",
    "charge_temp_c": 195.0,
    "end_temp_c": 202.0,
    "total_time_min": 10.0,
    "development_time_sec": 65,
    "development_time_ratio_pct": 13.5,
    "rate_of_rise_c_per_min": 9.5,
    "airflow_pct": 70,
    "drum_speed_rpm": 50
  },
  "sensory_profile": null,
  "green_bean_quality": {
    "moisture_pct": 11.0,
    "category_1_defects": 0,
    "category_2_defects": 0
  },
  "brew": {
    "method_category": "Filter",
    "drink": "Chemex"
  },
  "quality_tier": "Excellent"
}
```

**Response:**
```json
{
  "predicted_cup_points": 82.3,
  "quality_tier": "Excellent",
  "confidence": 0.85,
  "explanation": [
    "Roast level: Light",
    "Development time ratio: 13.5%",
    "Rate of rise: 9.5°C/min",
    "Airflow: 70%"
  ],
  "recommendations": [
    "Maintain current roast profile for optimal results"
  ],
  "model_version": "v1.0",
  "is_mock": false
}
```

**Status**: `200 OK` or `500 Internal Server Error`

**Note:**
- `is_mock: true` = Models not yet trained, using heuristic fallback
- `is_mock: false` = Using real trained XGBoost models
- Check `/api/models/status` to see if models are loaded

---

### 📦 Batch Predictions
```
POST /api/predictions/batch
Content-Type: application/json

[
  {roast_batch_1},
  {roast_batch_2},
  ...
]
```

**Returns:** Array of prediction responses (same format as `/predict`)

**Limits:** Maximum 100 records per request

**Status**: `200 OK` or `400 Bad Request`

---

### 📊 Get Roast Analysis
```
GET /api/predictions/analysis/{roast_id}
```

**Response:**
```json
{
  "roast_id": 1,
  "quality_summary": "Good development with balanced roast profile",
  "strength_areas": [
    "Proper development time",
    "Good airflow balance"
  ],
  "improvement_areas": [
    "Consider adjusting rate of rise"
  ],
  "confidence_score": 0.82
}
```

**Status**: `200 OK` or `404 Not Found`

---

## 3️⃣ **Models Endpoints** (`/api/models`)

### 📈 Get Model Status
```
GET /api/models/status
```

**Response:**
```json
{
  "quality_model": "ready",
  "points_model": "ready",
  "overall_status": "ready",
  "last_trained": "2026-04-25T10:30:00Z",
  "model_versions": {
    "quality": "v1.0",
    "points": "v1.0"
  }
}
```

**Status Values:**
- `ready` = Model loaded and available
- `not_trained` = Model files not found
- `loading` = Model being loaded (rare)

---

### ℹ️ Get Model Information
```
GET /api/models/info
```

**Response:**
```json
{
  "models": [
    {
      "name": "Quality Tier Classifier",
      "version": "v1.0",
      "type": "classification",
      "classes": ["Excellent", "Good", "Fair", "Poor"],
      "description": "Classifies roasting batch quality into 4 tiers"
    },
    {
      "name": "Cup Points Regressor",
      "version": "v1.0",
      "type": "regression",
      "output_range": "0-100",
      "description": "Predicts cup score (0-100) based on roast parameters"
    }
  ],
  "input_features": [
    "charge_temp_c",
    "end_temp_c",
    "total_time_min",
    "development_time_ratio_pct",
    "rate_of_rise_c_per_min",
    "airflow_pct",
    "drum_speed_rpm"
  ],
  "output_format": {
    "predicted_cup_points": "float (0-100)",
    "quality_tier": "string (Excellent/Good/Fair/Poor)",
    "confidence": "float (0-1)",
    "explanation": "list[string]",
    "recommendations": "list[string]"
  }
}
```

---

### 📋 Get Registry
```
GET /api/models/registry
```

**Response:** Raw `registry.json` content with model metadata

```json
{
  "quality_tier_v1.0": {
    "model_id": "quality_tier_v1.0",
    "model_type": "classifier",
    "framework": "xgboost",
    "version": "1.0",
    "trained_at": "2026-04-25T10:30:00Z",
    "performance_metrics": {
      "accuracy": 0.82,
      "f1_score": 0.78
    },
    "is_active": true,
    "file_path": "ml/models/quality_tier_v1.0.pkl"
  }
}
```

---

## 🔗 React Integration Examples

### Example 1: Get Prediction
```javascript
const predictQuality = async (roastData) => {
  const response = await fetch('http://localhost:8000/api/predictions/predict', {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify(roastData)
  });
  
  if (!response.ok) throw new Error('Prediction failed');
  return response.json();
};

// Usage
const result = await predictQuality({
  origin: { country: "Ethiopia", altitude_meters: 1800, ... },
  roast_profile: { level: "Light", charge_temp_c: 195, ... },
  ...
});

console.log(result.predicted_cup_points); // 82.3
console.log(result.quality_tier);          // "Excellent"
```

### Example 2: Create Roasting Batch
```javascript
const createRoast = async (roastData) => {
  const response = await fetch('http://localhost:8000/api/roasts/', {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify(roastData)
  });
  
  if (!response.ok) throw new Error('Creation failed');
  return response.json();
};

// Usage
const newRoast = await createRoast({...});
console.log(newRoast.id); // 42
```

### Example 3: Batch Predictions
```javascript
const batchPredict = async (roastsArray) => {
  const response = await fetch('http://localhost:8000/api/predictions/batch', {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify(roastsArray)
  });
  
  return response.json();
};

// Usage - Process 50 roasts at once
const predictions = await batchPredict(roastsArray);
predictions.forEach(pred => {
  console.log(`${pred.quality_tier} - ${pred.predicted_cup_points} points`);
});
```

### Example 4: Check Model Status
```javascript
const checkModels = async () => {
  const response = await fetch('http://localhost:8000/api/models/status');
  const status = await response.json();
  
  if (status.overall_status === 'ready') {
    console.log('✅ ML models loaded and ready');
  } else {
    console.log('⚠️ Models not yet trained - using mock predictions');
  }
};
```

---

## 📝 Data Schemas

### RoastingBatchCreate
```json
{
  "origin": {
    "country": "string (1-100 chars)",
    "altitude_meters": "integer (300-3000)",
    "altitude_category": "enum (Low/Medium/High)"
  },
  "harvest": {
    "year": "integer",
    "crop_age_years": "integer",
    "variety": "string",
    "species": "enum (Arabica/Robusta)",
    "color": "string"
  },
  "processing": {
    "method": "enum (Natural/Washed/Pulped Natural/Wet-Hulled/Honey)"
  },
  "roast_profile": {
    "level": "enum (Light/Medium/Dark)",
    "charge_temp_c": "float (150-250)",
    "end_temp_c": "float (150-250)",
    "total_time_min": "float (5-20)",
    "development_time_sec": "integer",
    "development_time_ratio_pct": "float (10-30)",
    "rate_of_rise_c_per_min": "float (1-15)",
    "airflow_pct": "integer (20-100)",
    "drum_speed_rpm": "integer (30-60)"
  },
  "sensory_profile": {
    "aroma": "float (0-10)",
    "flavor": "float (0-10)",
    "aftertaste": "float (0-10)",
    "acidity": "float (0-10)",
    "body": "float (0-10)",
    "balance": "float (0-10)",
    "sweetness": "float (0-10)",
    "uniformity": "float (0-10)",
    "clean_cup": "float (0-10)",
    "cupper_points": "float (0-10)",
    "total_cup_points": "float (0-100)"
  },
  "green_bean_quality": {
    "moisture_pct": "float (8-14)",
    "category_1_defects": "integer (0-100)",
    "category_2_defects": "integer (0-100)"
  },
  "brew": {
    "method_category": "enum (Filter/Espresso/Immersion/Percolation)",
    "drink": "string"
  },
  "quality_tier": "enum (Excellent/Good/Fair/Poor)"
}
```

### PredictionResponse
```json
{
  "predicted_cup_points": "float (0-100)",
  "quality_tier": "string (Excellent/Good/Fair/Poor)",
  "confidence": "float (0-1)",
  "explanation": "array of strings",
  "recommendations": "array of strings",
  "model_version": "string",
  "is_mock": "boolean"
}
```

---

## 🛠️ Error Handling

All endpoints return standard HTTP status codes:

| Code | Meaning | Example |
|------|---------|---------|
| 200 | OK | Successful prediction |
| 201 | Created | Roast batch created |
| 204 | No Content | Successful deletion |
| 400 | Bad Request | Invalid input data |
| 404 | Not Found | Roast ID not found |
| 500 | Server Error | Model prediction failed |

**Error Response Format:**
```json
{
  "detail": "Error message describing what went wrong"
}
```

---

## 🔒 CORS Headers

The API allows requests from any origin (suitable for development):
```
Access-Control-Allow-Origin: *
Access-Control-Allow-Methods: GET, POST, PUT, DELETE, OPTIONS
Access-Control-Allow-Headers: Content-Type
```

**For production**, update [app/main.py](app/main.py) line 15 to specify allowed React UI domain:
```python
allow_origins=["https://yourdomain.com"]  # Instead of ["*"]
```

---

## 📊 Testing the API

### Using cURL
```bash
# Get model status
curl http://localhost:8000/api/models/status

# Create a roasting batch
curl -X POST http://localhost:8000/api/roasts/ \
  -H "Content-Type: application/json" \
  -d @roast_data.json

# Get predictions
curl -X POST http://localhost:8000/api/predictions/predict \
  -H "Content-Type: application/json" \
  -d @roast_data.json
```

### Using Python `requests`
```python
import requests

# Get model status
resp = requests.get('http://localhost:8000/api/models/status')
print(resp.json())

# Create roast
roast_data = {...}
resp = requests.post('http://localhost:8000/api/roasts/', json=roast_data)
print(resp.json())
```

### Using Swagger UI (Interactive)
1. Go to http://localhost:8000/docs
2. Click "Try it out" on any endpoint
3. Fill in the parameters/body
4. Click "Execute"
5. See the response

---

## 🚀 Deployment Notes

### Production Checklist
- [ ] Update CORS allowed origins
- [ ] Set `DEBUG=False` in `.env`
- [ ] Use PostgreSQL (not SQLite)
- [ ] Add authentication/authorization
- [ ] Set up monitoring & logging
- [ ] Use HTTPS with SSL certificate
- [ ] Add rate limiting
- [ ] Test batch predictions with 100+ records
- [ ] Set up CI/CD pipeline

### Environment Variables
```bash
DATABASE_URL=postgresql://user:password@localhost/mr_roaster
DEBUG=False
DATABASE_POOL_SIZE=20
DATABASE_MAX_OVERFLOW=10
```

---

## 📚 Additional Resources

- **API Docs**: http://localhost:8000/docs
- **Alternative Docs**: http://localhost:8000/redoc
- **FastAPI Docs**: https://fastapi.tiangolo.com
- **Project README**: [README.md](README.md)
- **Schema Documentation**: [SCHEMAS.md](SCHEMAS.md)

---

## ❓ Troubleshooting

### Models not loading?
```
Check: GET /api/models/status
If overall_status = "not_trained", run:
  python scripts/prepare_training_data.py
  python scripts/train_all_models.py
```

### Database connection errors?
```
Check: DATABASE_URL in .env
Ensure PostgreSQL is running
Run: alembic upgrade head
```

### CORS errors in React?
```
Update allow_origins in app/main.py
Add your React URL: allow_origins=["http://localhost:3000"]
```

---

**Ready to integrate with React UI!** 🎉
