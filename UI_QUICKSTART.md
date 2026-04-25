# 🎉 Mr Roaster Test UI - Quick Start Guide

## What This Is
A **local Streamlit web app** to test your ML pipeline without worrying about production setup or Kawash's API integration.

## Quick Start

### 1️⃣ Install Streamlit
```bash
pip install streamlit==1.28.1
```

Or update your dependencies:
```bash
pip install -r requirements.txt
```

### 2️⃣ Run the UI
```bash
streamlit run ui_app.py
```

This will open a web browser at `http://localhost:8501`

### 3️⃣ Test Your Pipeline

**Input a roast:**
- Fill in bean profile (country, altitude, variety, processing)
- Fill in roast parameters (temps, times, airflow, RoR)
- Click "🔮 Predict Quality & Points"

**Try presets:**
- Use the sidebar to load preset scenarios
- Good Quality Roast, Poor Quality Roast, Average Roast

**See mock predictions:**
- Right now: Simple rule-based predictions (Kawash's logic)
- Once trained models exist: Real XGBoost predictions

---

## 📊 Current Features

✅ **Bean Profile Input**
- Country, altitude, variety, processing method

✅ **Roast Parameters**
- Charge/end temps, duration, dev ratio, RoR, airflow, drum speed

✅ **Instant Predictions**
- Cup points (60-95 scale)
- Quality tier (Excellent/Good/Fair/Poor)

✅ **Recommendations**
- Real-time analysis of roast parameters
- Suggestions to improve quality

✅ **Test Presets**
- Pre-filled scenarios for quick testing

---

## 🔄 After Training Models

Once you run the training scripts:
```bash
python scripts/prepare_training_data.py
python scripts/train_all_models.py
```

The UI will automatically:
- ✅ Detect trained models
- ✅ Load quality tier & points models
- ✅ Switch from mock → real ML predictions
- ✅ Use actual feature preprocessing

**No code changes needed!** The UI checks for models at startup.

---

## 🚀 What's Next

1. **Run training** (when you fix the data loading issue)
2. **Test UI** with real models
3. **Phase 8**: Integrate with Kawash's API endpoint later

---

## 💡 Tips

- **Sidebar shows model status** - Green checkmark = models ready
- **Expandable input summary** - See exact JSON sent to models
- **Recommendations update in real-time** - Type to see changes
- **Mock predictions are realistic** - Based on same rules as Kawash's API

---

**Happy testing! ☕**
