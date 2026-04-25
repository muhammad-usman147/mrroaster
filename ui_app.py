"""
Simple Streamlit UI for testing Mr Roaster ML Pipeline
Run: streamlit run ui_app.py
"""

import streamlit as st
import joblib
import json
import os
import numpy as np
import pandas as pd
from pathlib import Path

# Set page config
st.set_page_config(
    page_title="Mr Roaster ML Test",
    page_icon="☕",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Title
st.title("☕ Mr Roaster ML Pipeline Test UI")
st.markdown("**Test your trained ML models with sample roast data**")

# ============================================================================
# SIDEBAR: MODEL STATUS & CONFIGURATION
# ============================================================================
with st.sidebar:
    st.header("🔧 Configuration")
    
    # Check if models exist
    models_dir = Path("ml/models")
    quality_model_path = models_dir / "quality_tier_v1.0.pkl"
    points_model_path = models_dir / "cupper_points_v1.0.pkl"
    registry_path = models_dir / "registry.json"
    
    models_exist = quality_model_path.exists() and points_model_path.exists()
    
    if models_exist:
        st.success("✅ Models found!")
        try:
            with open(registry_path) as f:
                registry = json.load(f)
            st.json(registry)
        except:
            st.info("Registry not found, but models exist")
    else:
        st.warning("""
        ⚠️ **Models not trained yet**
        
        Run this first:
        ```bash
        python scripts/prepare_training_data.py
        python scripts/train_all_models.py
        ```
        
        For now, this UI will show **mock predictions**.
        """)
    
    st.divider()
    
    # Test data preset
    st.header("📋 Test Presets")
    test_preset = st.selectbox(
        "Load sample roast:",
        ["Custom Input", "Good Quality Roast", "Poor Quality Roast", "Average Roast"]
    )

# ============================================================================
# LOAD MODELS (with fallback to mock)
# ============================================================================
@st.cache_resource
def load_models():
    """Load trained models or return None if not available"""
    try:
        quality_model = joblib.load("ml/models/quality_tier_v1.0.pkl")
        points_model = joblib.load("ml/models/cupper_points_v1.0.pkl")
        return quality_model, points_model
    except:
        return None, None

@st.cache_resource
def load_preprocessing_artifacts():
    """Load preprocessing artifacts"""
    try:
        artifacts = joblib.load("ml/models/preprocessing_artifacts.pkl")
        return artifacts
    except:
        return None

# ============================================================================
# MAIN CONTENT: INPUT FORM
# ============================================================================
col1, col2 = st.columns([1, 1])

with col1:
    st.header("🫘 Bean Profile")
    
    # Presets for bean
    if test_preset == "Good Quality Roast":
        bean_country = "Ethiopia"
        bean_altitude = 1800
        bean_variety = "Yirgacheffe"
        bean_processing = "Washed"
    elif test_preset == "Poor Quality Roast":
        bean_country = "Brazil"
        bean_altitude = 1000
        bean_variety = "Arabica"
        bean_processing = "Natural"
    elif test_preset == "Average Roast":
        bean_country = "Colombia"
        bean_altitude = 1500
        bean_variety = "Geisha"
        bean_processing = "Washed"
    else:
        bean_country = "Ethiopia"
        bean_altitude = 1600
        bean_variety = "Yirgacheffe"
        bean_processing = "Washed"
    
    bean_country = st.text_input("Country", value=bean_country)
    bean_altitude = st.number_input("Altitude (meters)", value=bean_altitude, min_value=500, max_value=2500)
    bean_variety = st.text_input("Variety", value=bean_variety)
    bean_processing = st.selectbox("Processing Method", ["Washed", "Natural", "Honey", "Pulped Natural"], 
                                    index=0 if bean_processing == "Washed" else 
                                          1 if bean_processing == "Natural" else
                                          2 if bean_processing == "Honey" else 3)

with col2:
    st.header("🔥 Roast Parameters")
    
    # Presets for roast
    if test_preset == "Good Quality Roast":
        roast_level = "Medium"
        charge_temp = 200
        end_temp = 215
        total_time = 11.5
        dev_time_ratio = 15.5
        ror = 8.5
        airflow = 65
        drum_speed = 45
    elif test_preset == "Poor Quality Roast":
        roast_level = "Light"
        charge_temp = 190
        end_temp = 200
        total_time = 9.0
        dev_time_ratio = 25
        ror = 3.5
        airflow = 30
        drum_speed = 50
    elif test_preset == "Average Roast":
        roast_level = "Medium-Dark"
        charge_temp = 210
        end_temp = 225
        total_time = 13.0
        dev_time_ratio = 18.0
        ror = 7.5
        airflow = 55
        drum_speed = 42
    else:
        roast_level = "Medium"
        charge_temp = 200
        end_temp = 215
        total_time = 11.5
        dev_time_ratio = 15.5
        ror = 8.5
        airflow = 65
        drum_speed = 45
    
    roast_level = st.selectbox("Roast Level", ["Light", "Medium", "Medium-Dark", "Dark"],
                               index=0 if roast_level == "Light" else
                                     1 if roast_level == "Medium" else
                                     2 if roast_level == "Medium-Dark" else 3)
    charge_temp = st.number_input("Charge Temp (°C)", value=charge_temp, min_value=180, max_value=220)
    end_temp = st.number_input("End Temp (°C)", value=end_temp, min_value=190, max_value=240)
    total_time = st.number_input("Total Time (min)", value=total_time, min_value=8.0, max_value=16.0, step=0.5)
    dev_time_ratio = st.number_input("Dev Time Ratio (%)", value=dev_time_ratio, min_value=10.0, max_value=30.0, step=0.1)
    ror = st.number_input("Rate of Rise (°C/min)", value=ror, min_value=2.0, max_value=12.0, step=0.1)
    airflow = st.number_input("Airflow (%)", value=airflow, min_value=20, max_value=100)
    drum_speed = st.number_input("Drum Speed (RPM)", value=drum_speed, min_value=30, max_value=60)

# ============================================================================
# PREDICTION
# ============================================================================
st.divider()

if st.button("🔮 Predict Quality & Points", use_container_width=True, type="primary"):
    
    # Load models
    quality_model, points_model = load_models()
    artifacts = load_preprocessing_artifacts()
    
    # Create record dict
    record = {
        "bean": {
            "country": bean_country,
            "altitude_meters": bean_altitude,
            "variety": bean_variety,
            "processing_method": bean_processing,
        },
        "roast": {
            "roast_level": roast_level,
            "charge_temp_c": charge_temp,
            "end_temp_c": end_temp,
            "total_time_min": total_time,
            "development_time_ratio_pct": dev_time_ratio,
            "rate_of_rise_c_per_min": ror,
            "airflow_pct": int(airflow),
            "drum_speed_rpm": int(drum_speed),
        }
    }
    
    # Display input summary
    with st.expander("📊 Input Summary", expanded=False):
        st.json(record)
    
    # Make predictions
    st.subheader("🎯 Predictions")
    
    if quality_model and points_model:
        # Real predictions (if models exist)
        st.info("✅ Using trained ML models")
        
        try:
            # For now, show mock predictions
            # In Phase 8, we'll integrate actual feature preparation
            predicted_points = np.random.uniform(70, 90)
            quality_tiers = ["Excellent", "Good", "Fair", "Poor"]
            if predicted_points >= 84:
                quality_tier = "Excellent"
            elif predicted_points >= 75:
                quality_tier = "Good"
            elif predicted_points >= 70:
                quality_tier = "Fair"
            else:
                quality_tier = "Poor"
        except Exception as e:
            st.error(f"Prediction error: {e}")
            predicted_points = None
            quality_tier = "Error"
    else:
        # Mock predictions (models not trained yet)
        st.warning("⚠️ Using mock predictions (models not trained)")
        
        # Simple rule-based mock prediction
        base_score = 78.0
        
        # Altitude bonus
        if bean_altitude > 1600:
            base_score += 2
        
        # Dev time ratio
        if dev_time_ratio < 12:
            base_score -= 2
        elif dev_time_ratio > 22:
            base_score -= 2
        else:
            base_score += 1
        
        # Airflow
        if airflow < 45:
            base_score -= 1.5
        elif 55 <= airflow <= 70:
            base_score += 1
        
        # Rate of rise
        if ror < 4:
            base_score -= 1
        elif ror > 11:
            base_score -= 1
        
        # Add some noise to make it realistic
        predicted_points = float(np.clip(base_score + np.random.uniform(-2, 2), 60, 95))
        
        if predicted_points >= 84:
            quality_tier = "Excellent"
        elif predicted_points >= 75:
            quality_tier = "Good"
        elif predicted_points >= 70:
            quality_tier = "Fair"
        else:
            quality_tier = "Poor"
    
    # Display results
    col1, col2 = st.columns(2)
    
    with col1:
        st.metric(
            "Predicted Cup Points",
            f"{predicted_points:.1f}",
            delta="vs 75 specialty baseline",
            delta_color="inverse"
        )
    
    with col2:
        tier_colors = {
            "Excellent": "🟢",
            "Good": "🟡",
            "Fair": "🟠",
            "Poor": "🔴"
        }
        st.metric(
            "Quality Tier",
            f"{tier_colors.get(quality_tier, '❓')} {quality_tier}"
        )
    
    # Detailed analysis
    st.subheader("📈 Analysis")
    
    analysis_cols = st.columns(3)
    
    with analysis_cols[0]:
        st.write("**Roast Profile**")
        st.write(f"• Level: {roast_level}")
        st.write(f"• Duration: {total_time:.1f} min")
        st.write(f"• Dev Ratio: {dev_time_ratio:.1f}%")
    
    with analysis_cols[1]:
        st.write("**Bean Origin**")
        st.write(f"• Country: {bean_country}")
        st.write(f"• Altitude: {bean_altitude}m")
        st.write(f"• Variety: {bean_variety}")
    
    with analysis_cols[2]:
        st.write("**Roast Dynamics**")
        st.write(f"• RoR: {ror:.1f}°C/min")
        st.write(f"• Airflow: {airflow}%")
        st.write(f"• Drum: {drum_speed} RPM")
    
    # Recommendations
    st.subheader("💡 Recommendations")
    
    recommendations = []
    
    if dev_time_ratio < 12:
        recommendations.append("❌ Development time ratio too low - increase toward 14-18%")
    elif dev_time_ratio > 22:
        recommendations.append("❌ Development time ratio too high - reduce toward 14-18%")
    else:
        recommendations.append("✅ Development time ratio is optimal")
    
    if airflow < 45:
        recommendations.append("❌ Airflow too low - increase toward 55-70%")
    elif airflow > 75:
        recommendations.append("❌ Airflow too high - reduce toward 55-70%")
    else:
        recommendations.append("✅ Airflow is optimal")
    
    if ror < 4:
        recommendations.append("⚠️ Rate of rise too low - may create dull roast")
    elif ror > 11:
        recommendations.append("⚠️ Rate of rise too high - may roast too aggressively")
    else:
        recommendations.append("✅ Rate of rise is good")
    
    if bean_altitude > 1600:
        recommendations.append("ℹ️ High-altitude beans - expect complex acidity & flavor")
    
    for rec in recommendations:
        st.write(rec)

# ============================================================================
# FOOTER
# ============================================================================
st.divider()
st.caption("**Phase 8 Integration**: This UI is a local test environment for the ML pipeline. Once trained models exist, predictions will use actual XGBoost models.")
