"""ML pipeline configuration and feature definitions."""

# Feature groups for training
ORIGIN_FEATURES = [
    "altitude_meters",
]

HARVEST_FEATURES = [
    "crop_age_years",
]

PROCESSING_FEATURES = []  # Currently just categorical (encoded)

ROAST_FEATURES = [
    "charge_temp_c",
    "end_temp_c",
    "total_time_min",
    "development_time_sec",
    "development_time_ratio_pct",
    "rate_of_rise_c_per_min",
    "airflow_pct",
    "drum_speed_rpm",
]

SENSORY_FEATURES = [
    "aroma",
    "flavor",
    "aftertaste",
    "acidity",
    "body",
    "balance",
    "sweetness",
    "uniformity",
    "clean_cup",
    "cupper_points",
]

GREEN_BEAN_FEATURES = [
    "green_bean_moisture_pct",
    "category_1_defects",
    "category_2_defects",
]

# Categorical features (get LabelEncoded)
CATEGORICAL_FEATURES = [
    "country",
    "altitude_category",
    "variety",
    "species",
    "bean_color",
    "processing_method",
    "roast_level",
    "brew_method_category",
]

# All numeric features
NUMERIC_FEATURES = (
    ORIGIN_FEATURES +
    HARVEST_FEATURES +
    ROAST_FEATURES +
    SENSORY_FEATURES +
    GREEN_BEAN_FEATURES
)

# All features combined
ALL_FEATURES = NUMERIC_FEATURES + CATEGORICAL_FEATURES

# Pre-roast only (for real-time prediction)
PRE_ROAST_FEATURES = (
    ORIGIN_FEATURES +
    HARVEST_FEATURES +
    GREEN_BEAN_FEATURES +
    ["country", "variety", "species", "processing_method"]
)

# Post-roast (includes roast parameters + sensory)
POST_ROAST_FEATURES = (
    PRE_ROAST_FEATURES +
    ROAST_FEATURES +
    SENSORY_FEATURES
)

# Target variables
TARGET_QUALITY_TIER = "quality_tier"
TARGET_CUPPER_POINTS = "total_cup_points"
TARGET_CLUSTERING = "country"  # For origin clustering

# Model names and versions
QUALITY_MODEL_ID = "quality_tier_v1.0"
POINTS_MODEL_ID = "cupper_points_v1.0"
CLUSTERING_MODEL_ID = "origin_clustering_v1.0"

# Training parameters
RANDOM_STATE = 42
TEST_SIZE = 0.2
VALIDATION_SIZE = 0.1

# Data preprocessing
SCALING_METHOD = "standard"  # 'standard' or 'minmax'
OUTLIER_REMOVAL_METHOD = "iqr"
OUTLIER_IQR_THRESHOLD = 1.5

# Cross-validation
CV_FOLDS = 5
CV_STRATIFIED = True  # For classification tasks

# Hyperparameter search
HYPERPARAMETER_CV = 5
HYPERPARAMETER_NJOBS = -1  # Use all CPU cores
