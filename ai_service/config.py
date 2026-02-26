"""
config.py
=========
Central configuration for the Senior Care AI Microservice.
All thresholds, model paths, version identifiers, boost percentages,
and feature weights are defined here. This is the single source of truth.

AI service is advisory-only. It never mutates business state.
"""

import os
from pathlib import Path

# ---------------------------------------------------------------------------
# Base Paths
# ---------------------------------------------------------------------------
BASE_DIR = Path(__file__).parent
MODELS_DIR = BASE_DIR / "models"

# ---------------------------------------------------------------------------
# Model Paths
# ---------------------------------------------------------------------------
FRAUD_MODEL_PATH = MODELS_DIR / "fraud" / "fraud_model.pkl"
FRAUD_SCALER_PATH = MODELS_DIR / "fraud" / "fraud_scaler.pkl"

TRUST_MODEL_PATH = MODELS_DIR / "trust" / "trust_model.pkl"
TRUST_FEATURE_IMPORTANCE_PATH = MODELS_DIR / "trust" / "trust_feature_importance.json"

COMPLAINT_MODEL_PATH = MODELS_DIR / "complaint_bert"

# Dataset paths (used during training)
DATASETS_DIR = BASE_DIR / "datasets"
FRAUD_DATASET_PATH = DATASETS_DIR / "fraud_dataset.csv"
TRUST_DATASET_PATH = DATASETS_DIR / "trust_dataset.csv"
COMPLAINT_DATASET_PATH = DATASETS_DIR / "complaint_dataset.csv"

# ---------------------------------------------------------------------------
# Model Versions  (bump on each retrain)
# ---------------------------------------------------------------------------
FRAUD_MODEL_VERSION = "1.0.0"
TRUST_MODEL_VERSION = "1.0.0"
COMPLAINT_MODEL_VERSION = "1.0.0"

# ---------------------------------------------------------------------------
# Fraud Detection — Isolation Forest
# ---------------------------------------------------------------------------
FRAUD_CONTAMINATION = 0.05          # Expected fraction of anomalies in training data
FRAUD_RANDOM_STATE = 42
FRAUD_N_ESTIMATORS = 200

# Risk level thresholds (based on scaled anomaly score 0–1)
FRAUD_HIGH_THRESHOLD = 0.70         # score >= this → HIGH risk
FRAUD_MED_THRESHOLD = 0.40          # score >= this → MED risk (else LOW)

# Features used by fraud model (ORDER MATTERS — must match training)
FRAUD_FEATURES = [
    "rating_count",
    "cancellation_rate",
    "complaint_ratio",
    "price_variation",
    "booking_frequency",
    "refund_request_rate",
    "review_spike_ratio",
    "rating_change_rate",
]

# ---------------------------------------------------------------------------
# Trust Scoring — XGBoost
# ---------------------------------------------------------------------------
TRUST_RANDOM_STATE = 42
TRUST_N_ESTIMATORS = 200
TRUST_MAX_DEPTH = 6
TRUST_LEARNING_RATE = 0.05

# Features used by trust model (ORDER MATTERS — must match training)
TRUST_FEATURES = [
    "account_age_days",
    "completed_jobs",
    "avg_rating",
    "cancellation_rate",
    "complaint_ratio",
    "punctuality_score",
]

# ---------------------------------------------------------------------------
# Controlled Exposure Boost Strategy
# ---------------------------------------------------------------------------
# Applied ONLY during inference — does NOT modify the model.

NEW_PROVIDER_AGE_DAYS = 30          # account_age_days <= this → new provider
NEW_PROVIDER_JOB_THRESHOLD = 10     # completed_jobs <= this → few jobs
NEW_PROVIDER_AGE_BOOST = 0.10       # +10% visibility boost for new providers
FEW_JOBS_BOOST = 0.05               # additional +5% boost for very few jobs

# ---------------------------------------------------------------------------
# Fraud Penalty (used in final ranking)
# ---------------------------------------------------------------------------
FRAUD_HIGH_PENALTY = 15.0           # Subtract from trust_score if HIGH risk
FRAUD_MED_PENALTY = 5.0             # Subtract from trust_score if MED risk
FRAUD_LOW_PENALTY = 0.0             # No penalty for LOW risk

# ---------------------------------------------------------------------------
# Complaint Classification — BERT
# ---------------------------------------------------------------------------
COMPLAINT_BASE_MODEL = "distilbert-base-uncased"   # 6x faster on CPU, near-equal accuracy
COMPLAINT_MAX_LENGTH = 128                           # sufficient for complaint text
COMPLAINT_BATCH_SIZE = 8                             # safe for CPU RAM
COMPLAINT_NUM_EPOCHS = 3
COMPLAINT_LEARNING_RATE = 2e-5
COMPLAINT_WARMUP_STEPS = 50

COMPLAINT_LABELS = [
    "Financial Abuse",
    "Service Delay",
    "Misconduct",
    "Minor Complaint",
]

COMPLAINT_LABEL2ID = {label: idx for idx, label in enumerate(COMPLAINT_LABELS)}
COMPLAINT_ID2LABEL = {idx: label for idx, label in enumerate(COMPLAINT_LABELS)}

# Base severity weights per category (multiplied by model confidence)
COMPLAINT_SEVERITY_WEIGHTS = {
    "Financial Abuse": 1.0,         # Highest base severity
    "Misconduct": 0.80,
    "Service Delay": 0.50,
    "Minor Complaint": 0.20,        # Lowest base severity
}

# Rule-based fallback keywords (used when BERT model not available)
COMPLAINT_RULE_KEYWORDS = {
    "Financial Abuse": [
        "money", "steal", "theft", "fraud", "overcharge", "unauthorized",
        "payment", "charge", "cash", "bill", "fee", "took", "stolen",
    ],
    "Misconduct": [
        "rude", "abuse", "harass", "inappropriate", "disrespect",
        "aggressive", "threatening", "unprofessional", "violent",
    ],
    "Service Delay": [
        "late", "delay", "missed", "no show", "absent", "slow",
        "didn't arrive", "not on time", "waiting", "never came",
    ],
    "Minor Complaint": [
        "unhappy", "disappointed", "poor", "bad experience",
        "not satisfied", "complaint", "issue",
    ],
}

# ---------------------------------------------------------------------------
# API / Service Config
# ---------------------------------------------------------------------------
API_HOST = os.getenv("API_HOST", "0.0.0.0")
API_PORT = int(os.getenv("API_PORT", "8000"))
API_WORKERS = int(os.getenv("API_WORKERS", "2"))
API_TIMEOUT_SECONDS = 30

# Internal API key — Node.js worker must send X-AI-Service-Key header.
# Leave empty in dev. REQUIRED in production.
AI_SERVICE_API_KEY = os.getenv("AI_SERVICE_API_KEY", "")

# Maximum response latency target (ms) for structured models (not BERT)
MAX_LATENCY_MS_STRUCTURED = 500

# ---------------------------------------------------------------------------
# Logging
# ---------------------------------------------------------------------------
LOG_LEVEL = os.getenv("LOG_LEVEL", "INFO")
LOG_FORMAT = "%(asctime)s | %(levelname)s | %(name)s | %(message)s"
