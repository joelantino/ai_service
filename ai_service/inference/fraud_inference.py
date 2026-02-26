"""
inference/fraud_inference.py
============================
Production inference module for Fraud Detection (Isolation Forest).

Models are loaded ONCE at service startup via load_fraud_model().
predict_fraud() is called per request — it is stateless and idempotent.

Smoke test (run directly):
    cd ai_service
    py inference/fraud_inference.py
"""

import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
import joblib
from typing import Optional

import config
from core.logging_config import get_logger

logger = get_logger(__name__)

# ---------------------------------------------------------------------------
# Module-level model cache (populated at startup)
# ---------------------------------------------------------------------------
_fraud_model = None
_fraud_scaler = None


def load_fraud_model() -> None:
    """
    Load Isolation Forest model and scaler from disk.
    Called ONCE at FastAPI startup. Raises on failure.
    """
    global _fraud_model, _fraud_scaler

    model_path = config.FRAUD_MODEL_PATH
    scaler_path = config.FRAUD_SCALER_PATH

    if not model_path.exists():
        raise FileNotFoundError(
            f"Fraud model not found: {model_path}\n"
            "Run: py training/train_fraud.py"
        )
    if not scaler_path.exists():
        raise FileNotFoundError(
            f"Fraud scaler not found: {scaler_path}\n"
            "Run: py training/train_fraud.py"
        )

    _fraud_model = joblib.load(model_path)
    _fraud_scaler = joblib.load(scaler_path)

    logger.info(
        f"Fraud model loaded | version={config.FRAUD_MODEL_VERSION} | "
        f"path={model_path}"
    )


def _score_to_risk_level(score: float) -> str:
    """Map continuous risk_score [0, 1] to categorical risk level."""
    if score >= config.FRAUD_HIGH_THRESHOLD:
        return "HIGH"
    elif score >= config.FRAUD_MED_THRESHOLD:
        return "MED"
    return "LOW"


def _build_explanation_vector(X_raw: list[float], X_scaled: list[float]) -> dict:
    """
    Build a lightweight explanation vector: per-feature z-score deviation.
    High absolute deviation = that feature is anomalous.
    Advisory only — stored by Node.js in provider_risk_flags.
    """
    return {
        feat: round(float(abs(scaled)), 4)
        for feat, scaled in zip(config.FRAUD_FEATURES, X_scaled)
    }


def predict_fraud(features: dict) -> dict:
    """
    Run fraud detection inference.

    Parameters
    ----------
    features : dict with keys matching config.FRAUD_FEATURES

    Returns
    -------
    dict:
        risk_score        : float [0.0, 1.0]  — 1.0 = most suspicious
        risk_level        : str  'LOW' | 'MED' | 'HIGH'
        explanation_vector: dict  {feature: deviation_score}  — advisory only
        model_version     : str
    """
    if _fraud_model is None or _fraud_scaler is None:
        raise RuntimeError(
            "Fraud model not loaded. Call load_fraud_model() at startup."
        )

    # -- Build feature vector (order must match FRAUD_FEATURES) ------------
    X_raw = [features[feat] for feat in config.FRAUD_FEATURES]
    X = np.array([X_raw], dtype=np.float64)

    # -- Normalise ---------------------------------------------------------
    X_scaled = _fraud_scaler.transform(X)

    # -- Anomaly score from Isolation Forest -------------------------------
    # decision_function: lower = more anomalous (negative for anomalies)
    raw_score = _fraud_model.decision_function(X_scaled)[0]

    # Sigmoid inversion: 1.0 = most anomalous / fraudulent
    scale_factor = 10.0
    risk_score = float(1 / (1 + np.exp(raw_score * scale_factor)))
    risk_score = round(np.clip(risk_score, 0.0, 1.0), 4)

    risk_level = _score_to_risk_level(risk_score)

    # -- Explanation vector (per-feature anomaly contribution) -------------
    explanation_vector = _build_explanation_vector(X_raw, X_scaled[0].tolist())

    logger.debug(
        f"fraud_predict | raw_score={raw_score:.4f} | "
        f"risk_score={risk_score:.4f} | risk={risk_level} | "
        f"model_version={config.FRAUD_MODEL_VERSION}"
    )

    return {
        "risk_score": risk_score,
        "risk_level": risk_level,
        "explanation_vector": explanation_vector,
        "model_version": config.FRAUD_MODEL_VERSION,
    }


# ---------------------------------------------------------------------------
# Smoke test
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    print("=" * 55)
    print("Fraud Inference — Smoke Test")
    print("=" * 55)

    print("Loading model...")
    load_fraud_model()
    print("✓ Model loaded\n")

    test_cases = [
        {
            "name": "Normal provider",
            "features": {
                "rating_count": 120,
                "cancellation_rate": 0.05,
                "complaint_ratio": 0.03,
                "price_variation": 0.10,
                "booking_frequency": 8.0,
                "refund_request_rate": 0.01,
                "review_spike_ratio": 0.05,
                "rating_change_rate": 0.02,
            },
        },
        {
            "name": "Suspicious provider (potential fraud)",
            "features": {
                "rating_count": 5,
                "cancellation_rate": 0.80,
                "complaint_ratio": 0.60,
                "price_variation": 2.5,
                "booking_frequency": 0.1,
                "refund_request_rate": 0.70,
                "review_spike_ratio": 0.90,
                "rating_change_rate": 0.85,
            },
        },
    ]

    for case in test_cases:
        result = predict_fraud(case["features"])
        print(f"Case: {case['name']}")
        print(f"  risk_score        : {result['risk_score']}")
        print(f"  risk_level        : {result['risk_level']}")
        print(f"  explanation_vector: {result['explanation_vector']}")
        print(f"  model_version     : {result['model_version']}")
        print()

    print("✅ Smoke test passed.")
