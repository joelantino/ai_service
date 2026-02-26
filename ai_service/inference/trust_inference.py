"""
inference/trust_inference.py
============================
Production inference module for Trust Scoring (XGBoost).

Includes the Controlled Exposure Boost Strategy applied ONLY during inference.
Models are loaded ONCE at service startup via load_trust_model().
predict_trust() is stateless and idempotent.

Smoke test (run directly):
    cd ai_service
    py inference/trust_inference.py
"""

import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
import joblib

import config
from core.logging_config import get_logger

logger = get_logger(__name__)

# ---------------------------------------------------------------------------
# Module-level model cache
# ---------------------------------------------------------------------------
_trust_model = None


def load_trust_model() -> None:
    """
    Load XGBoost model from disk.
    Called ONCE at FastAPI startup. Raises on failure.
    """
    global _trust_model

    model_path = config.TRUST_MODEL_PATH
    if not model_path.exists():
        raise FileNotFoundError(
            f"Trust model not found: {model_path}\n"
            "Run: py training/train_trust.py"
        )

    _trust_model = joblib.load(model_path)
    logger.info(
        f"Trust model loaded | version={config.TRUST_MODEL_VERSION} | "
        f"path={model_path}"
    )


def _compute_boost_multiplier(
    account_age_days: float,
    completed_jobs: float,
) -> tuple[float, bool]:
    """
    Compute the exposure boost multiplier for new providers.

    Rules (from config.py — configurable):
      - account_age_days <= NEW_PROVIDER_AGE_DAYS → +10% age boost
      - completed_jobs   <= NEW_PROVIDER_JOB_THRESHOLD → additional +5%

    Returns
    -------
    (multiplier: float, boost_applied: bool)
    """
    multiplier = 1.0
    boost_applied = False

    if account_age_days <= config.NEW_PROVIDER_AGE_DAYS:
        multiplier += config.NEW_PROVIDER_AGE_BOOST
        boost_applied = True
        logger.debug(
            f"Age boost applied: account_age_days={account_age_days} "
            f"<= {config.NEW_PROVIDER_AGE_DAYS}"
        )

    if completed_jobs <= config.NEW_PROVIDER_JOB_THRESHOLD:
        multiplier += config.FEW_JOBS_BOOST
        boost_applied = True
        logger.debug(
            f"Jobs boost applied: completed_jobs={completed_jobs} "
            f"<= {config.NEW_PROVIDER_JOB_THRESHOLD}"
        )

    return round(multiplier, 4), boost_applied


def predict_trust(features: dict) -> dict:
    """
    Run trust score inference with optional exposure boost.

    Parameters
    ----------
    features : dict with keys matching config.TRUST_FEATURES

    Returns
    -------
    dict:
        trust_score      : float [0.0, 100.0]  — after boost
        base_trust_score : float [0.0, 100.0]  — before boost
        boost_multiplier : float  (e.g. 1.10)
        boost_applied    : bool
        model_version    : str
    """
    if _trust_model is None:
        raise RuntimeError(
            "Trust model not loaded. Call load_trust_model() at startup."
        )

    # -- Build feature vector (order must match TRUST_FEATURES) -----------
    X = np.array(
        [[features[feat] for feat in config.TRUST_FEATURES]], dtype=np.float64
    )

    # -- Raw XGBoost prediction -------------------------------------------
    raw_score = float(_trust_model.predict(X)[0])
    base_trust_score = round(float(np.clip(raw_score, 0.0, 100.0)), 2)

    # -- Controlled Exposure Boost (inference-only) ----------------------
    boost_multiplier, boost_applied = _compute_boost_multiplier(
        account_age_days=features["account_age_days"],
        completed_jobs=features["completed_jobs"],
    )

    # Apply boost and re-clip to [0, 100]
    trust_score = round(float(np.clip(base_trust_score * boost_multiplier, 0.0, 100.0)), 2)

    logger.debug(
        f"trust_predict | base={base_trust_score:.2f} | "
        f"boost_mult={boost_multiplier:.4f} | final={trust_score:.2f} | "
        f"model_version={config.TRUST_MODEL_VERSION}"
    )

    return {
        "trust_score": trust_score,
        "base_trust_score": base_trust_score,
        "boost_multiplier": boost_multiplier,
        "boost_applied": boost_applied,
        "model_version": config.TRUST_MODEL_VERSION,
    }


# ---------------------------------------------------------------------------
# Smoke test
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    print("=" * 55)
    print("Trust Inference — Smoke Test")
    print("=" * 55)

    print("Loading model...")
    load_trust_model()
    print("✓ Model loaded\n")

    test_cases = [
        {
            "name": "Experienced provider (no boost)",
            "features": {
                "account_age_days": 365,
                "completed_jobs": 150,
                "avg_rating": 4.8,
                "cancellation_rate": 0.02,
                "complaint_ratio": 0.01,
                "punctuality_score": 0.95,
            },
        },
        {
            "name": "New provider (max boost)",
            "features": {
                "account_age_days": 10,
                "completed_jobs": 3,
                "avg_rating": 4.2,
                "cancellation_rate": 0.05,
                "complaint_ratio": 0.02,
                "punctuality_score": 0.88,
            },
        },
        {
            "name": "Medium provider (age boost only)",
            "features": {
                "account_age_days": 20,
                "completed_jobs": 25,
                "avg_rating": 4.0,
                "cancellation_rate": 0.10,
                "complaint_ratio": 0.05,
                "punctuality_score": 0.80,
            },
        },
    ]

    for case in test_cases:
        result = predict_trust(case["features"])
        print(f"Case: {case['name']}")
        print(f"  base_trust_score : {result['base_trust_score']}")
        print(f"  trust_score      : {result['trust_score']}")
        print(f"  boost_multiplier : {result['boost_multiplier']}")
        print(f"  boost_applied    : {result['boost_applied']}")
        print(f"  model_version    : {result['model_version']}")
        print()

    print("✅ Smoke test passed.")
