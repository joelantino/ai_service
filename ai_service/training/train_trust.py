"""
training/train_trust.py
=======================
Trains the Trust Scoring model (XGBoost Regressor).

Run ONCE before deploying the inference service:
    cd ai_service
    py training/train_trust.py

Outputs:
    models/trust/trust_model.pkl                  — Trained XGBRegressor
    models/trust/trust_feature_importance.json    — Feature importance scores
"""

import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import json
import numpy as np
import pandas as pd
import joblib
from pathlib import Path
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error, r2_score

import config
from core.logging_config import get_logger

logger = get_logger(__name__)

MODEL_OUT_DIR = config.MODELS_DIR / "trust"
MODEL_OUT_DIR.mkdir(parents=True, exist_ok=True)

try:
    from xgboost import XGBRegressor
    XGBOOST_AVAILABLE = True
except ImportError:
    XGBOOST_AVAILABLE = False
    logger.warning("XGBoost not installed. Run: pip install xgboost")


def load_data() -> pd.DataFrame:
    path = config.TRUST_DATASET_PATH
    if not path.exists():
        raise FileNotFoundError(
            f"Dataset not found: {path}\n"
            "Run: py training/generate_datasets.py"
        )
    df = pd.read_csv(path)
    logger.info(f"Loaded trust dataset: {len(df)} rows")
    return df


def train() -> None:
    if not XGBOOST_AVAILABLE:
        raise RuntimeError("XGBoost is required. Install it: pip install xgboost")

    logger.info("=" * 60)
    logger.info("Trust Scoring Model — Training (XGBoost)")
    logger.info(f"  Model version   : {config.TRUST_MODEL_VERSION}")
    logger.info(f"  n_estimators    : {config.TRUST_N_ESTIMATORS}")
    logger.info(f"  max_depth       : {config.TRUST_MAX_DEPTH}")
    logger.info(f"  learning_rate   : {config.TRUST_LEARNING_RATE}")
    logger.info(f"  random_state    : {config.TRUST_RANDOM_STATE}")
    logger.info("=" * 60)

    df = load_data()

    X = df[config.TRUST_FEATURES].values
    y = df["trust_score"].values  # already 0–100

    # -- Train/test split --------------------------------------------------
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, random_state=config.TRUST_RANDOM_STATE
    )
    logger.info(f"Train: {len(X_train)} samples | Test: {len(X_test)} samples")

    # -- Train XGBRegressor ------------------------------------------------
    model = XGBRegressor(
        n_estimators=config.TRUST_N_ESTIMATORS,
        max_depth=config.TRUST_MAX_DEPTH,
        learning_rate=config.TRUST_LEARNING_RATE,
        random_state=config.TRUST_RANDOM_STATE,
        n_jobs=-1,
        verbosity=0,
    )
    model.fit(
        X_train, y_train,
        eval_set=[(X_test, y_test)],
        verbose=False,
    )
    logger.info("XGBoost training complete.")

    # -- Evaluation --------------------------------------------------------
    preds = model.predict(X_test)
    preds_clipped = np.clip(preds, 0, 100)

    mse = mean_squared_error(y_test, preds_clipped)
    rmse = np.sqrt(mse)
    r2 = r2_score(y_test, preds_clipped)

    logger.info(f"  MSE  : {mse:.4f}")
    logger.info(f"  RMSE : {rmse:.4f}")
    logger.info(f"  R²   : {r2:.4f}")

    # -- Feature importance ------------------------------------------------
    importances = model.feature_importances_
    fi_dict = {
        feat: round(float(imp), 6)
        for feat, imp in zip(config.TRUST_FEATURES, importances)
    }
    sorted_fi = dict(sorted(fi_dict.items(), key=lambda x: x[1], reverse=True))
    logger.info(f"Feature importances: {sorted_fi}")

    fi_path = config.TRUST_FEATURE_IMPORTANCE_PATH
    with open(fi_path, "w") as f:
        json.dump(
            {
                "model_version": config.TRUST_MODEL_VERSION,
                "feature_importance": sorted_fi,
                "metrics": {"mse": round(mse, 4), "rmse": round(rmse, 4), "r2": round(r2, 4)},
            },
            f,
            indent=2,
        )
    logger.info(f"✓ Feature importance saved → {fi_path}")

    # -- Save model --------------------------------------------------------
    model_path = config.TRUST_MODEL_PATH
    joblib.dump(model, model_path)
    logger.info(f"✓ Model saved → {model_path}")
    logger.info("Training complete.")


if __name__ == "__main__":
    train()
