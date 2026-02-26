"""
training/train_fraud.py
=======================
Trains the Fraud Detection model (Isolation Forest).

Run ONCE before deploying the inference service:
    cd ai_service
    py training/train_fraud.py

Outputs:
    models/fraud/fraud_model.pkl   — Trained IsolationForest
    models/fraud/fraud_scaler.pkl  — Fitted StandardScaler
"""

import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
import pandas as pd
import joblib
from pathlib import Path
from sklearn.ensemble import IsolationForest
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import classification_report

import config
from core.logging_config import get_logger

logger = get_logger(__name__)

MODEL_OUT_DIR = config.MODELS_DIR / "fraud"
MODEL_OUT_DIR.mkdir(parents=True, exist_ok=True)


def load_data() -> pd.DataFrame:
    path = config.FRAUD_DATASET_PATH
    if not path.exists():
        raise FileNotFoundError(
            f"Dataset not found: {path}\n"
            "Run: py training/generate_datasets.py"
        )
    df = pd.read_csv(path)
    logger.info(f"Loaded fraud dataset: {len(df)} rows, {df.columns.tolist()}")
    return df


def train() -> None:
    logger.info("=" * 60)
    logger.info("Fraud Detection Model — Training")
    logger.info(f"  Model version : {config.FRAUD_MODEL_VERSION}")
    logger.info(f"  Contamination : {config.FRAUD_CONTAMINATION}")
    logger.info(f"  random_state  : {config.FRAUD_RANDOM_STATE}")
    logger.info("=" * 60)

    df = load_data()

    # -- Feature extraction ------------------------------------------------
    X = df[config.FRAUD_FEATURES].values
    y_true = df["is_anomaly"].values if "is_anomaly" in df.columns else None

    # -- Normalise ----------------------------------------------------------
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)
    logger.info(f"Features normalised. Shape: {X_scaled.shape}")

    # -- Train Isolation Forest --------------------------------------------
    model = IsolationForest(
        n_estimators=config.FRAUD_N_ESTIMATORS,
        contamination=config.FRAUD_CONTAMINATION,
        random_state=config.FRAUD_RANDOM_STATE,
        n_jobs=-1,
    )
    model.fit(X_scaled)
    logger.info("IsolationForest training complete.")

    # -- Evaluation (if labels available) ----------------------------------
    if y_true is not None:
        # IsolationForest predicts: -1 (anomaly), 1 (normal)
        preds = model.predict(X_scaled)
        y_pred_binary = (preds == -1).astype(int)

        # Compute raw anomaly scores → scale to 0–1 fraud scores
        raw_scores = model.decision_function(X_scaled)  # lower = more anomalous
        # Invert and min-max scale to [0, 1] (1 = most fraudulent)
        fraud_scores = 1 - (raw_scores - raw_scores.min()) / (
            raw_scores.max() - raw_scores.min() + 1e-9
        )

        logger.info("\n--- Classification Report (Anomaly Detection) ---")
        report = classification_report(
            y_true, y_pred_binary,
            target_names=["Normal", "Anomaly"],
            zero_division=0
        )
        logger.info(f"\n{report}")

        # Simple false positive rate
        normals = y_true == 0
        fp_rate = (y_pred_binary[normals] == 1).mean()
        logger.info(f"False Positive Rate (on normal samples): {fp_rate:.4f}")

        anomalous_scores = fraud_scores[y_true == 1]
        normal_scores = fraud_scores[y_true == 0]
        logger.info(
            f"Anomaly score distribution — anomalies: "
            f"mean={anomalous_scores.mean():.4f}, "
            f"normals: mean={normal_scores.mean():.4f}"
        )

    # -- Save artifacts ----------------------------------------------------
    model_path = config.FRAUD_MODEL_PATH
    scaler_path = config.FRAUD_SCALER_PATH

    joblib.dump(model, model_path)
    joblib.dump(scaler, scaler_path)

    logger.info(f"✓ Model saved  → {model_path}")
    logger.info(f"✓ Scaler saved → {scaler_path}")
    logger.info("Training complete.")


if __name__ == "__main__":
    train()
