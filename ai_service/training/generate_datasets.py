"""
training/generate_datasets.py
=============================
Generates synthetic datasets for all three models.
Run this ONCE before training.

Usage:
    cd ai_service
    py training/generate_datasets.py
"""

import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
import pandas as pd
from pathlib import Path
import config

SEED = 42
rng = np.random.default_rng(SEED)

DATASETS_DIR = Path(__file__).parent.parent / "datasets"
DATASETS_DIR.mkdir(exist_ok=True)


# ---------------------------------------------------------------------------
# 1. Fraud Dataset  (2000 rows, 8 features)
# ---------------------------------------------------------------------------
def generate_fraud_dataset(n_samples: int = 2000) -> pd.DataFrame:
    """Generate realistic synthetic provider fraud data."""
    print(f"[generate_datasets] Generating fraud dataset ({n_samples} rows)...")

    normal_size = int(n_samples * 0.95)
    anomaly_size = n_samples - normal_size

    # Normal providers
    normal = pd.DataFrame({
        "rating_count": rng.integers(10, 500, normal_size),
        "cancellation_rate": rng.uniform(0.0, 0.15, normal_size),
        "complaint_ratio": rng.uniform(0.0, 0.10, normal_size),
        "price_variation": rng.uniform(0.0, 0.20, normal_size),
        "booking_frequency": rng.uniform(0.5, 20.0, normal_size),
        "refund_request_rate": rng.uniform(0.0, 0.08, normal_size),
        "review_spike_ratio": rng.uniform(0.0, 0.15, normal_size),
        "rating_change_rate": rng.uniform(0.0, 0.10, normal_size),
        "is_anomaly": 0,
    })

    # Anomalous providers (fraudulent patterns)
    anomalies = pd.DataFrame({
        "rating_count": rng.integers(1, 30, anomaly_size),         # very few reviews
        "cancellation_rate": rng.uniform(0.40, 1.0, anomaly_size), # very high cancellations
        "complaint_ratio": rng.uniform(0.30, 1.0, anomaly_size),   # many complaints
        "price_variation": rng.uniform(0.50, 3.0, anomaly_size),   # extreme price swings
        "booking_frequency": rng.uniform(0.01, 0.5, anomaly_size), # suspiciously rare
        "refund_request_rate": rng.uniform(0.30, 1.0, anomaly_size),
        "review_spike_ratio": rng.uniform(0.50, 1.0, anomaly_size),# fake review bursts
        "rating_change_rate": rng.uniform(0.40, 1.0, anomaly_size),
        "is_anomaly": 1,
    })

    df = pd.concat([normal, anomalies], ignore_index=True).sample(
        frac=1, random_state=SEED
    )
    out_path = DATASETS_DIR / "fraud_dataset.csv"
    df.to_csv(out_path, index=False)
    print(f"[generate_datasets] ✓ Fraud dataset saved → {out_path}")
    return df


# ---------------------------------------------------------------------------
# 2. Trust Dataset  (2000 rows, 6 features + target)
# ---------------------------------------------------------------------------
def generate_trust_dataset(n_samples: int = 2000) -> pd.DataFrame:
    """Generate realistic synthetic provider trust data with labels."""
    print(f"[generate_datasets] Generating trust dataset ({n_samples} rows)...")

    account_age = rng.integers(1, 1825, n_samples).astype(float)      # 1 day – 5 years
    completed_jobs = rng.integers(0, 500, n_samples).astype(float)
    avg_rating = rng.uniform(1.0, 5.0, n_samples)
    cancellation_rate = rng.uniform(0.0, 0.50, n_samples)
    complaint_ratio = rng.uniform(0.0, 0.40, n_samples)
    punctuality_score = rng.uniform(0.0, 1.0, n_samples)

    # Deterministic formula to create a ground-truth trust score
    raw_trust = (
        0.20 * np.clip(account_age / 365, 0, 5)       # up to 5 years
        + 0.25 * np.clip(completed_jobs / 100, 0, 5)  # up to 500 jobs
        + 0.25 * (avg_rating - 1) / 4                 # normalize 1-5 → 0-1
        - 0.15 * cancellation_rate
        - 0.10 * complaint_ratio
        + 0.05 * punctuality_score
    )
    # Scale to 0–100 and clip
    trust_score = np.clip(raw_trust * 100 / 1.0, 0, 100)
    noise = rng.normal(0, 3, n_samples)
    trust_score = np.clip(trust_score + noise, 0, 100)

    df = pd.DataFrame({
        "account_age_days": account_age,
        "completed_jobs": completed_jobs,
        "avg_rating": avg_rating,
        "cancellation_rate": cancellation_rate,
        "complaint_ratio": complaint_ratio,
        "punctuality_score": punctuality_score,
        "trust_score": trust_score,
    })

    out_path = DATASETS_DIR / "trust_dataset.csv"
    df.to_csv(out_path, index=False)
    print(f"[generate_datasets] ✓ Trust dataset saved → {out_path}")
    return df


# ---------------------------------------------------------------------------
# 3. Complaint Dataset  (1000 samples, text + label)
# ---------------------------------------------------------------------------
COMPLAINT_TEMPLATES = {
    "Financial Abuse": [
        "The caregiver took money from my mother without permission.",
        "I noticed unauthorized charges on my elderly father's account.",
        "Money was stolen from grandma's wallet by the care provider.",
        "The provider overcharged me significantly beyond the agreed price.",
        "My father's savings were withdrawn without his knowledge.",
        "The caregiver pressured my grandmother into giving cash.",
        "Suspicious financial transactions appeared after the caregiver's visit.",
        "The provider billed for services that were never rendered.",
        "I found out the carer was making fraudulent purchases on my mother's card.",
        "Funds are missing after the care worker's shifts.",
    ],
    "Service Delay": [
        "The caregiver arrived 3 hours late without any notice.",
        "The provider missed the scheduled visit completely.",
        "Service was delayed by over 2 hours and no communication was given.",
        "The caregiver did not show up for the morning shift.",
        "My mother waited alone for hours because the provider was late.",
        "The appointment was cancelled last minute with no alternative offered.",
        "Repeated lateness has been an ongoing issue with this provider.",
        "We are still waiting for the caregiver who was supposed to arrive at 9am.",
        "The service did not start on time and caused significant stress.",
        "The provider consistently fails to arrive at the scheduled time.",
    ],
    "Misconduct": [
        "The caregiver was rude and disrespectful to my father.",
        "The provider used inappropriate language during the visit.",
        "My mother was verbally abused by the care worker.",
        "The caregiver behaved aggressively and threatened my parent.",
        "Unprofessional conduct was observed during the home visit.",
        "The provider was found to be negligent in their duties.",
        "The care worker made inappropriate comments to my grandmother.",
        "My father reported feeling unsafe with the current caregiver.",
        "Physical contact was made without consent during the care session.",
        "The caregiver was disrespectful and dismissive of my mother's needs.",
    ],
    "Minor Complaint": [
        "The caregiver was slightly less attentive than usual today.",
        "I was not fully satisfied with the quality of the meal prepared.",
        "The provider forgot to water the plants as requested.",
        "There were minor communication issues during the last visit.",
        "The caregiver did not follow the specific routine we requested.",
        "I have a small complaint about the cleaning quality last session.",
        "The service was okay but not up to our usual standard.",
        "The caregiver seemed distracted during parts of the visit.",
        "Minor issue with the medication reminder schedule.",
        "The provider did not confirm the next appointment as agreed.",
    ],
}


def generate_complaint_dataset(n_samples: int = 1000) -> pd.DataFrame:
    """Generate synthetic labelled complaint dataset."""
    print(f"[generate_datasets] Generating complaint dataset ({n_samples} rows)...")

    labels = config.COMPLAINT_LABELS
    texts, label_list = [], []
    per_class = n_samples // len(labels)
    remainder = n_samples - per_class * len(labels)

    for i, label in enumerate(labels):
        templates = COMPLAINT_TEMPLATES[label]
        count = per_class + (1 if i < remainder else 0)
        for j in range(count):
            base = templates[j % len(templates)]
            # Add minor variation
            suffix_options = [
                " This needs immediate attention.",
                " Please look into this urgently.",
                " I am very concerned.",
                " This has happened multiple times.",
                " I expect a resolution soon.",
                "",
            ]
            texts.append(base + suffix_options[j % len(suffix_options)])
            label_list.append(label)

    df = pd.DataFrame({"text": texts, "label": label_list})
    df = df.sample(frac=1, random_state=SEED).reset_index(drop=True)
    df["label_id"] = df["label"].map(config.COMPLAINT_LABEL2ID)

    out_path = DATASETS_DIR / "complaint_dataset.csv"
    df.to_csv(out_path, index=False)
    print(f"[generate_datasets] ✓ Complaint dataset saved → {out_path}")
    return df


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    print("=" * 60)
    print("Senior Care AI — Dataset Generator")
    print("=" * 60)
    generate_fraud_dataset()
    generate_trust_dataset()
    generate_complaint_dataset()
    print("\n✅ All datasets generated successfully.")
    print(f"   Location: {DATASETS_DIR}")
