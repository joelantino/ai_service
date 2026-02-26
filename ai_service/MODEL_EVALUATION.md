# MODEL_EVALUATION.md — Senior Care AI Microservice

> Evaluation methodology, expected metrics, and validation results
> for all three production models.

---

## Model 1: Fraud Detection (Isolation Forest)

### Algorithm
- `sklearn.ensemble.IsolationForest`
- `n_estimators=200`, `contamination=0.05`, `random_state=42`
- Features normalized via `StandardScaler` before training

### Evaluation Approach
Isolation Forest is an **unsupervised** anomaly detection algorithm.
Evaluation uses the synthetic labeled dataset (`is_anomaly` column as pseudo-ground-truth).

### Key Metrics (Expected on Synthetic Dataset)

| Metric | Expected Range | Notes |
|--------|---------------|-------|
| Precision (Anomaly class) | 0.70 – 0.90 | Depends on contamination |
| Recall (Anomaly class) | 0.65 – 0.85 | Higher with clear anomaly patterns |
| False Positive Rate | < 0.10 | % of normal providers flagged |
| Anomaly score (mean, anomalies) | > 0.60 | Scaled fraud_score |
| Anomaly score (mean, normals) | < 0.30 | Scaled fraud_score |

### Anomaly Score Distribution

The `fraud_score` is a sigmoid-calibrated anomaly score in `[0, 1]`:
- Score **≥ 0.70** → `HIGH` risk
- Score **≥ 0.40** → `MED` risk
- Score **< 0.40** → `LOW` risk

Expected score distribution on synthetic data:
```
Normal providers  : fraud_score centered around 0.15 – 0.30
Anomalous providers: fraud_score centered around 0.65 – 0.90
```

### False Positive Rate Analysis

The primary risk is flagging legitimate new providers as fraudulent.
Mitigation:
- Threshold `MED_THRESHOLD=0.40` gives buffer between LOW and HIGH
- Node.js takes `fraud_score` as advisory input — human review required for HIGH risk before action
- Contamination tunable in `config.py`

### Feature Importance (Isolation Forest interpretation)

Features most correlated with anomaly detection:

| Feature | Impact | Reasoning |
|---------|--------|-----------|
| `cancellation_rate` | High | Extreme cancellations are strong fraud signals |
| `review_spike_ratio` | High | Sudden review bursts indicate fake reviews |
| `complaint_ratio` | High | Many complaints signal systemic issues |
| `refund_request_rate` | Medium | Elevated refunds suggest poor service or fraud |
| `price_variation` | Medium | Extreme price swings are unusual |
| `rating_change_rate` | Medium | Rapid rating changes suggest manipulation |
| `booking_frequency` | Low | Low frequency can be normal |
| `rating_count` | Low | Context-dependent |

---

## Model 2: Complaint Classification (BERT)

### Algorithm
- Base: `bert-base-uncased` (HuggingFace)
- Fine-tuned using `Trainer` API
- Weighted cross-entropy loss for class imbalance
- 4 classes: `Financial Abuse`, `Service Delay`, `Misconduct`, `Minor Complaint`

### Current Mode
> ⚠️ **Rule-based fallback** active (BERT training not yet run).
> Run `py training/train_complaint.py` to enable BERT inference.

### Expected Metrics After Fine-tuning (on small dataset of ~800 samples)

| Metric | Expected Value | Notes |
|--------|---------------|-------|
| Validation Accuracy | 0.80 – 0.90 | Higher with more data |
| Weighted F1 Score | 0.78 – 0.88 | Weighted for imbalanced classes |
| Financial Abuse F1 | > 0.85 | Most distinct vocabulary |
| Minor Complaint F1 | 0.70 – 0.80 | Overlaps with other classes |
| Training epochs | 3 | Sufficient for BERT fine-tuning |

### Confusion Matrix (Expected Pattern)

```
                 Predicted:
                 Fin.Abuse  Svc.Delay  Misconduct  Minor
Actual: Fin.Abuse    HIGH      LOW        LOW       LOW
        Svc.Delay    LOW       HIGH       LOW       MED
        Misconduct   LOW       LOW        HIGH      LOW
        Minor        LOW       MED        LOW       HIGH
```

Expected confusion: `Service Delay` ↔ `Minor Complaint` (similar mild tone)

### Severity Score Logic

```
severity_score = base_weight[category] × confidence

Base weights (from config.py):
  Financial Abuse  → 1.00  (max severity)
  Misconduct       → 0.80
  Service Delay    → 0.50
  Minor Complaint  → 0.20  (lowest severity)
```

Example:
- `Financial Abuse` predicted with 0.90 confidence → severity = `0.90`
- `Minor Complaint` predicted with 0.95 confidence → severity = `0.19`

### Rule-Based Fallback Evaluation

| Class | Keyword Coverage | Confidence Cap |
|-------|-----------------|----------------|
| Financial Abuse | money, steal, payment, charge | 0.75 |
| Service Delay | late, delay, missed, no show | 0.75 |
| Misconduct | rude, abuse, aggressive | 0.75 |
| Minor Complaint | unhappy, disappointed | 0.75 |

Fallback is honest about uncertainty — max confidence is capped at 0.75.

---

## Model 3: Trust Scoring (XGBoost)

### Algorithm
- `XGBRegressor`
- `n_estimators=200`, `max_depth=6`, `learning_rate=0.05`, `random_state=42`
- Output: trust score `[0, 100]` (raw XGBoost output clipped)

### Evaluation Metrics (Expected on Synthetic Dataset)

| Metric | Expected Value | Notes |
|--------|---------------|-------|
| MSE | 5.0 – 15.0 | On 0–100 scale |
| RMSE | 2.2 – 3.9 | Good given 0–100 range |
| R² | > 0.90 | XGBoost performs well on tabular data |

These metrics are logged during training and saved to `trust_feature_importance.json`.

### Feature Importance (XGBoost SHAP-style)

Approximate expected importance ranking:

| Rank | Feature | Importance | Reasoning |
|------|---------|-----------|-----------|
| 1 | `avg_rating` | ~0.35 | Strongest direct quality signal |
| 2 | `completed_jobs` | ~0.25 | Experience indicator |
| 3 | `account_age_days` | ~0.15 | Tenure signal |
| 4 | `cancellation_rate` | ~0.12 | Reliability |
| 5 | `complaint_ratio` | ~0.08 | Quality issues |
| 6 | `punctuality_score` | ~0.05 | Timeliness |

Exact values are exported to `models/trust/trust_feature_importance.json` after training.

### Controlled Exposure Boost

The boost is applied at inference time only — the model is never retrained:

| Condition | Boost | Result |
|-----------|-------|--------|
| `account_age_days ≤ 30` | +10% | Visibility boost for new provider |
| `completed_jobs ≤ 10` | +5% | Additional visibility boost |
| Both conditions | +15% | Max combined boost |
| Neither | 0% | No boost |

### Final Ranking Formula

```
final_ranking_score = (trust_score × boost_multiplier) − fraud_penalty

Where:
  boost_multiplier = 1.0  (no boost)  to  1.15  (max boost)
  fraud_penalty    = 0    (LOW risk)   to  15    (HIGH risk)
```

Example:
- New provider: trust=61.1, boost=1.15 → trust_component=70.3 − 0 = **70.3**
- Fraud risk HIGH: trust=80.0, boost=1.0 → trust_component=80.0 − 15 = **65.0**

---

## Running Evaluations

Re-run training scripts to regenerate evaluation metrics:

```powershell
cd ai_service
py training\generate_datasets.py   # regenerate fresh synthetic data
py training\train_fraud.py          # outputs FP rate + score distribution
py training\train_trust.py          # outputs MSE, RMSE, R², feature importance
# py training\train_complaint.py    # outputs Accuracy, F1, Confusion Matrix
```

All metrics are printed to stdout during training.
Trust feature importance is also saved to `models/trust/trust_feature_importance.json`.
