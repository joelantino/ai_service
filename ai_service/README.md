# Senior Care AI Microservice

> **Advisory-only AI service** for the Senior Care Marketplace.
> Stateless | Idempotent | REST-based | Integrates with Node.js monolith

---

## 📁 Project Structure

```
senior-care-ai/
├── .gitignore
└── ai_service/
    ├── config.py                   ← Central config (thresholds, paths, versions)
    ├── requirements.txt
    ├── Dockerfile
    ├── README.md
    ├── MODEL_EVALUATION.md
    │
    ├── core/
    │   ├── response.py             ← StandardResponse builder
    │   ├── features.py             ← Feature list constants
    │   └── logging_config.py       ← Structured logger
    │
    ├── training/                   ← One-time offline training
    │   ├── generate_datasets.py
    │   ├── train_fraud.py
    │   ├── train_trust.py
    │   └── train_complaint.py
    │
    ├── inference/                  ← Production inference (loaded at startup)
    │   ├── fraud_inference.py
    │   ├── trust_inference.py
    │   ├── complaint_inference.py
    │   └── ranking.py
    │
    ├── api/
    │   ├── main.py                 ← FastAPI app factory + lifespan
    │   ├── schemas.py              ← Pydantic v2 request/response models
    │   └── routes/
    │       ├── fraud.py            ← POST /fraud-check
    │       ├── trust.py            ← POST /trust-score
    │       ├── complaint.py        ← POST /ticket-classify
    │       └── health.py           ← GET /health
    │
    ├── models/
    │   ├── fraud/                  ← fraud_model.pkl, fraud_scaler.pkl
    │   ├── trust/                  ← trust_model.pkl, trust_feature_importance.json
    │   └── complaint_bert/         ← Fine-tuned BERT (after train_complaint.py)
    │
    └── datasets/                   ← Generated synthetic datasets
```

---

## ⚡ Quick Start

### 1. Set up virtual environment

```powershell
cd senior-care-ai\ai_service
py -m venv venv
.\venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

### 2. Generate datasets

```powershell
py training\generate_datasets.py
```

### 3. Train models

```powershell
# Fraud Detection (Isolation Forest) — fast, runs in seconds
py training\train_fraud.py

# Trust Scoring (XGBoost) — fast, runs in seconds
py training\train_trust.py

# Complaint Classification (BERT) — ⚠️ resource-intensive, requires GPU
# py training\train_complaint.py
# → If skipped, service uses rule-based fallback automatically
```

### 4. Start the API server

```powershell
# From ai_service directory, with venv active
uvicorn api.main:app --host 0.0.0.0 --port 8000 --reload
```

### 5. Verify

```powershell
curl http://localhost:8000/health
```

---

## 🌐 API Endpoints

| Method | Endpoint | Description |
|--------|----------|-------------|
| `POST` | `/fraud-check` | Fraud detection (Isolation Forest) |
| `POST` | `/trust-score` | Trust scoring + exposure boost (XGBoost) |
| `POST` | `/ticket-classify` | Complaint classification (BERT/fallback) |
| `GET` | `/health` | Service health + model versions |
| `GET` | `/docs` | Swagger UI |
| `GET` | `/redoc` | ReDoc documentation |

---

## 📦 Response Contract

Every endpoint returns this exact envelope (validated by Node.js backend):

```json
{
  "model_name": "string",
  "model_version": "string",
  "prediction": { "...model-specific..." },
  "confidence": 0.95,
  "latency_ms": 23
}
```

---

## 📥 Request / Response Examples

### POST /fraud-check

```json
// Request
{
  "rating_count": 50,
  "cancellation_rate": 0.05,
  "complaint_ratio": 0.03,
  "price_variation": 0.10,
  "booking_frequency": 8.0,
  "refund_request_rate": 0.01,
  "review_spike_ratio": 0.05,
  "rating_change_rate": 0.02
}

// Response
{
  "model_name": "fraud_detection",
  "model_version": "1.0.0",
  "prediction": {
    "fraud_score": 0.08,
    "risk_level": "LOW"
  },
  "confidence": 0.92,
  "latency_ms": 12
}
```

### POST /trust-score

```json
// Request
{
  "account_age_days": 15,
  "completed_jobs": 5,
  "avg_rating": 4.2,
  "cancellation_rate": 0.05,
  "complaint_ratio": 0.02,
  "punctuality_score": 0.90
}

// Response
{
  "model_name": "trust_scoring",
  "model_version": "1.0.0",
  "prediction": {
    "trust_score": 68.2,
    "base_trust_score": 61.1,
    "boost_multiplier": 1.15,
    "boost_applied": true,
    "final_ranking_score": 78.43,
    "trust_component": 78.43
  },
  "confidence": 0.68,
  "latency_ms": 8
}
```

### POST /ticket-classify

```json
// Request
{
  "text": "The caregiver took money from my elderly mother without permission."
}

// Response
{
  "model_name": "complaint_classification",
  "model_version": "1.0.0",
  "prediction": {
    "category": "Financial Abuse",
    "severity_score": 0.82,
    "per_class_confidence": {
      "Financial Abuse": 0.82,
      "Service Delay": 0.05,
      "Misconduct": 0.09,
      "Minor Complaint": 0.04
    },
    "inference_mode": "rule_based_fallback"
  },
  "confidence": 0.82,
  "latency_ms": 3
}
```

---

## 🔄 Node.js Integration Flow

```
Node.js Backend
     │
     ├─ 1. Compute features from PostgreSQL
     ├─ 2. Enqueue AI job to worker queue
     │
     └─ Worker
          ├─ POST /fraud-check   → get risk_level
          ├─ POST /trust-score   → get trust_score + final_ranking_score
          ├─ POST /ticket-classify → get category + severity
          └─ Node updates DB transactionally (AI result is advisory input only)
```

**AI service guarantees:**
- ✅ Same input → same output (idempotent)
- ✅ No database connections
- ✅ No state mutation
- ✅ Safe to retry
- ✅ Responds within 500ms for structured models

---

## 🐳 Docker Deployment

```powershell
# Build
docker build -t senior-care-ai .

# Run
docker run -p 8000:8000 senior-care-ai

# With volume mounts for pre-trained models
docker run -p 8000:8000 \
  -v "$(pwd)\models:/app/models" \
  senior-care-ai
```

---

## ⚙️ Configuration

All thresholds and parameters are in `config.py`:

| Setting | Default | Description |
|---------|---------|-------------|
| `FRAUD_CONTAMINATION` | `0.05` | Expected fraud rate in training data |
| `FRAUD_HIGH_THRESHOLD` | `0.70` | Score → HIGH risk |
| `FRAUD_MED_THRESHOLD` | `0.40` | Score → MED risk |
| `NEW_PROVIDER_AGE_DAYS` | `30` | Age boost threshold |
| `NEW_PROVIDER_AGE_BOOST` | `0.10` | +10% visibility boost |
| `FEW_JOBS_BOOST` | `0.05` | +5% additional boost |
| `FRAUD_HIGH_PENALTY` | `15.0` | Ranking penalty for HIGH fraud |
| `FRAUD_MED_PENALTY` | `5.0` | Ranking penalty for MED fraud |

---

## 🔐 Security

- AI service **never** connects to PostgreSQL
- AI service **never** triggers workflows
- Input validated strictly via Pydantic v2
- Non-root Docker user
- No secrets in code — use environment variables for production keys
