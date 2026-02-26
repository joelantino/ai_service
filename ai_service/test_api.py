"""Quick contract validation test for all API endpoints."""
import urllib.request
import json

BASE = "http://127.0.0.1:8765"

def post(path, data):
    req = urllib.request.Request(
        BASE + path,
        json.dumps(data).encode(),
        {"Content-Type": "application/json"}
    )
    r = urllib.request.urlopen(req)
    return json.loads(r.read())

def get(path):
    r = urllib.request.urlopen(BASE + path)
    return json.loads(r.read())

REQUIRED_KEYS = ["model_name", "model_version", "prediction", "confidence", "latency_ms"]

results = {}

# Health
health = get("/health")
print(f"GET /health → status={health['status']} | versions={health['model_versions']}")

# Fraud check
fraud_resp = post("/fraud-check", {
    "rating_count": 50, "cancellation_rate": 0.05, "complaint_ratio": 0.03,
    "price_variation": 0.10, "booking_frequency": 8.0, "refund_request_rate": 0.01,
    "review_spike_ratio": 0.05, "rating_change_rate": 0.02
})
fraud_valid = all(k in fraud_resp for k in REQUIRED_KEYS)
results["fraud"] = fraud_valid
print(f"\nPOST /fraud-check")
print(f"  contract_valid : {fraud_valid}")
print(f"  model_version  : {fraud_resp['model_version']}")
print(f"  latency_ms     : {fraud_resp['latency_ms']}")
print(f"  prediction     : {fraud_resp['prediction']}")

# Trust score
trust_resp = post("/trust-score", {
    "account_age_days": 15, "completed_jobs": 5, "avg_rating": 4.2,
    "cancellation_rate": 0.05, "complaint_ratio": 0.02, "punctuality_score": 0.90
})
trust_valid = all(k in trust_resp for k in REQUIRED_KEYS)
results["trust"] = trust_valid
print(f"\nPOST /trust-score")
print(f"  contract_valid : {trust_valid}")
print(f"  model_version  : {trust_resp['model_version']}")
print(f"  latency_ms     : {trust_resp['latency_ms']}")
print(f"  prediction     : {trust_resp['prediction']}")

# Ticket classify
complaint_resp = post("/ticket-classify", {
    "text": "The caregiver took money from my elderly mother without permission."
})
complaint_valid = all(k in complaint_resp for k in REQUIRED_KEYS)
results["complaint"] = complaint_valid
print(f"\nPOST /ticket-classify")
print(f"  contract_valid : {complaint_valid}")
print(f"  model_version  : {complaint_resp['model_version']}")
print(f"  latency_ms     : {complaint_resp['latency_ms']}")
print(f"  prediction     : {complaint_resp['prediction']}")

all_ok = all(results.values())
print(f"\n{'='*50}")
print(f"ALL ENDPOINTS PASSED: {all_ok}")
print(f"{'='*50}")
