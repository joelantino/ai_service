"""
api/routes/fraud.py
===================
POST /fraud-check endpoint.

Accepts provider feature data, runs Isolation Forest inference,
and returns the StandardResponse envelope.

The AI is advisory only — it never mutates business state.
"""

import time
import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

from fastapi import APIRouter, Request, HTTPException
from api.schemas import FraudCheckRequest, StandardResponse
from core.response import build_response
from core.logging_config import get_logger
import config

logger = get_logger(__name__)
router = APIRouter()


@router.post(
    "/fraud-check",
    response_model=StandardResponse,
    summary="Fraud Detection",
    description=(
        "Analyzes provider behavioral features using Isolation Forest "
        "and returns a fraud score (0–1) with a risk level (LOW/MED/HIGH)."
    ),
    tags=["Models"],
)
async def fraud_check(request: Request, payload: FraudCheckRequest) -> StandardResponse:
    start = time.perf_counter()

    fraud_module = request.app.state.fraud_module

    try:
        features = payload.model_dump()
        prediction = fraud_module.predict_fraud(features)
    except Exception as e:
        logger.error(f"Fraud inference error: {e}", exc_info=True)
        raise HTTPException(status_code=500, detail=f"Fraud inference failed: {str(e)}")

    # Confidence = 1 - risk_score  (higher risk → lower confidence in legitimacy)
    confidence = round(1.0 - prediction["risk_score"], 4)

    response = build_response(
        model_name="fraud_detection",
        model_version=config.FRAUD_MODEL_VERSION,
        prediction={
            "risk_score": prediction["risk_score"],
            "risk_level": prediction["risk_level"],
            "explanation_vector": prediction["explanation_vector"],
        },
        confidence=confidence,
        start_time=start,
    )

    logger.info(
        f"POST /fraud-check | risk={prediction['risk_level']} | "
        f"risk_score={prediction['risk_score']} | latency={response['latency_ms']}ms"
    )

    return StandardResponse(**response)
