"""
api/routes/complaint.py
=======================
POST /ticket-classify endpoint.

Classifies complaint text using fine-tuned BERT
(or rule-based fallback if BERT model not yet trained).
Returns the StandardResponse envelope.

The AI is advisory only — it never mutates business state.
"""

import time
import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

from fastapi import APIRouter, Request, HTTPException
from api.schemas import ComplaintClassifyRequest, StandardResponse
from core.response import build_response
from core.logging_config import get_logger
import config

logger = get_logger(__name__)
router = APIRouter()


@router.post(
    "/ticket-classify",
    response_model=StandardResponse,
    summary="Complaint Classification",
    description=(
        "Classifies a complaint text into: Financial Abuse, Service Delay, "
        "Misconduct, or Minor Complaint. Returns category, severity score, "
        "and per-class confidence. Uses fine-tuned BERT when available, "
        "falls back to rule-based classifier otherwise."
    ),
    tags=["Models"],
)
async def ticket_classify(
    request: Request, payload: ComplaintClassifyRequest
) -> StandardResponse:
    start = time.perf_counter()

    complaint_module = request.app.state.complaint_module

    try:
        result = complaint_module.predict_complaint(payload.text)
    except Exception as e:
        logger.error(f"Complaint inference error: {e}", exc_info=True)
        raise HTTPException(
            status_code=500, detail=f"Complaint classification failed: {str(e)}"
        )

    response = build_response(
        model_name="complaint_classification",
        model_version=config.COMPLAINT_MODEL_VERSION,
        prediction={
            "category": result["category"],
            "severity_score": result["severity_score"],
            "per_class_confidence": result["per_class_confidence"],
            "inference_mode": result["inference_mode"],
        },
        confidence=result["confidence"],
        start_time=start,
    )

    logger.info(
        f"POST /ticket-classify | category={result['category']} | "
        f"severity={result['severity_score']} | "
        f"mode={result['inference_mode']} | "
        f"latency={response['latency_ms']}ms"
    )

    return StandardResponse(**response)
