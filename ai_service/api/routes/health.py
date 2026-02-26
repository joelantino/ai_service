"""
api/routes/health.py
====================
GET /health endpoint.

Returns service status, loaded model versions, and inference modes.
Used by Docker health checks, load balancers, and Node.js workers
to verify AI service availability before dispatching jobs.
"""

import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

from datetime import datetime, timezone
from fastapi import APIRouter, Request
from api.schemas import HealthResponse
from core.logging_config import get_logger
import config

logger = get_logger(__name__)
router = APIRouter()


@router.get(
    "/health",
    response_model=HealthResponse,
    summary="Health Check",
    description="Returns service status and loaded model versions.",
    tags=["Operations"],
)
async def health(request: Request) -> HealthResponse:
    # Determine complaint inference mode
    complaint_mode = (
        "bert"
        if getattr(request.app.state.complaint_module, "_use_bert", False)
        else "rule_based_fallback"
    )

    response = HealthResponse(
        status="ok",
        service="senior-care-ai",
        model_versions={
            "fraud_detection": config.FRAUD_MODEL_VERSION,
            "trust_scoring": config.TRUST_MODEL_VERSION,
            "complaint_classification": config.COMPLAINT_MODEL_VERSION,
        },
        inference_modes={
            "fraud_detection": "isolation_forest",
            "trust_scoring": "xgboost",
            "complaint_classification": complaint_mode,
        },
        timestamp=datetime.now(timezone.utc).isoformat(),
    )

    logger.debug(f"GET /health | status=ok | complaint_mode={complaint_mode}")
    return response
