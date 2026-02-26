"""
api/routes/trust.py
===================
POST /trust-score endpoint.

Runs XGBoost trust scoring + exposure boost + final ranking computation.
Returns the StandardResponse envelope with trust_score and final_ranking_score.

The AI is advisory only — it never mutates business state.
"""

import time
import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

from fastapi import APIRouter, Request, HTTPException
from api.schemas import TrustScoreRequest, StandardResponse
from core.response import build_response
from core.logging_config import get_logger
import config

logger = get_logger(__name__)
router = APIRouter()


@router.post(
    "/trust-score",
    response_model=StandardResponse,
    summary="Trust Scoring",
    description=(
        "Predicts provider trust score (0–100) using XGBoost. "
        "Applies controlled exposure boost for new providers. "
        "Returns final_ranking_score computed from trust + fraud penalty."
    ),
    tags=["Models"],
)
async def trust_score(request: Request, payload: TrustScoreRequest) -> StandardResponse:
    start = time.perf_counter()

    trust_module = request.app.state.trust_module
    ranking_module = request.app.state.ranking_module

    try:
        features = payload.model_dump()
        trust_result = trust_module.predict_trust(features)

        # Compute final ranking — without fraud context here,
        # use LOW as default (Node.js should call /fraud-check separately
        # and combine scores as needed).
        ranking_result = ranking_module.compute_final_ranking(
            trust_score=trust_result["trust_score"],
            boost_multiplier=trust_result["boost_multiplier"],
            risk_level="LOW",  # Node.js merges fraud risk separately
        )
    except Exception as e:
        logger.error(f"Trust inference error: {e}", exc_info=True)
        raise HTTPException(status_code=500, detail=f"Trust inference failed: {str(e)}")

    # Confidence: normalise trust_score to [0,1]
    confidence = round(trust_result["trust_score"] / 100.0, 4)

    response = build_response(
        model_name="trust_scoring",
        model_version=config.TRUST_MODEL_VERSION,
        prediction={
            # `score` is the canonical field — stored in provider_trust_scores.score
            "score": trust_result["trust_score"],
            "base_score": trust_result["base_trust_score"],
            "boost_multiplier": trust_result["boost_multiplier"],
            "boost_applied": trust_result["boost_applied"],
            "final_ranking_score": ranking_result["final_ranking_score"],
        },
        confidence=confidence,
        start_time=start,
    )

    logger.info(
        f"POST /trust-score | trust={trust_result['trust_score']} | "
        f"boost={trust_result['boost_applied']} | "
        f"ranking={ranking_result['final_ranking_score']} | "
        f"latency={response['latency_ms']}ms"
    )

    return StandardResponse(**response)
