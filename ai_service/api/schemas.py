"""
api/schemas.py
==============
Pydantic v2 models for strict request/response validation.

All endpoints return the StandardResponse envelope — the Node.js backend
validates strictly against this contract.
"""

from typing import Any
from pydantic import BaseModel, Field, field_validator


# ---------------------------------------------------------------------------
# REQUEST MODELS
# ---------------------------------------------------------------------------

class FraudCheckRequest(BaseModel):
    """Input features for the Fraud Detection model."""
    rating_count: float = Field(..., ge=0, description="Number of ratings received")
    cancellation_rate: float = Field(..., ge=0.0, le=1.0, description="Rate of cancellations [0,1]")
    complaint_ratio: float = Field(..., ge=0.0, le=1.0, description="Ratio of complaints to bookings [0,1]")
    price_variation: float = Field(..., ge=0.0, description="Coefficient of price variation")
    booking_frequency: float = Field(..., ge=0.0, description="Average bookings per week")
    refund_request_rate: float = Field(..., ge=0.0, le=1.0, description="Rate of refund requests [0,1]")
    review_spike_ratio: float = Field(..., ge=0.0, le=1.0, description="Ratio of review spikes [0,1]")
    rating_change_rate: float = Field(..., ge=0.0, le=1.0, description="Rate of rating fluctuation [0,1]")

    model_config = {"json_schema_extra": {
        "example": {
            "rating_count": 50,
            "cancellation_rate": 0.05,
            "complaint_ratio": 0.03,
            "price_variation": 0.10,
            "booking_frequency": 8.0,
            "refund_request_rate": 0.01,
            "review_spike_ratio": 0.05,
            "rating_change_rate": 0.02,
        }
    }}


class TrustScoreRequest(BaseModel):
    """Input features for the Trust Scoring model."""
    account_age_days: float = Field(..., ge=0, description="Days since provider account creation")
    completed_jobs: float = Field(..., ge=0, description="Total completed care jobs")
    avg_rating: float = Field(..., ge=1.0, le=5.0, description="Average rating [1.0, 5.0]")
    cancellation_rate: float = Field(..., ge=0.0, le=1.0, description="Rate of cancellations [0,1]")
    complaint_ratio: float = Field(..., ge=0.0, le=1.0, description="Ratio of complaints [0,1]")
    punctuality_score: float = Field(..., ge=0.0, le=1.0, description="Punctuality score [0,1]")

    model_config = {"json_schema_extra": {
        "example": {
            "account_age_days": 180,
            "completed_jobs": 50,
            "avg_rating": 4.5,
            "cancellation_rate": 0.05,
            "complaint_ratio": 0.02,
            "punctuality_score": 0.90,
        }
    }}


class ComplaintClassifyRequest(BaseModel):
    """Input for complaint text classification."""
    text: str = Field(
        ...,
        min_length=5,
        max_length=2000,
        description="The full complaint text to classify",
    )

    @field_validator("text")
    @classmethod
    def strip_text(cls, v: str) -> str:
        return v.strip()

    model_config = {"json_schema_extra": {
        "example": {
            "text": "The caregiver took money from my elderly mother without permission."
        }
    }}


# ---------------------------------------------------------------------------
# RESPONSE MODELS
# ---------------------------------------------------------------------------

class StandardResponse(BaseModel):
    """
    Mandatory response envelope for ALL AI service endpoints.
    The Node.js backend validates strictly against this schema.
    """
    model_name: str = Field(..., description="Logical model identifier")
    model_version: str = Field(..., description="Semantic version of the model used")
    prediction: dict[str, Any] = Field(..., description="Model-specific prediction payload")
    confidence: float = Field(..., ge=0.0, le=1.0, description="Overall confidence score")
    latency_ms: int = Field(..., ge=0, description="Total inference latency in milliseconds")

    model_config = {"json_schema_extra": {
        "example": {
            "model_name": "fraud_detection",
            "model_version": "1.0.0",
            "prediction": {
                "fraud_score": 0.12,
                "risk_level": "LOW",
            },
            "confidence": 0.88,
            "latency_ms": 15,
        }
    }}


class HealthResponse(BaseModel):
    """Response model for GET /health."""
    status: str
    service: str
    model_versions: dict[str, str]
    inference_modes: dict[str, str]
    timestamp: str
