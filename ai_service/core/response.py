"""
core/response.py
================
Builds the mandatory StandardResponse contract for all API endpoints.

Every endpoint response MUST include:
  - model_name
  - model_version
  - prediction  (dict)
  - confidence  (float 0-1)
  - latency_ms  (int)
"""

import time
from typing import Any


def build_response(
    model_name: str,
    model_version: str,
    prediction: dict[str, Any],
    confidence: float,
    start_time: float,
) -> dict[str, Any]:
    """
    Build the standard API response envelope.

    Parameters
    ----------
    model_name    : Logical name of the model (e.g. "fraud_detection")
    model_version : Semantic version from config (e.g. "1.0.0")
    prediction    : Raw prediction payload (model-specific dict)
    confidence    : Overall confidence score 0.0 – 1.0
    start_time    : Unix timestamp (float) captured at request start
                    (use time.perf_counter() or time.time())

    Returns
    -------
    dict matching the StandardResponse Pydantic schema
    """
    elapsed_ms = int((time.perf_counter() - start_time) * 1000)

    return {
        "model_name": model_name,
        "model_version": model_version,
        "prediction": prediction,
        "confidence": round(float(confidence), 4),
        "latency_ms": elapsed_ms,
    }
