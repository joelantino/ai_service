"""
api/main.py
===========
FastAPI application factory for the Senior Care AI Microservice.

Models are loaded ONCE at startup into app.state.
All endpoints are stateless — same input always produces same output.
The service is idempotent and safe to retry.

Start with uvicorn:
    cd ai_service
    uvicorn api.main:app --host 0.0.0.0 --port 8000 --workers 2

Or with Gunicorn + uvicorn workers (production):
    gunicorn api.main:app -w 2 -k uvicorn.workers.UvicornWorker \
        --bind 0.0.0.0:8000 --timeout 30
"""

import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from contextlib import asynccontextmanager
from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

from api.routes import fraud as fraud_router
from api.routes import trust as trust_router
from api.routes import complaint as complaint_router
from api.routes import health as health_router

from inference import fraud_inference
from inference import trust_inference
from inference import complaint_inference
from inference import ranking

from core.logging_config import get_logger
import config

logger = get_logger(__name__)


# ---------------------------------------------------------------------------
# Startup / Shutdown — load all models once
# ---------------------------------------------------------------------------
@asynccontextmanager
async def lifespan(app: FastAPI):
    """Load all models at startup, clean up on shutdown."""
    logger.info("=" * 60)
    logger.info("Senior Care AI Microservice — Starting Up")
    logger.info(f"  Fraud model version     : {config.FRAUD_MODEL_VERSION}")
    logger.info(f"  Trust model version     : {config.TRUST_MODEL_VERSION}")
    logger.info(f"  Complaint model version : {config.COMPLAINT_MODEL_VERSION}")
    logger.info("=" * 60)

    # Load Fraud model
    logger.info("Loading Fraud Detection model...")
    fraud_inference.load_fraud_model()
    app.state.fraud_module = fraud_inference

    # Load Trust model
    logger.info("Loading Trust Scoring model...")
    trust_inference.load_trust_model()
    app.state.trust_module = trust_inference

    # Load Complaint model (BERT or rule-based fallback)
    logger.info("Loading Complaint Classification model...")
    complaint_inference.load_complaint_model()
    app.state.complaint_module = complaint_inference

    # Ranking module (no model file needed — pure computation)
    app.state.ranking_module = ranking

    logger.info("✅ All models loaded. Service ready.")

    yield

    # Shutdown
    logger.info("Senior Care AI Microservice — Shutting down.")


# ---------------------------------------------------------------------------
# App factory
# ---------------------------------------------------------------------------
def create_app() -> FastAPI:
    app = FastAPI(
        title="Senior Care AI Microservice",
        description=(
            "AI advisory service for the Senior Care Marketplace. "
            "Provides fraud detection, trust scoring, and complaint classification. "
            "Advisory only — never mutates business state."
        ),
        version="1.0.0",
        docs_url="/docs",
        redoc_url="/redoc",
        lifespan=lifespan,
    )

    # CORS (restrict in production — allow Node.js backend origin)
    app.add_middleware(
        CORSMiddleware,
        allow_origins=["*"],   # Restrict to Node.js service host in prod
        allow_credentials=False,
        allow_methods=["GET", "POST"],
        allow_headers=["Content-Type", "Authorization", "X-AI-Service-Key"],
    )

    # --- Internal API Key Middleware (production security) ---
    @app.middleware("http")
    async def api_key_middleware(request: Request, call_next):
        """
        If AI_SERVICE_API_KEY is set, validate X-AI-Service-Key header on
        all endpoints except /health (Docker health checks must always pass).
        """
        if config.AI_SERVICE_API_KEY and request.url.path not in ("/health",):
            key = request.headers.get("X-AI-Service-Key", "")
            if key != config.AI_SERVICE_API_KEY:
                return JSONResponse(
                    status_code=401,
                    content={"error": "Unauthorized", "detail": "Invalid or missing AI service key."}
                )
        return await call_next(request)

    # --- Routes ---
    app.include_router(fraud_router.router)
    app.include_router(trust_router.router)
    app.include_router(complaint_router.router)
    app.include_router(health_router.router)

    # --- Global exception handler ---
    @app.exception_handler(Exception)
    async def global_exception_handler(request: Request, exc: Exception):
        logger.error(f"Unhandled error on {request.url}: {exc}", exc_info=True)
        return JSONResponse(
            status_code=500,
            content={
                "error": "Internal server error",
                "detail": str(exc),
                "path": str(request.url),
            },
        )

    return app


# ---------------------------------------------------------------------------
# App instance
# ---------------------------------------------------------------------------
app = create_app()
