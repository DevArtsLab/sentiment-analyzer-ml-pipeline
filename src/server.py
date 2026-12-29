"""
Model Deployment API: FastAPI server for serving ML predictions.

Demonstrates production-ready model serving including:
- RESTful API endpoints for predictions
- Health checks and monitoring
- Model versioning support
- Request/response logging
"""

import logging
import os
import time
from contextlib import asynccontextmanager
from typing import List, Optional

from fastapi import FastAPI, HTTPException, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from pipeline import SentimentPipeline

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


# =============================================================================
# REQUEST/RESPONSE MODELS
# =============================================================================


class PredictionRequest(BaseModel):
    """Request model for sentiment prediction."""

    texts: List[str] = Field(..., min_length=1, description="List of texts to analyze")

    class Config:
        json_schema_extra = {
            "example": {"texts": ["This product is amazing!", "Terrible experience."]}
        }


class PredictionResult(BaseModel):
    """Individual prediction result."""

    text: str
    sentiment: str
    confidence: float


class PredictionResponse(BaseModel):
    """Response model for sentiment prediction."""

    predictions: List[PredictionResult]
    model_version: str
    processing_time_ms: float


class HealthResponse(BaseModel):
    """Health check response."""

    status: str
    model_loaded: bool
    model_version: str
    model_metrics: dict


# =============================================================================
# APPLICATION SETUP
# =============================================================================

# Global pipeline instance
pipeline: Optional[SentimentPipeline] = None


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Load model on startup, cleanup on shutdown."""
    global pipeline

    logger.info("Loading ML model...")
    pipeline = SentimentPipeline(model_dir="models")

    try:
        pipeline.load_model(version="v1")
        logger.info("Model loaded successfully")
    except FileNotFoundError:
        logger.warning("No trained model found. Run pipeline.py first to train.")

    yield

    logger.info("Shutting down...")


app = FastAPI(
    title="ML Pipeline Demo API",
    description="Sentiment analysis model deployment with CDN-ready static assets",
    version="1.0.0",
    lifespan=lifespan,
)

# CORS middleware for CDN compatibility
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
    expose_headers=["X-Request-ID", "X-Processing-Time"],
)

# Mount static files (served via CDN in production)
static_dir = os.path.join(os.path.dirname(__file__), "..", "static")
if os.path.exists(static_dir):
    app.mount("/static", StaticFiles(directory=static_dir), name="static")


# =============================================================================
# MIDDLEWARE
# =============================================================================


@app.middleware("http")
async def add_cache_headers(request: Request, call_next):
    """Add CDN-friendly cache headers to responses."""
    response = await call_next(request)

    # Cache static assets aggressively
    if request.url.path.startswith("/static"):
        response.headers["Cache-Control"] = "public, max-age=31536000, immutable"
        response.headers["CDN-Cache-Control"] = "max-age=31536000"

    # Don't cache API responses
    elif request.url.path.startswith("/api"):
        response.headers["Cache-Control"] = "no-store, no-cache, must-revalidate"
        response.headers["Surrogate-Control"] = "no-store"

    return response


# =============================================================================
# API ENDPOINTS
# =============================================================================


@app.get("/", response_class=JSONResponse)
async def root():
    """API root endpoint."""
    return {
        "service": "ML Pipeline Demo",
        "version": "1.0.0",
        "endpoints": {
            "predict": "/api/v1/predict",
            "health": "/api/v1/health",
            "docs": "/docs",
        },
    }


@app.get("/api/v1/health", response_model=HealthResponse)
async def health_check():
    """Health check endpoint for monitoring."""
    global pipeline

    model_loaded = pipeline is not None and pipeline.model is not None

    return HealthResponse(
        status="healthy" if model_loaded else "degraded",
        model_loaded=model_loaded,
        model_version="v1" if model_loaded else "none",
        model_metrics=pipeline.metrics if model_loaded else {},
    )


@app.post("/api/v1/predict", response_model=PredictionResponse)
async def predict(request: PredictionRequest):
    """
    Predict sentiment for given texts.

    Returns sentiment (positive/negative) with confidence scores.
    """
    global pipeline

    if pipeline is None or pipeline.model is None:
        raise HTTPException(
            status_code=503, detail="Model not loaded. Please train the model first."
        )

    start_time = time.time()

    try:
        results = pipeline.predict(request.texts)
        processing_time = (time.time() - start_time) * 1000

        return PredictionResponse(
            predictions=[PredictionResult(**r) for r in results],
            model_version="v1",
            processing_time_ms=round(processing_time, 2),
        )

    except Exception as e:
        logger.error(f"Prediction error: {str(e)}")
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/api/v1/batch-predict")
async def batch_predict(request: PredictionRequest):
    """
    Batch prediction endpoint for larger datasets.

    Optimized for high-throughput inference scenarios.
    """
    if len(request.texts) > 100:
        raise HTTPException(
            status_code=400, detail="Batch size exceeds limit of 100 texts"
        )

    return await predict(request)


# =============================================================================
# MAIN
# =============================================================================

if __name__ == "__main__":
    import uvicorn

    uvicorn.run(app, host=os.getenv("API_HOST", "127.0.0.1"), port=8000)
