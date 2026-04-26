"""
FastAPI Application — Container Tracking Inference Service
==========================================================
Production-grade ASGI application serving the container detection,
tracking, and OCR pipeline via REST and WebSocket interfaces.

Startup Flow
------------
1. Load environment variables from ``.env``
2. Configure structured logging via Loguru
3. Mount REST routes (``/api/v1/...``) and WebSocket (``/ws/...``)
4. Expose Prometheus metrics at ``/metrics``
5. Serve Swagger UI at ``/docs`` and ReDoc at ``/redoc``

Run locally:
    uvicorn app.main:app --host 0.0.0.0 --port 8000 --reload
"""

from __future__ import annotations

import time
from contextlib import asynccontextmanager

from fastapi import FastAPI, Request, Response
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import HTMLResponse
from loguru import logger

from app import __version__
from app.config import settings
from app.api.routes import router as api_router
from app.api.websocket import ws_router
from app.utils.metrics import (
    get_prometheus_metrics,
    record_frame_metrics,
)


# ────────────────────────────────────────────────────────────────────────────
# Logging Configuration
# ────────────────────────────────────────────────────────────────────────────

logger.add(
    "logs/pipeline_{time}.log",
    rotation="50 MB",
    retention="7 days",
    level=settings.log_level,
    format=(
        "{time:YYYY-MM-DD HH:mm:ss.SSS} | {level:<8} | "
        "{name}:{function}:{line} | {message}"
    ),
)


# ────────────────────────────────────────────────────────────────────────────
# Application Lifecycle
# ────────────────────────────────────────────────────────────────────────────

@asynccontextmanager
async def lifespan(app: FastAPI):
    """Application startup/shutdown lifecycle handler."""
    logger.info(
        "Starting {} v{} on {}:{}",
        settings.app_name,
        __version__,
        settings.app_host,
        settings.app_port,
    )
    logger.info("Environment: {}", settings.app_env)
    logger.info("YOLOv8 model: {}", settings.yolo_model_path)
    logger.info("Device: {}", settings.yolo_device)
    logger.info(
        "Confidence threshold: {} (tuned low to minimise false negatives)",
        settings.yolo_confidence_threshold,
    )

    # Create required directories
    from app.config import UPLOAD_DIR, OUTPUT_DIR, MODELS_DIR

    for d in [UPLOAD_DIR, OUTPUT_DIR, MODELS_DIR]:
        d.mkdir(parents=True, exist_ok=True)

    yield  # Application runs here

    logger.info("Shutting down {}", settings.app_name)


# ────────────────────────────────────────────────────────────────────────────
# FastAPI Application
# ────────────────────────────────────────────────────────────────────────────

app = FastAPI(
    title="Container Tracking Pipeline",
    description=(
        "End-to-end computer vision inference pipeline for detecting and "
        "tracking shipping containers across video frames using YOLOv8, "
        "with Tesseract OCR for extracting ISO 6346 container identification "
        "codes from live feeds."
    ),
    version=__version__,
    docs_url="/docs",
    redoc_url="/redoc",
    lifespan=lifespan,
)


# ── CORS Middleware ─────────────────────────────────────────────────────────

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # Restrict in production
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


# ── Request timing middleware ───────────────────────────────────────────────

@app.middleware("http")
async def add_timing_header(request: Request, call_next):
    """Add X-Process-Time header to every response."""
    t0 = time.perf_counter()
    response = await call_next(request)
    elapsed = time.perf_counter() - t0
    response.headers["X-Process-Time"] = f"{elapsed:.4f}"
    return response


# ── Mount Routers ───────────────────────────────────────────────────────────

app.include_router(api_router, prefix="/api/v1", tags=["API"])
app.include_router(ws_router, tags=["WebSocket"])


# ── Prometheus Metrics Endpoint ─────────────────────────────────────────────

@app.get("/metrics", tags=["Monitoring"], include_in_schema=False)
async def metrics():
    """Expose Prometheus-compatible metrics."""
    return Response(
        content=get_prometheus_metrics(),
        media_type="text/plain; version=0.0.4; charset=utf-8",
    )


# ── Root ────────────────────────────────────────────────────────────────────

@app.get("/", tags=["System"], include_in_schema=False)
async def root():
    """Root endpoint — redirect to API docs."""
    return HTMLResponse(
        content=f"""
        <!DOCTYPE html>
        <html>
        <head>
            <title>{settings.app_name}</title>
            <style>
                body {{
                    font-family: -apple-system, BlinkMacSystemFont, 'Segoe UI', sans-serif;
                    background: #0f0f23;
                    color: #e0e0e0;
                    display: flex;
                    justify-content: center;
                    align-items: center;
                    min-height: 100vh;
                    margin: 0;
                }}
                .container {{
                    text-align: center;
                    padding: 3rem;
                    border: 1px solid #333;
                    border-radius: 12px;
                    background: #1a1a2e;
                    box-shadow: 0 4px 24px rgba(0,0,0,0.4);
                }}
                h1 {{ color: #00d4ff; margin-bottom: 0.5rem; }}
                p {{ color: #a0a0a0; margin: 0.5rem 0; }}
                .version {{ color: #666; font-size: 0.85rem; }}
                a {{
                    color: #00d4ff;
                    text-decoration: none;
                    padding: 0.5rem 1.5rem;
                    border: 1px solid #00d4ff;
                    border-radius: 6px;
                    display: inline-block;
                    margin: 0.5rem;
                    transition: all 0.2s;
                }}
                a:hover {{
                    background: #00d4ff;
                    color: #0f0f23;
                }}
            </style>
        </head>
        <body>
            <div class="container">
                <h1>🚢 Container Tracking Pipeline</h1>
                <p>Computer Vision Inference Service</p>
                <p class="version">v{__version__}</p>
                <div style="margin-top: 1.5rem;">
                    <a href="/docs">Swagger UI</a>
                    <a href="/redoc">ReDoc</a>
                    <a href="/api/v1/health">Health Check</a>
                </div>
            </div>
        </body>
        </html>
        """,
        status_code=200,
    )


# ────────────────────────────────────────────────────────────────────────────
# Entrypoint (for `python -m app.main`)
# ────────────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    import uvicorn

    uvicorn.run(
        "app.main:app",
        host=settings.app_host,
        port=settings.app_port,
        reload=settings.app_env == "development",
        log_level=settings.log_level.lower(),
    )
