# ═══════════════════════════════════════════════════════════════════════════
# Dockerfile — Container Tracking Inference Service
# ═══════════════════════════════════════════════════════════════════════════
# Multi-stage build for a lean, production-ready image.
#
# Stage 1 (builder):  Install Python dependencies in a virtual environment
# Stage 2 (runtime):  Copy only the venv + application code; install
#                      system-level dependencies (Tesseract, libGL)
#
# Build:
#   docker build -t container-tracking:latest .
#
# Run:
#   docker run -p 8000:8000 container-tracking:latest
# ═══════════════════════════════════════════════════════════════════════════

# ── Stage 1: Builder ────────────────────────────────────────────────────────
FROM python:3.11-slim AS builder

WORKDIR /build

# Install build dependencies required by opencv / numpy
RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    gcc \
    g++ \
    && rm -rf /var/lib/apt/lists/*

# Create virtual environment
RUN python -m venv /opt/venv
ENV PATH="/opt/venv/bin:$PATH"

# Install Python dependencies (cached layer unless requirements.txt changes)
COPY requirements.txt .
RUN pip install --no-cache-dir --upgrade pip && \
    pip install --no-cache-dir -r requirements.txt


# ── Stage 2: Runtime ────────────────────────────────────────────────────────
FROM python:3.11-slim AS runtime

# ── System Dependencies ────────────────────────────────────────────────────
# tesseract-ocr : OCR engine for container code extraction
# libgl1        : OpenGL support required by OpenCV
# libglib2.0-0  : GLib support for OpenCV's highgui
# ffmpeg        : Video codec support for OpenCV VideoCapture
RUN apt-get update && apt-get install -y --no-install-recommends \
    tesseract-ocr \
    tesseract-ocr-eng \
    libgl1 \
    libglib2.0-0 \
    libsm6 \
    libxext6 \
    libxrender1 \
    ffmpeg \
    && rm -rf /var/lib/apt/lists/*

# Copy virtual environment from builder
COPY --from=builder /opt/venv /opt/venv
ENV PATH="/opt/venv/bin:$PATH"

# ── Application Setup ──────────────────────────────────────────────────────
WORKDIR /app

# Create required directories
RUN mkdir -p models data/uploads data/outputs data/samples logs

# Copy application code
COPY app/ ./app/
COPY scripts/ ./scripts/
COPY .env.example .env

# ── Runtime Configuration ──────────────────────────────────────────────────
ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    APP_ENV=production \
    APP_HOST=0.0.0.0 \
    APP_PORT=8000 \
    TESSERACT_CMD=/usr/bin/tesseract \
    YOLO_DEVICE=cpu

# Expose API port
EXPOSE 8000

# Health check — polls the /api/v1/health endpoint every 30s
HEALTHCHECK --interval=30s --timeout=10s --start-period=60s --retries=3 \
    CMD python -c "import urllib.request; urllib.request.urlopen('http://localhost:8000/api/v1/health')" || exit 1

# ── Entrypoint ──────────────────────────────────────────────────────────────
# Use uvicorn with 1 worker (scale horizontally via Docker replicas)
CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000", "--workers", "1"]
