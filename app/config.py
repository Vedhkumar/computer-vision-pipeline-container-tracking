"""
Configuration Management
========================
Centralised, type-safe configuration loaded from environment variables
and .env files via Pydantic Settings. Every tunable knob in the pipeline
is exposed here so operators can adjust behaviour without touching code.
"""

from pathlib import Path
from pydantic_settings import BaseSettings
from pydantic import Field


# ────────────────────────────────────────────────────────────────────────────
# Path Constants
# ────────────────────────────────────────────────────────────────────────────
PROJECT_ROOT = Path(__file__).resolve().parent.parent
MODELS_DIR = PROJECT_ROOT / "models"
DATA_DIR = PROJECT_ROOT / "data"
UPLOAD_DIR = DATA_DIR / "uploads"
OUTPUT_DIR = DATA_DIR / "outputs"


class Settings(BaseSettings):
    """
    Application-wide settings.

    Values are resolved in this order:
      1. Explicit environment variables
      2. Values in the `.env` file
      3. Defaults defined below
    """

    # ── Application ─────────────────────────────────────────────────────
    app_name: str = Field(
        default="container-tracking-pipeline",
        description="Human-readable service name for logs and health checks",
    )
    app_env: str = Field(default="development")
    app_host: str = Field(default="0.0.0.0")
    app_port: int = Field(default=8000)
    log_level: str = Field(default="INFO")

    # ── YOLOv8 ──────────────────────────────────────────────────────────
    yolo_model_path: str = Field(
        default="models/yolov8n.pt",
        description="Path to YOLOv8 weights (relative to project root)",
    )
    yolo_confidence_threshold: float = Field(
        default=0.35,
        ge=0.0,
        le=1.0,
        description=(
            "Minimum detection confidence.  Tuned lower (0.35) to minimise "
            "false negatives — in physical deployment the cost of missing a "
            "container far exceeds a few extra false positives."
        ),
    )
    yolo_iou_threshold: float = Field(
        default=0.45,
        ge=0.0,
        le=1.0,
        description="NMS IoU threshold for suppressing overlapping boxes",
    )
    yolo_device: str = Field(
        default="cpu",
        description="Inference device: 'cpu', 'cuda', or GPU index like '0'",
    )

    # ── Tracker ─────────────────────────────────────────────────────────
    tracker_iou_threshold: float = Field(
        default=0.3,
        ge=0.0,
        le=1.0,
        description=(
            "Minimum IoU between a detection and a tracked object to "
            "consider them the same entity across frames"
        ),
    )
    tracker_max_age: int = Field(
        default=30,
        ge=1,
        description=(
            "Maximum number of consecutive frames a track can survive "
            "without an associated detection before being deleted"
        ),
    )
    tracker_min_hits: int = Field(
        default=3,
        ge=1,
        description=(
            "Minimum number of consecutive detections before a track "
            "is considered confirmed and reported to downstream consumers"
        ),
    )

    # ── Tesseract OCR ───────────────────────────────────────────────────
    tesseract_cmd: str = Field(
        default="/usr/bin/tesseract",
        description="Absolute path to the tesseract binary",
    )
    ocr_confidence_threshold: int = Field(
        default=60,
        ge=0,
        le=100,
        description="Minimum OCR character confidence to accept a reading",
    )
    ocr_lang: str = Field(default="eng")
    container_id_pattern: str = Field(
        default=r"^[A-Z]{4}\d{7}$",
        description="Regex for ISO 6346 container identification codes",
    )

    # ── Video Processing ────────────────────────────────────────────────
    max_frame_width: int = Field(default=1280)
    max_frame_height: int = Field(default=720)
    process_every_n_frames: int = Field(
        default=1,
        ge=1,
        description="Process every Nth frame (1 = every frame)",
    )

    # ── Benchmarking ────────────────────────────────────────────────────
    benchmark_warmup_frames: int = Field(default=10)
    benchmark_num_frames: int = Field(default=100)

    model_config = {
        "env_file": ".env",
        "env_file_encoding": "utf-8",
        "case_sensitive": False,
    }


# ────────────────────────────────────────────────────────────────────────────
# Singleton — import `settings` anywhere for consistent access
# ────────────────────────────────────────────────────────────────────────────
settings = Settings()
