"""
API Schemas
===========
Pydantic v2 models defining the request/response contracts for the
FastAPI inference service.  These schemas form the public API surface
and are automatically rendered into the OpenAPI (Swagger) spec.
"""

from __future__ import annotations

from typing import Dict, List, Optional

from pydantic import BaseModel, Field


# ────────────────────────────────────────────────────────────────────────────
# Detection Schemas
# ────────────────────────────────────────────────────────────────────────────

class BoundingBox(BaseModel):
    """Pixel-coordinate bounding box."""

    x1: float = Field(description="Left edge")
    y1: float = Field(description="Top edge")
    x2: float = Field(description="Right edge")
    y2: float = Field(description="Bottom edge")


class DetectionResponse(BaseModel):
    """Single object detection."""

    bbox: BoundingBox
    confidence: float = Field(ge=0.0, le=1.0)
    class_id: int
    class_name: str
    frame_id: int = 0


class TrackResponse(BaseModel):
    """Tracked object across frames."""

    track_id: int
    bbox: BoundingBox
    confidence: float = Field(ge=0.0, le=1.0)
    class_name: str
    hits: int = Field(description="Consecutive matched frames")
    age: int = Field(description="Frames since last match")
    is_confirmed: bool
    container_id: Optional[str] = None
    center: List[float] = Field(description="[cx, cy] center point")


# ────────────────────────────────────────────────────────────────────────────
# Frame & Video Schemas
# ────────────────────────────────────────────────────────────────────────────

class FrameResultResponse(BaseModel):
    """Result of processing a single frame."""

    frame_id: int
    num_detections: int
    num_active_tracks: int
    detections: List[DetectionResponse]
    tracks: List[TrackResponse]
    ocr_results: Dict[int, Optional[str]] = Field(
        description="Mapping of track_id → container_id (or null)"
    )
    timing_ms: Dict[str, float] = Field(
        description="Per-stage latency in milliseconds"
    )


class VideoResultResponse(BaseModel):
    """Aggregate result of processing a video file."""

    total_frames: int
    processed_frames: int
    unique_container_ids: List[str]
    avg_latency_ms: float
    total_time_seconds: float
    fps: float


class ImageInferenceResponse(BaseModel):
    """Response for single-image inference."""

    num_detections: int
    detections: List[DetectionResponse]
    ocr_results: List[Optional[str]]
    timing_ms: Dict[str, float]


# ────────────────────────────────────────────────────────────────────────────
# Health & Info Schemas
# ────────────────────────────────────────────────────────────────────────────

class HealthResponse(BaseModel):
    """Service health check response."""

    status: str = "healthy"
    service: str
    version: str
    model_loaded: bool
    uptime_seconds: float


class PipelineStatsResponse(BaseModel):
    """Pipeline runtime statistics."""

    frames_processed: int
    avg_latency_ms: float
    unique_container_ids: List[str]
    tracker_stats: Dict[str, int]
    detector_info: Dict[str, object]


class ConfigResponse(BaseModel):
    """Current pipeline configuration (non-sensitive)."""

    yolo_model: str
    confidence_threshold: float
    iou_threshold: float
    device: str
    tracker_iou_threshold: float
    tracker_max_age: int
    tracker_min_hits: int
    ocr_enabled: bool
    ocr_language: str
    max_frame_size: str


class ErrorResponse(BaseModel):
    """Standard error response."""

    error: str
    detail: str
    status_code: int
