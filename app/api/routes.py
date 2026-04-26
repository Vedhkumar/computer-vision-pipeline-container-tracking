"""
FastAPI Routes
==============
RESTful endpoints for the container tracking inference service.

Endpoints
---------
  GET  /health          — Service health check
  GET  /config          — Current pipeline configuration
  GET  /stats           — Runtime statistics
  POST /detect/image    — Single-image inference (upload a JPEG/PNG)
  POST /detect/video    — Full-video processing (upload an MP4/AVI)
  POST /detect/frame    — Single-frame inference via raw bytes
  POST /pipeline/reset  — Reset pipeline state
"""

from __future__ import annotations

import io
import time
import tempfile
from pathlib import Path
from typing import Optional

import cv2
import numpy as np
from fastapi import APIRouter, File, UploadFile, HTTPException, Query
from loguru import logger

from app.config import settings, OUTPUT_DIR, UPLOAD_DIR
from app.core.pipeline import InferencePipeline
from app.core.detector import ContainerDetector
from app.core.tracker import IoUTracker
from app.core.ocr import ContainerOCR
from app.models.schemas import (
    BoundingBox,
    ConfigResponse,
    DetectionResponse,
    ErrorResponse,
    FrameResultResponse,
    HealthResponse,
    ImageInferenceResponse,
    PipelineStatsResponse,
    TrackResponse,
    VideoResultResponse,
)

# ────────────────────────────────────────────────────────────────────────────
# Router and pipeline singleton
# ────────────────────────────────────────────────────────────────────────────

router = APIRouter()

# Module-level pipeline instance — initialised lazily to avoid importing
# heavy ML libs at module load time
_pipeline: Optional[InferencePipeline] = None
_start_time: float = time.time()


def get_pipeline() -> InferencePipeline:
    """Lazy-initialise and return the shared pipeline instance."""
    global _pipeline
    if _pipeline is None:
        logger.info("Initialising inference pipeline (first request)")
        _pipeline = InferencePipeline(
            detector=ContainerDetector(),
            tracker=IoUTracker(),
            ocr=ContainerOCR(),
            enable_ocr=True,
        )
    return _pipeline


# ────────────────────────────────────────────────────────────────────────────
# Health & Configuration
# ────────────────────────────────────────────────────────────────────────────

@router.get(
    "/health",
    response_model=HealthResponse,
    tags=["System"],
    summary="Service health check",
)
async def health_check():
    """Return service health status, model load state, and uptime."""
    from app import __version__

    return HealthResponse(
        status="healthy",
        service=settings.app_name,
        version=__version__,
        model_loaded=_pipeline is not None,
        uptime_seconds=round(time.time() - _start_time, 2),
    )


@router.get(
    "/config",
    response_model=ConfigResponse,
    tags=["System"],
    summary="Current pipeline configuration",
)
async def get_config():
    """Return non-sensitive pipeline configuration parameters."""
    return ConfigResponse(
        yolo_model=settings.yolo_model_path,
        confidence_threshold=settings.yolo_confidence_threshold,
        iou_threshold=settings.yolo_iou_threshold,
        device=settings.yolo_device,
        tracker_iou_threshold=settings.tracker_iou_threshold,
        tracker_max_age=settings.tracker_max_age,
        tracker_min_hits=settings.tracker_min_hits,
        ocr_enabled=True,
        ocr_language=settings.ocr_lang,
        max_frame_size=f"{settings.max_frame_width}x{settings.max_frame_height}",
    )


@router.get(
    "/stats",
    response_model=PipelineStatsResponse,
    tags=["System"],
    summary="Pipeline runtime statistics",
)
async def get_stats():
    """Return aggregate pipeline statistics since last reset."""
    pipeline = get_pipeline()
    stats = pipeline.get_stats()

    return PipelineStatsResponse(
        frames_processed=stats["frames_processed"],
        avg_latency_ms=stats["avg_latency_ms"],
        unique_container_ids=stats["unique_container_ids"],
        tracker_stats=stats["tracker_stats"],
        detector_info=stats["detector_info"],
    )


# ────────────────────────────────────────────────────────────────────────────
# Inference Endpoints
# ────────────────────────────────────────────────────────────────────────────

@router.post(
    "/detect/image",
    response_model=ImageInferenceResponse,
    tags=["Inference"],
    summary="Run detection + OCR on a single image",
    responses={400: {"model": ErrorResponse}},
)
async def detect_image(
    file: UploadFile = File(..., description="JPEG or PNG image file"),
    enable_ocr: bool = Query(
        default=True,
        description="Run OCR on detected regions",
    ),
):
    """
    Upload a single image for container detection and OCR.

    The pipeline runs YOLOv8 detection, then optionally extracts
    container identification codes from each detected region.
    """
    # Validate file type
    if file.content_type not in ("image/jpeg", "image/png", "image/webp"):
        raise HTTPException(
            status_code=400,
            detail=f"Unsupported content type: {file.content_type}. "
                   "Use JPEG, PNG, or WebP.",
        )

    # Read and decode image
    contents = await file.read()
    nparr = np.frombuffer(contents, np.uint8)
    frame = cv2.imdecode(nparr, cv2.IMREAD_COLOR)

    if frame is None:
        raise HTTPException(status_code=400, detail="Failed to decode image")

    pipeline = get_pipeline()
    timing = {}

    # Detection
    t0 = time.perf_counter()
    detections = pipeline.detector.detect(frame)
    timing["detection"] = round((time.perf_counter() - t0) * 1000, 2)

    # OCR
    ocr_results = []
    if enable_ocr and pipeline.ocr:
        t0 = time.perf_counter()
        bboxes = [d.bbox for d in detections]
        raw_results = pipeline.ocr.extract_all_text_regions(frame, bboxes)
        ocr_results = [
            r[0] if r else None for r in raw_results
        ]
        timing["ocr"] = round((time.perf_counter() - t0) * 1000, 2)

    # Build response
    det_responses = [
        DetectionResponse(
            bbox=BoundingBox(
                x1=float(d.bbox[0]),
                y1=float(d.bbox[1]),
                x2=float(d.bbox[2]),
                y2=float(d.bbox[3]),
            ),
            confidence=d.confidence,
            class_id=d.class_id,
            class_name=d.class_name,
            frame_id=d.frame_id,
        )
        for d in detections
    ]

    return ImageInferenceResponse(
        num_detections=len(detections),
        detections=det_responses,
        ocr_results=ocr_results,
        timing_ms=timing,
    )


@router.post(
    "/detect/video",
    response_model=VideoResultResponse,
    tags=["Inference"],
    summary="Process an entire video file",
    responses={400: {"model": ErrorResponse}},
)
async def detect_video(
    file: UploadFile = File(..., description="MP4 or AVI video file"),
    max_frames: Optional[int] = Query(
        default=None,
        description="Maximum frames to process (None = all)",
    ),
):
    """
    Upload a video for full pipeline processing: Detection → Tracking → OCR.

    Returns aggregate statistics including unique container IDs detected,
    average per-frame latency, and effective FPS.
    """
    if file.content_type not in (
        "video/mp4",
        "video/avi",
        "video/x-msvideo",
        "video/quicktime",
    ):
        raise HTTPException(
            status_code=400,
            detail=f"Unsupported video type: {file.content_type}",
        )

    # Save uploaded video to a temp file (OpenCV needs a file path)
    UPLOAD_DIR.mkdir(parents=True, exist_ok=True)
    tmp_path = UPLOAD_DIR / f"upload_{int(time.time())}_{file.filename}"

    try:
        contents = await file.read()
        tmp_path.write_bytes(contents)

        pipeline = get_pipeline()
        pipeline.reset()
        result = pipeline.process_video(str(tmp_path), max_frames=max_frames)

        return VideoResultResponse(
            total_frames=result.total_frames,
            processed_frames=result.processed_frames,
            unique_container_ids=result.unique_container_ids,
            avg_latency_ms=result.avg_latency_ms,
            total_time_seconds=result.total_time_s,
            fps=round(
                result.processed_frames / result.total_time_s, 2
            ) if result.total_time_s > 0 else 0,
        )
    finally:
        # Clean up uploaded file
        if tmp_path.exists():
            tmp_path.unlink()


@router.post(
    "/detect/frame",
    response_model=FrameResultResponse,
    tags=["Inference"],
    summary="Process a single frame (stateful tracking)",
)
async def detect_frame(
    file: UploadFile = File(..., description="Single video frame as JPEG/PNG"),
    frame_id: int = Query(default=0, description="Frame sequence number"),
):
    """
    Process a single frame with stateful tracking.

    Unlike ``/detect/image``, this endpoint maintains tracking state
    across consecutive calls, allowing multi-frame tracking via
    sequential frame submissions.
    """
    contents = await file.read()
    nparr = np.frombuffer(contents, np.uint8)
    frame = cv2.imdecode(nparr, cv2.IMREAD_COLOR)

    if frame is None:
        raise HTTPException(status_code=400, detail="Failed to decode frame")

    pipeline = get_pipeline()
    result = pipeline.process_frame(frame, frame_id=frame_id)

    # Convert tracks to response models
    track_responses = [
        TrackResponse(
            track_id=t.track_id,
            bbox=BoundingBox(
                x1=float(t.bbox[0]),
                y1=float(t.bbox[1]),
                x2=float(t.bbox[2]),
                y2=float(t.bbox[3]),
            ),
            confidence=t.confidence,
            class_name=t.class_name,
            hits=t.hits,
            age=t.age,
            is_confirmed=t.is_confirmed,
            container_id=t.container_id,
            center=list(t.center),
        )
        for t in result.tracks
    ]

    det_responses = [
        DetectionResponse(
            bbox=BoundingBox(
                x1=float(d.bbox[0]),
                y1=float(d.bbox[1]),
                x2=float(d.bbox[2]),
                y2=float(d.bbox[3]),
            ),
            confidence=d.confidence,
            class_id=d.class_id,
            class_name=d.class_name,
            frame_id=d.frame_id,
        )
        for d in result.detections
    ]

    return FrameResultResponse(
        frame_id=result.frame_id,
        num_detections=len(result.detections),
        num_active_tracks=len(result.tracks),
        detections=det_responses,
        tracks=track_responses,
        ocr_results={str(k): v for k, v in result.ocr_results.items()},
        timing_ms=result.timing,
    )


# ────────────────────────────────────────────────────────────────────────────
# Pipeline Management
# ────────────────────────────────────────────────────────────────────────────

@router.post(
    "/pipeline/reset",
    tags=["System"],
    summary="Reset pipeline state",
)
async def reset_pipeline():
    """Reset all tracking state and internal counters."""
    pipeline = get_pipeline()
    pipeline.reset()
    return {"status": "ok", "message": "Pipeline state reset successfully"}
