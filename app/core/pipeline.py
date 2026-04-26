"""
Pipeline Orchestrator
=====================
Composes the detector, tracker, and OCR engine into a single end-to-end
inference pipeline that processes video frames sequentially:

    Frame  →  Detect  →  Track  →  OCR (on tracked regions)  →  Result

The pipeline owns the frame loop and is responsible for:
  • Frame pre-processing (resize, skip-frame logic)
  • Coordinating detection → tracking → OCR flow
  • Collecting per-frame timing metrics
  • Returning structured results for the API layer
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional

import cv2
import numpy as np
from loguru import logger

from app.config import settings
from app.core.detector import ContainerDetector, Detection
from app.core.tracker import IoUTracker, Track
from app.core.ocr import ContainerOCR


# ────────────────────────────────────────────────────────────────────────────
# Data Structures
# ────────────────────────────────────────────────────────────────────────────

@dataclass
class FrameResult:
    """Result of processing a single video frame."""

    frame_id: int
    detections: List[Detection]
    tracks: List[Track]
    ocr_results: Dict[int, Optional[str]]  # track_id -> container_id
    timing: Dict[str, float] = field(default_factory=dict)  # ms

    def to_dict(self) -> dict:
        return {
            "frame_id": self.frame_id,
            "num_detections": len(self.detections),
            "num_active_tracks": len(self.tracks),
            "detections": [d.to_dict() for d in self.detections],
            "tracks": [t.to_dict() for t in self.tracks],
            "ocr_results": self.ocr_results,
            "timing_ms": {k: round(v, 2) for k, v in self.timing.items()},
        }


@dataclass
class PipelineResult:
    """Aggregate result of processing a full video or stream segment."""

    total_frames: int
    processed_frames: int
    frame_results: List[FrameResult]
    unique_container_ids: List[str]
    avg_latency_ms: float
    total_time_s: float

    def to_dict(self) -> dict:
        return {
            "total_frames": self.total_frames,
            "processed_frames": self.processed_frames,
            "unique_container_ids": self.unique_container_ids,
            "avg_latency_ms": round(self.avg_latency_ms, 2),
            "total_time_seconds": round(self.total_time_s, 2),
            "fps": round(
                self.processed_frames / self.total_time_s, 2
            ) if self.total_time_s > 0 else 0,
        }


# ────────────────────────────────────────────────────────────────────────────
# Pipeline
# ────────────────────────────────────────────────────────────────────────────

class InferencePipeline:
    """
    End-to-end inference pipeline: Detect → Track → OCR.

    Designed to be instantiated once and reused for multiple videos or
    live stream segments.  Call ``reset()`` between independent videos.

    Parameters
    ----------
    detector : ContainerDetector, optional
    tracker : IoUTracker, optional
    ocr : ContainerOCR, optional
    enable_ocr : bool
        Set False to skip OCR (faster, detection + tracking only).
    """

    def __init__(
        self,
        detector: Optional[ContainerDetector] = None,
        tracker: Optional[IoUTracker] = None,
        ocr: Optional[ContainerOCR] = None,
        enable_ocr: bool = True,
    ) -> None:
        self.detector = detector or ContainerDetector()
        self.tracker = tracker or IoUTracker()
        self.ocr = ocr or ContainerOCR() if enable_ocr else None
        self.enable_ocr = enable_ocr

        # Accumulated metrics
        self._frame_count: int = 0
        self._latencies: List[float] = []
        self._unique_ids: set = set()

        logger.info(
            "Pipeline initialised | ocr={}", "enabled" if enable_ocr else "disabled"
        )

    # ── Frame Processing ────────────────────────────────────────────────

    def process_frame(
        self,
        frame: np.ndarray,
        frame_id: Optional[int] = None,
    ) -> FrameResult:
        """
        Process a single video frame through the full pipeline.

        Parameters
        ----------
        frame : np.ndarray
            BGR image from OpenCV.
        frame_id : int, optional
            Frame counter; auto-incremented if not provided.

        Returns
        -------
        FrameResult
        """
        if frame_id is None:
            frame_id = self._frame_count
        self._frame_count += 1

        timing: Dict[str, float] = {}
        t_total = time.perf_counter()

        # ── Preprocessing ───────────────────────────────────────────────
        t0 = time.perf_counter()
        processed = self._preprocess_frame(frame)
        timing["preprocess"] = (time.perf_counter() - t0) * 1000

        # ── Detection ───────────────────────────────────────────────────
        t0 = time.perf_counter()
        detections = self.detector.detect(processed, frame_id=frame_id)
        timing["detection"] = (time.perf_counter() - t0) * 1000

        # ── Tracking ────────────────────────────────────────────────────
        t0 = time.perf_counter()
        active_tracks = self.tracker.update(detections)
        timing["tracking"] = (time.perf_counter() - t0) * 1000

        # ── OCR (on confirmed tracks only) ──────────────────────────────
        ocr_results: Dict[int, Optional[str]] = {}
        if self.enable_ocr and self.ocr and active_tracks:
            t0 = time.perf_counter()
            ocr_results = self._run_ocr_on_tracks(processed, active_tracks)
            timing["ocr"] = (time.perf_counter() - t0) * 1000

        timing["total"] = (time.perf_counter() - t_total) * 1000
        self._latencies.append(timing["total"])

        return FrameResult(
            frame_id=frame_id,
            detections=detections,
            tracks=active_tracks,
            ocr_results=ocr_results,
            timing=timing,
        )

    # ── Video Processing ────────────────────────────────────────────────

    def process_video(
        self,
        video_path: str | Path,
        max_frames: Optional[int] = None,
        callback=None,
    ) -> PipelineResult:
        """
        Process an entire video file frame by frame.

        Parameters
        ----------
        video_path : str or Path
            Path to the input video file.
        max_frames : int, optional
            Stop after this many frames (None = process all).
        callback : callable, optional
            Called with (frame_id, FrameResult) after each frame for progress.

        Returns
        -------
        PipelineResult
        """
        video_path = Path(video_path)
        if not video_path.exists():
            raise FileNotFoundError(f"Video not found: {video_path}")

        cap = cv2.VideoCapture(str(video_path))
        if not cap.isOpened():
            raise RuntimeError(f"Cannot open video: {video_path}")

        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        fps = cap.get(cv2.CAP_PROP_FPS) or 30.0

        logger.info(
            "Processing video: {} ({} frames, {:.1f} FPS)",
            video_path.name,
            total_frames,
            fps,
        )

        self.reset()
        frame_results: List[FrameResult] = []
        t_start = time.perf_counter()
        frame_id = 0

        try:
            while True:
                ret, frame = cap.read()
                if not ret:
                    break

                if max_frames and frame_id >= max_frames:
                    break

                # Skip frames if configured
                if frame_id % settings.process_every_n_frames != 0:
                    frame_id += 1
                    continue

                result = self.process_frame(frame, frame_id=frame_id)
                frame_results.append(result)

                if callback:
                    callback(frame_id, result)

                frame_id += 1

        finally:
            cap.release()

        total_time = time.perf_counter() - t_start
        avg_latency = (
            sum(self._latencies) / len(self._latencies)
            if self._latencies
            else 0.0
        )

        pipeline_result = PipelineResult(
            total_frames=total_frames,
            processed_frames=len(frame_results),
            frame_results=frame_results,
            unique_container_ids=sorted(self._unique_ids),
            avg_latency_ms=avg_latency,
            total_time_s=total_time,
        )

        logger.info(
            "Video processing complete | {} frames in {:.1f}s | "
            "avg latency {:.1f}ms | {} unique containers",
            len(frame_results),
            total_time,
            avg_latency,
            len(self._unique_ids),
        )

        return pipeline_result

    def process_video_to_output(
        self,
        input_path: str | Path,
        output_path: str | Path,
        max_frames: Optional[int] = None,
    ) -> PipelineResult:
        """
        Process a video and write annotated output with bounding boxes,
        track IDs, and container codes overlaid on the frames.
        """
        from app.utils.visualization import Visualizer

        input_path = Path(input_path)
        output_path = Path(output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)

        cap = cv2.VideoCapture(str(input_path))
        if not cap.isOpened():
            raise RuntimeError(f"Cannot open video: {input_path}")

        fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

        # Adjust for preprocessing resize
        if width > settings.max_frame_width or height > settings.max_frame_height:
            scale = min(
                settings.max_frame_width / width,
                settings.max_frame_height / height,
            )
            width = int(width * scale)
            height = int(height * scale)

        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
        writer = cv2.VideoWriter(str(output_path), fourcc, fps, (width, height))

        vis = Visualizer()
        self.reset()
        frame_results: List[FrameResult] = []
        t_start = time.perf_counter()
        frame_id = 0

        try:
            while True:
                ret, frame = cap.read()
                if not ret:
                    break
                if max_frames and frame_id >= max_frames:
                    break

                if frame_id % settings.process_every_n_frames != 0:
                    frame_id += 1
                    continue

                result = self.process_frame(frame, frame_id=frame_id)
                frame_results.append(result)

                # Draw annotations on the preprocessed frame
                annotated = self._preprocess_frame(frame)
                annotated = vis.draw_frame_result(annotated, result)
                writer.write(annotated)

                frame_id += 1
        finally:
            cap.release()
            writer.release()

        total_time = time.perf_counter() - t_start
        avg_latency = (
            sum(self._latencies) / len(self._latencies)
            if self._latencies
            else 0.0
        )

        return PipelineResult(
            total_frames=frame_id,
            processed_frames=len(frame_results),
            frame_results=frame_results,
            unique_container_ids=sorted(self._unique_ids),
            avg_latency_ms=avg_latency,
            total_time_s=total_time,
        )

    # ── Internal ────────────────────────────────────────────────────────

    def _preprocess_frame(self, frame: np.ndarray) -> np.ndarray:
        """Resize frame if it exceeds configured maximum dimensions."""
        h, w = frame.shape[:2]
        max_w = settings.max_frame_width
        max_h = settings.max_frame_height

        if w > max_w or h > max_h:
            scale = min(max_w / w, max_h / h)
            new_w = int(w * scale)
            new_h = int(h * scale)
            frame = cv2.resize(frame, (new_w, new_h), interpolation=cv2.INTER_AREA)

        return frame

    def _run_ocr_on_tracks(
        self,
        frame: np.ndarray,
        tracks: List[Track],
    ) -> Dict[int, Optional[str]]:
        """
        Run OCR on tracked regions.  Only runs on tracks that don't already
        have a confirmed container ID, to save compute.
        """
        results: Dict[int, Optional[str]] = {}
        h, w = frame.shape[:2]

        for track in tracks:
            # Skip if we already have a confirmed ID for this track
            if track.container_id is not None:
                results[track.track_id] = track.container_id
                continue

            # Limit OCR attempts per track to avoid burning cycles
            if track.ocr_attempts >= 10:
                results[track.track_id] = None
                continue

            # Extract crop
            x1 = max(0, int(track.bbox[0]))
            y1 = max(0, int(track.bbox[1]))
            x2 = min(w, int(track.bbox[2]))
            y2 = min(h, int(track.bbox[3]))

            if x2 - x1 < 20 or y2 - y1 < 20:
                results[track.track_id] = None
                continue

            crop = frame[y1:y2, x1:x2]
            track.ocr_attempts += 1

            ocr_result = self.ocr.extract_container_id(crop)
            if ocr_result:
                container_id, confidence = ocr_result
                track.container_id = container_id
                self._unique_ids.add(container_id)
                results[track.track_id] = container_id
                logger.info(
                    "Track {} → Container {} (confidence {:.1f}%)",
                    track.track_id,
                    container_id,
                    confidence,
                )
            else:
                results[track.track_id] = None

        return results

    # ── State Management ────────────────────────────────────────────────

    def reset(self) -> None:
        """Reset pipeline state for a new video."""
        self.tracker.reset()
        self._frame_count = 0
        self._latencies.clear()
        self._unique_ids.clear()
        logger.info("Pipeline state reset")

    def get_stats(self) -> dict:
        """Return aggregate pipeline statistics."""
        return {
            "frames_processed": self._frame_count,
            "avg_latency_ms": round(
                sum(self._latencies) / len(self._latencies), 2
            ) if self._latencies else 0,
            "unique_container_ids": sorted(self._unique_ids),
            "tracker_stats": self.tracker.get_stats(),
            "detector_info": self.detector.get_model_info(),
        }
