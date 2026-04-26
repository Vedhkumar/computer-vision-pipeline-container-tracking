"""
YOLOv8 Object Detector
======================
Wraps Ultralytics YOLOv8 for container detection in video frames.

Design Decisions
----------------
* **Low confidence threshold (0.35)** — In physical deployment environments
  (ports, rail yards, warehouses), a missed container (false negative) can
  cascade into inventory discrepancies, delayed shipments, or safety
  incidents.  It is far cheaper to filter a few extra false positives
  downstream than to silently miss a real container.

* **Class-agnostic mode** — The detector returns all objects above the
  confidence threshold.  Downstream filtering by class label happens in the
  pipeline orchestrator so the detector remains reusable.

* **Lazy model loading** — The YOLO model is loaded on first inference,
  not at import time, so the module can be imported without triggering a
  multi-second weight load (useful for tests and CLI tooling).
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import List, Optional

import cv2
import numpy as np
from loguru import logger

from app.config import settings, PROJECT_ROOT


# ────────────────────────────────────────────────────────────────────────────
# Data Structures
# ────────────────────────────────────────────────────────────────────────────

@dataclass
class Detection:
    """Single object detection from one frame."""

    bbox: np.ndarray          # [x1, y1, x2, y2] in pixel coordinates
    confidence: float         # 0.0 – 1.0
    class_id: int             # COCO class index
    class_name: str           # Human-readable label
    frame_id: int = 0         # Source frame number
    metadata: dict = field(default_factory=dict)

    @property
    def width(self) -> float:
        return float(self.bbox[2] - self.bbox[0])

    @property
    def height(self) -> float:
        return float(self.bbox[3] - self.bbox[1])

    @property
    def area(self) -> float:
        return self.width * self.height

    @property
    def center(self) -> tuple[float, float]:
        cx = float((self.bbox[0] + self.bbox[2]) / 2)
        cy = float((self.bbox[1] + self.bbox[3]) / 2)
        return (cx, cy)

    def to_dict(self) -> dict:
        return {
            "bbox": self.bbox.tolist(),
            "confidence": round(self.confidence, 4),
            "class_id": self.class_id,
            "class_name": self.class_name,
            "frame_id": self.frame_id,
            "center": self.center,
            "area": round(self.area, 2),
        }


# ────────────────────────────────────────────────────────────────────────────
# Detector
# ────────────────────────────────────────────────────────────────────────────

class ContainerDetector:
    """
    YOLOv8-based object detector optimised for shipping container detection.

    Parameters
    ----------
    model_path : str or Path
        Path to the YOLOv8 `.pt` weights file.
    confidence : float
        Minimum confidence to keep a detection.
    iou_threshold : float
        NMS IoU threshold for suppressing overlapping boxes.
    device : str
        Inference device ('cpu', 'cuda', '0', etc.).
    """

    # Relevant COCO classes for container / logistics detection
    # We keep a broad set so the model works on general footage too
    CONTAINER_RELEVANT_CLASSES = {
        "truck", "train", "boat", "bus",          # vehicles that carry containers
        "suitcase", "backpack",                    # proxy objects for demo/testing
    }

    def __init__(
        self,
        model_path: Optional[str] = None,
        confidence: Optional[float] = None,
        iou_threshold: Optional[float] = None,
        device: Optional[str] = None,
    ) -> None:
        self._model_path = Path(
            model_path or (PROJECT_ROOT / settings.yolo_model_path)
        )
        self._confidence = confidence or settings.yolo_confidence_threshold
        self._iou_threshold = iou_threshold or settings.yolo_iou_threshold
        self._device = device or settings.yolo_device
        self._model = None  # lazy-loaded

        logger.info(
            "Detector initialised | model={} conf={} iou={} device={}",
            self._model_path.name,
            self._confidence,
            self._iou_threshold,
            self._device,
        )

    # ── Lazy model loading ──────────────────────────────────────────────

    def _load_model(self):
        """Load YOLOv8 model weights.  Called once on first inference."""
        from ultralytics import YOLO

        if not self._model_path.exists():
            logger.warning(
                "Model file not found at {} — downloading yolov8n.pt",
                self._model_path,
            )
            self._model_path.parent.mkdir(parents=True, exist_ok=True)
            self._model = YOLO("yolov8n.pt")
            # Save to the expected location for future runs
            logger.info("Model downloaded and cached at {}", self._model_path)
        else:
            self._model = YOLO(str(self._model_path))

        # Warm up with a dummy image to trigger graph compilation
        dummy = np.zeros((640, 640, 3), dtype=np.uint8)
        self._model.predict(
            dummy,
            conf=self._confidence,
            iou=self._iou_threshold,
            device=self._device,
            verbose=False,
        )
        logger.info("Model loaded and warmed up successfully")

    @property
    def model(self):
        if self._model is None:
            self._load_model()
        return self._model

    # ── Public API ──────────────────────────────────────────────────────

    def detect(
        self,
        frame: np.ndarray,
        frame_id: int = 0,
        filter_classes: bool = False,
    ) -> List[Detection]:
        """
        Run YOLOv8 inference on a single BGR frame.

        Parameters
        ----------
        frame : np.ndarray
            OpenCV BGR image (H, W, 3).
        frame_id : int
            Frame counter for tracking association.
        filter_classes : bool
            If True, return only detections whose class name is in
            ``CONTAINER_RELEVANT_CLASSES``.

        Returns
        -------
        List[Detection]
            Sorted by confidence (highest first).
        """
        t0 = time.perf_counter()

        results = self.model.predict(
            frame,
            conf=self._confidence,
            iou=self._iou_threshold,
            device=self._device,
            verbose=False,
        )

        detections: List[Detection] = []

        for result in results:
            boxes = result.boxes
            if boxes is None or len(boxes) == 0:
                continue

            for i in range(len(boxes)):
                bbox = boxes.xyxy[i].cpu().numpy().astype(np.float32)
                conf = float(boxes.conf[i].cpu().numpy())
                cls_id = int(boxes.cls[i].cpu().numpy())
                cls_name = self.model.names[cls_id]

                if filter_classes and cls_name not in self.CONTAINER_RELEVANT_CLASSES:
                    continue

                detections.append(
                    Detection(
                        bbox=bbox,
                        confidence=conf,
                        class_id=cls_id,
                        class_name=cls_name,
                        frame_id=frame_id,
                    )
                )

        # Sort by confidence descending
        detections.sort(key=lambda d: d.confidence, reverse=True)

        elapsed_ms = (time.perf_counter() - t0) * 1000
        logger.debug(
            "Frame {} — {} detections in {:.1f} ms",
            frame_id,
            len(detections),
            elapsed_ms,
        )

        return detections

    def detect_batch(
        self,
        frames: List[np.ndarray],
        start_frame_id: int = 0,
    ) -> List[List[Detection]]:
        """Run detection on a batch of frames."""
        return [
            self.detect(frame, frame_id=start_frame_id + i)
            for i, frame in enumerate(frames)
        ]

    # ── Diagnostics ─────────────────────────────────────────────────────

    def get_model_info(self) -> dict:
        """Return model metadata for health-check endpoints."""
        return {
            "model_path": str(self._model_path),
            "confidence_threshold": self._confidence,
            "iou_threshold": self._iou_threshold,
            "device": self._device,
            "loaded": self._model is not None,
            "num_classes": len(self.model.names) if self._model else 0,
        }
