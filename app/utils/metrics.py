"""
Metrics & Benchmarking
======================
Provides precision/recall computation, latency profiling, and Prometheus
metric instrumentation for the inference pipeline.

Metrics Exposed
---------------
  - ``pipeline_frames_total``          — Counter of frames processed
  - ``pipeline_detections_total``      — Counter of detections produced
  - ``pipeline_latency_seconds``       — Histogram of per-frame latency
  - ``pipeline_container_ids_total``   — Counter of unique container IDs
  - ``pipeline_tracking_active``       — Gauge of currently active tracks
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

import numpy as np
from loguru import logger
from prometheus_client import Counter, Histogram, Gauge, generate_latest

from app.core.tracker import compute_iou


# ────────────────────────────────────────────────────────────────────────────
# Prometheus Metrics
# ────────────────────────────────────────────────────────────────────────────

FRAMES_TOTAL = Counter(
    "pipeline_frames_total",
    "Total number of frames processed by the inference pipeline",
)

DETECTIONS_TOTAL = Counter(
    "pipeline_detections_total",
    "Total number of object detections produced",
)

LATENCY_HISTOGRAM = Histogram(
    "pipeline_latency_seconds",
    "Per-frame inference latency in seconds",
    buckets=(0.01, 0.025, 0.05, 0.075, 0.1, 0.15, 0.2, 0.3, 0.5, 1.0),
)

CONTAINER_IDS_TOTAL = Counter(
    "pipeline_container_ids_total",
    "Total number of unique container IDs detected",
)

ACTIVE_TRACKS = Gauge(
    "pipeline_tracking_active",
    "Number of currently active (confirmed) tracks",
)


def record_frame_metrics(
    num_detections: int,
    num_tracks: int,
    latency_seconds: float,
    new_container_ids: int = 0,
) -> None:
    """Record Prometheus metrics for a single processed frame."""
    FRAMES_TOTAL.inc()
    DETECTIONS_TOTAL.inc(num_detections)
    LATENCY_HISTOGRAM.observe(latency_seconds)
    ACTIVE_TRACKS.set(num_tracks)
    if new_container_ids > 0:
        CONTAINER_IDS_TOTAL.inc(new_container_ids)


def get_prometheus_metrics() -> bytes:
    """Generate Prometheus text exposition format."""
    return generate_latest()


# ────────────────────────────────────────────────────────────────────────────
# Precision / Recall Computation
# ────────────────────────────────────────────────────────────────────────────

@dataclass
class DetectionMetrics:
    """Precision, recall, and F1 for a set of detections against ground truth."""

    true_positives: int = 0
    false_positives: int = 0
    false_negatives: int = 0

    @property
    def precision(self) -> float:
        denom = self.true_positives + self.false_positives
        return self.true_positives / denom if denom > 0 else 0.0

    @property
    def recall(self) -> float:
        denom = self.true_positives + self.false_negatives
        return self.true_positives / denom if denom > 0 else 0.0

    @property
    def f1(self) -> float:
        p, r = self.precision, self.recall
        return 2 * p * r / (p + r) if (p + r) > 0 else 0.0

    def to_dict(self) -> dict:
        return {
            "true_positives": self.true_positives,
            "false_positives": self.false_positives,
            "false_negatives": self.false_negatives,
            "precision": round(self.precision, 4),
            "recall": round(self.recall, 4),
            "f1_score": round(self.f1, 4),
        }


def compute_detection_metrics(
    predictions: List[np.ndarray],
    ground_truths: List[np.ndarray],
    iou_threshold: float = 0.5,
) -> DetectionMetrics:
    """
    Compute precision, recall, and F1 by matching predicted bounding boxes
    to ground-truth boxes using IoU as the matching criterion.

    Parameters
    ----------
    predictions : List[np.ndarray]
        Predicted bounding boxes [x1, y1, x2, y2].
    ground_truths : List[np.ndarray]
        Ground-truth bounding boxes [x1, y1, x2, y2].
    iou_threshold : float
        Minimum IoU for a prediction to count as a true positive.

    Returns
    -------
    DetectionMetrics
    """
    metrics = DetectionMetrics()
    matched_gt = set()

    for pred in predictions:
        best_iou = 0.0
        best_gt_idx = -1

        for gt_idx, gt in enumerate(ground_truths):
            if gt_idx in matched_gt:
                continue
            iou = compute_iou(pred, gt)
            if iou > best_iou:
                best_iou = iou
                best_gt_idx = gt_idx

        if best_iou >= iou_threshold and best_gt_idx >= 0:
            metrics.true_positives += 1
            matched_gt.add(best_gt_idx)
        else:
            metrics.false_positives += 1

    metrics.false_negatives = len(ground_truths) - len(matched_gt)
    return metrics


# ────────────────────────────────────────────────────────────────────────────
# Latency Profiler
# ────────────────────────────────────────────────────────────────────────────

@dataclass
class LatencyProfile:
    """Statistical summary of per-frame latencies."""

    latencies_ms: List[float] = field(default_factory=list)

    def add(self, latency_ms: float) -> None:
        self.latencies_ms.append(latency_ms)

    @property
    def count(self) -> int:
        return len(self.latencies_ms)

    @property
    def mean(self) -> float:
        return float(np.mean(self.latencies_ms)) if self.latencies_ms else 0.0

    @property
    def median(self) -> float:
        return float(np.median(self.latencies_ms)) if self.latencies_ms else 0.0

    @property
    def p95(self) -> float:
        return float(np.percentile(self.latencies_ms, 95)) if self.latencies_ms else 0.0

    @property
    def p99(self) -> float:
        return float(np.percentile(self.latencies_ms, 99)) if self.latencies_ms else 0.0

    @property
    def std(self) -> float:
        return float(np.std(self.latencies_ms)) if self.latencies_ms else 0.0

    def to_dict(self) -> dict:
        return {
            "count": self.count,
            "mean_ms": round(self.mean, 2),
            "median_ms": round(self.median, 2),
            "p95_ms": round(self.p95, 2),
            "p99_ms": round(self.p99, 2),
            "std_ms": round(self.std, 2),
            "min_ms": round(min(self.latencies_ms), 2) if self.latencies_ms else 0,
            "max_ms": round(max(self.latencies_ms), 2) if self.latencies_ms else 0,
        }
