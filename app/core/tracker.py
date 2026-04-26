"""
IoU-Based Multi-Object Tracker
===============================
Implements a lightweight, real-time multi-object tracker that associates
detections across consecutive video frames using Intersection-over-Union
(IoU) as the sole similarity metric.

Why IoU-only (no Kalman filter)?
--------------------------------
Shipping containers move on predictable trajectories (trucks, trains, cranes)
at relatively low apparent velocity compared to frame rate.  IoU-only tracking
is sufficient, deterministic, and avoids the tuning burden of a full motion
model.  The ``max_age`` parameter handles temporary occlusion gracefully.

Algorithm
---------
1. Compute pairwise IoU between existing tracks and new detections.
2. Solve the assignment via greedy matching (Hungarian is overkill for the
   typical track count of < 50).
3. Update matched tracks; age unmatched tracks; spawn new tracks for
   unmatched detections.
4. Prune tracks that exceed ``max_age`` without a match.
5. Only report tracks that have been confirmed (``hits >= min_hits``).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

import numpy as np
from loguru import logger

from app.config import settings
from app.core.detector import Detection


# ────────────────────────────────────────────────────────────────────────────
# Data Structures
# ────────────────────────────────────────────────────────────────────────────

@dataclass
class Track:
    """State of a single tracked object."""

    track_id: int
    bbox: np.ndarray              # [x1, y1, x2, y2]
    confidence: float
    class_name: str
    class_id: int
    hits: int = 1                 # consecutive matched frames
    age: int = 0                  # frames since last match
    total_visible: int = 1        # total frames this track was matched
    first_seen_frame: int = 0
    last_seen_frame: int = 0
    container_id: Optional[str] = None  # OCR-extracted ID
    ocr_attempts: int = 0
    history: List[np.ndarray] = field(default_factory=list)

    @property
    def is_confirmed(self) -> bool:
        """Track is confirmed after min_hits consecutive detections."""
        return self.hits >= settings.tracker_min_hits

    @property
    def center(self) -> Tuple[float, float]:
        cx = float((self.bbox[0] + self.bbox[2]) / 2)
        cy = float((self.bbox[1] + self.bbox[3]) / 2)
        return (cx, cy)

    def to_dict(self) -> dict:
        return {
            "track_id": self.track_id,
            "bbox": self.bbox.tolist(),
            "confidence": round(self.confidence, 4),
            "class_name": self.class_name,
            "hits": self.hits,
            "age": self.age,
            "is_confirmed": self.is_confirmed,
            "container_id": self.container_id,
            "center": self.center,
        }


# ────────────────────────────────────────────────────────────────────────────
# IoU Computation
# ────────────────────────────────────────────────────────────────────────────

def compute_iou(box_a: np.ndarray, box_b: np.ndarray) -> float:
    """
    Compute Intersection-over-Union between two bounding boxes.

    Parameters
    ----------
    box_a, box_b : np.ndarray
        Bounding boxes in [x1, y1, x2, y2] format.

    Returns
    -------
    float
        IoU value in [0, 1].
    """
    x1 = max(box_a[0], box_b[0])
    y1 = max(box_a[1], box_b[1])
    x2 = min(box_a[2], box_b[2])
    y2 = min(box_a[3], box_b[3])

    intersection = max(0, x2 - x1) * max(0, y2 - y1)
    if intersection == 0:
        return 0.0

    area_a = (box_a[2] - box_a[0]) * (box_a[3] - box_a[1])
    area_b = (box_b[2] - box_b[0]) * (box_b[3] - box_b[1])
    union = area_a + area_b - intersection

    return float(intersection / union) if union > 0 else 0.0


def compute_iou_matrix(
    tracks: List[Track],
    detections: List[Detection],
) -> np.ndarray:
    """
    Build an (M × N) IoU cost matrix between M tracks and N detections.
    """
    m = len(tracks)
    n = len(detections)
    iou_matrix = np.zeros((m, n), dtype=np.float32)

    for i, track in enumerate(tracks):
        for j, det in enumerate(detections):
            iou_matrix[i, j] = compute_iou(track.bbox, det.bbox)

    return iou_matrix


# ────────────────────────────────────────────────────────────────────────────
# Tracker
# ────────────────────────────────────────────────────────────────────────────

class IoUTracker:
    """
    Greedy IoU-based multi-object tracker.

    Parameters
    ----------
    iou_threshold : float
        Minimum IoU for a detection–track pair to be considered a match.
    max_age : int
        Frames a track can survive without a detection match.
    min_hits : int
        Minimum consecutive hits for a track to be "confirmed".
    """

    def __init__(
        self,
        iou_threshold: Optional[float] = None,
        max_age: Optional[int] = None,
        min_hits: Optional[int] = None,
    ) -> None:
        self.iou_threshold = iou_threshold or settings.tracker_iou_threshold
        self.max_age = max_age or settings.tracker_max_age
        self.min_hits = min_hits or settings.tracker_min_hits

        self._tracks: List[Track] = []
        self._next_id: int = 1
        self._frame_count: int = 0

        # Lifetime statistics
        self.total_tracks_created: int = 0
        self.total_tracks_deleted: int = 0

        logger.info(
            "Tracker initialised | iou_thr={} max_age={} min_hits={}",
            self.iou_threshold,
            self.max_age,
            self.min_hits,
        )

    # ── Core Update ─────────────────────────────────────────────────────

    def update(self, detections: List[Detection]) -> List[Track]:
        """
        Process one frame's detections and return active, confirmed tracks.

        This is the main entry point called once per frame in the pipeline.

        Parameters
        ----------
        detections : List[Detection]
            Detections from the current frame.

        Returns
        -------
        List[Track]
            Currently confirmed and active tracks.
        """
        self._frame_count += 1

        if not self._tracks:
            # First frame or all tracks expired — initialise from detections
            for det in detections:
                self._create_track(det)
            return self.get_active_tracks()

        if not detections:
            # No detections this frame — age all tracks
            self._age_tracks()
            self._prune_tracks()
            return self.get_active_tracks()

        # ── Step 1: Compute IoU cost matrix ─────────────────────────────
        iou_matrix = compute_iou_matrix(self._tracks, detections)

        # ── Step 2: Greedy assignment ───────────────────────────────────
        matched_track_indices: set = set()
        matched_det_indices: set = set()

        # Process in descending IoU order for greedy optimality
        while True:
            if iou_matrix.size == 0:
                break
            max_iou = iou_matrix.max()
            if max_iou < self.iou_threshold:
                break

            # Find the best remaining match
            t_idx, d_idx = np.unravel_index(
                iou_matrix.argmax(), iou_matrix.shape
            )

            matched_track_indices.add(int(t_idx))
            matched_det_indices.add(int(d_idx))

            # Update the matched track
            self._update_track(self._tracks[int(t_idx)], detections[int(d_idx)])

            # Mask out matched row/column
            iou_matrix[t_idx, :] = 0
            iou_matrix[:, d_idx] = 0

        # ── Step 3: Handle unmatched tracks and detections ──────────────
        unmatched_tracks = [
            i for i in range(len(self._tracks)) if i not in matched_track_indices
        ]
        unmatched_dets = [
            i for i in range(len(detections)) if i not in matched_det_indices
        ]

        # Age unmatched tracks
        for t_idx in unmatched_tracks:
            self._tracks[t_idx].age += 1
            self._tracks[t_idx].hits = 0  # reset consecutive hits

        # Spawn new tracks for unmatched detections
        for d_idx in unmatched_dets:
            self._create_track(detections[d_idx])

        # ── Step 4: Prune dead tracks ───────────────────────────────────
        self._prune_tracks()

        return self.get_active_tracks()

    # ── Track Lifecycle ─────────────────────────────────────────────────

    def _create_track(self, detection: Detection) -> Track:
        """Spawn a new track from a detection."""
        track = Track(
            track_id=self._next_id,
            bbox=detection.bbox.copy(),
            confidence=detection.confidence,
            class_name=detection.class_name,
            class_id=detection.class_id,
            first_seen_frame=self._frame_count,
            last_seen_frame=self._frame_count,
            history=[detection.bbox.copy()],
        )
        self._tracks.append(track)
        self._next_id += 1
        self.total_tracks_created += 1

        logger.trace(
            "Created track {} for {} (conf={:.2f})",
            track.track_id,
            track.class_name,
            track.confidence,
        )
        return track

    def _update_track(self, track: Track, detection: Detection) -> None:
        """Update an existing track with a new matched detection."""
        track.bbox = detection.bbox.copy()
        track.confidence = detection.confidence
        track.hits += 1
        track.age = 0
        track.total_visible += 1
        track.last_seen_frame = self._frame_count
        track.history.append(detection.bbox.copy())

        # Cap history to prevent unbounded memory growth
        if len(track.history) > 300:
            track.history = track.history[-300:]

    def _age_tracks(self) -> None:
        """Increment age for all tracks (called when there are no detections)."""
        for track in self._tracks:
            track.age += 1
            track.hits = 0

    def _prune_tracks(self) -> None:
        """Remove tracks that have exceeded max_age."""
        before = len(self._tracks)
        self._tracks = [t for t in self._tracks if t.age <= self.max_age]
        pruned = before - len(self._tracks)
        if pruned > 0:
            self.total_tracks_deleted += pruned
            logger.debug("Pruned {} stale tracks", pruned)

    # ── Queries ─────────────────────────────────────────────────────────

    def get_active_tracks(self) -> List[Track]:
        """Return only confirmed, living tracks."""
        return [t for t in self._tracks if t.is_confirmed and t.age == 0]

    def get_all_tracks(self) -> List[Track]:
        """Return all tracks including unconfirmed and aged."""
        return list(self._tracks)

    def get_track_by_id(self, track_id: int) -> Optional[Track]:
        """Look up a specific track by ID."""
        for track in self._tracks:
            if track.track_id == track_id:
                return track
        return None

    def reset(self) -> None:
        """Clear all tracking state."""
        self._tracks.clear()
        self._next_id = 1
        self._frame_count = 0
        logger.info("Tracker state reset")

    def get_stats(self) -> Dict[str, int]:
        """Return lifetime tracker statistics."""
        return {
            "total_tracks_created": self.total_tracks_created,
            "total_tracks_deleted": self.total_tracks_deleted,
            "active_tracks": len(self._tracks),
            "confirmed_tracks": len(self.get_active_tracks()),
            "frames_processed": self._frame_count,
        }
