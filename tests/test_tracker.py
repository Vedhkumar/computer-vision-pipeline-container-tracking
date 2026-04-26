"""
Unit Tests — IoU-Based Multi-Object Tracker
============================================
Tests the tracking algorithm for correct IoU computation, track lifecycle
management, and multi-object association.
"""

import numpy as np
import pytest

from app.core.detector import Detection
from app.core.tracker import (
    IoUTracker,
    Track,
    compute_iou,
    compute_iou_matrix,
)


class TestIoUComputation:
    """Test IoU calculation accuracy."""

    def test_identical_boxes(self):
        """Identical boxes should have IoU = 1.0."""
        box = np.array([0, 0, 100, 100], dtype=np.float32)
        assert compute_iou(box, box) == pytest.approx(1.0)

    def test_no_overlap(self):
        """Non-overlapping boxes should have IoU = 0.0."""
        a = np.array([0, 0, 50, 50], dtype=np.float32)
        b = np.array([100, 100, 200, 200], dtype=np.float32)
        assert compute_iou(a, b) == pytest.approx(0.0)

    def test_partial_overlap(self):
        """Partially overlapping boxes should have 0 < IoU < 1."""
        a = np.array([0, 0, 100, 100], dtype=np.float32)
        b = np.array([50, 50, 150, 150], dtype=np.float32)

        # Intersection: 50×50 = 2500
        # Union: 10000 + 10000 - 2500 = 17500
        expected = 2500 / 17500
        assert compute_iou(a, b) == pytest.approx(expected, rel=1e-4)

    def test_contained_box(self):
        """A box fully contained in another should have IoU = area_small/area_large."""
        outer = np.array([0, 0, 100, 100], dtype=np.float32)
        inner = np.array([25, 25, 75, 75], dtype=np.float32)

        # Intersection = 2500, Union = 10000
        expected = 2500 / 10000
        assert compute_iou(outer, inner) == pytest.approx(expected, rel=1e-4)


class TestIoUMatrix:
    """Test pairwise IoU matrix computation."""

    def test_matrix_shape(self):
        """IoU matrix should be (M, N) for M tracks and N detections."""
        tracks = [
            Track(track_id=1, bbox=np.array([0, 0, 50, 50]), confidence=0.9,
                  class_name="truck", class_id=7),
            Track(track_id=2, bbox=np.array([100, 100, 200, 200]), confidence=0.8,
                  class_name="truck", class_id=7),
        ]
        dets = [
            Detection(bbox=np.array([5, 5, 55, 55]), confidence=0.9,
                      class_id=7, class_name="truck"),
        ]

        matrix = compute_iou_matrix(tracks, dets)
        assert matrix.shape == (2, 1)

    def test_empty_inputs(self):
        """Empty input lists should produce empty matrix."""
        matrix = compute_iou_matrix([], [])
        assert matrix.shape == (0, 0)


class TestIoUTracker:
    """Test tracker lifecycle and multi-object association."""

    def _make_detection(self, bbox, conf=0.9, cls="truck"):
        return Detection(
            bbox=np.array(bbox, dtype=np.float32),
            confidence=conf,
            class_id=7,
            class_name=cls,
        )

    def test_first_frame_creates_tracks(self):
        """First frame should create one track per detection."""
        tracker = IoUTracker(min_hits=1, max_age=5)
        dets = [
            self._make_detection([0, 0, 100, 100]),
            self._make_detection([200, 200, 300, 300]),
        ]

        tracks = tracker.update(dets)
        assert len(tracks) == 2
        assert tracker.total_tracks_created == 2

    def test_consistent_track_id(self):
        """Same object across two frames should keep the same track ID."""
        tracker = IoUTracker(min_hits=1, iou_threshold=0.1, max_age=5)

        # Frame 1
        dets1 = [self._make_detection([0, 0, 100, 100])]
        tracks1 = tracker.update(dets1)
        id1 = tracks1[0].track_id

        # Frame 2 — slightly moved
        dets2 = [self._make_detection([5, 5, 105, 105])]
        tracks2 = tracker.update(dets2)
        id2 = tracks2[0].track_id

        assert id1 == id2

    def test_track_pruning(self):
        """Tracks should be pruned after max_age frames without detection."""
        tracker = IoUTracker(min_hits=1, max_age=2)

        # Frame 1 — one detection
        dets = [self._make_detection([0, 0, 100, 100])]
        tracker.update(dets)

        # Frames 2–4 — no detections (3 frames > max_age=2)
        tracker.update([])
        tracker.update([])
        tracker.update([])

        assert len(tracker.get_all_tracks()) == 0
        assert tracker.total_tracks_deleted >= 1

    def test_reset(self):
        """Reset should clear all state."""
        tracker = IoUTracker(min_hits=1)
        tracker.update([self._make_detection([0, 0, 50, 50])])
        tracker.reset()

        assert len(tracker.get_all_tracks()) == 0
        stats = tracker.get_stats()
        assert stats["frames_processed"] == 0

    def test_stats(self):
        """Stats should reflect tracker activity."""
        tracker = IoUTracker(min_hits=1)
        tracker.update([self._make_detection([0, 0, 50, 50])])
        tracker.update([self._make_detection([0, 0, 50, 50])])

        stats = tracker.get_stats()
        assert stats["frames_processed"] == 2
        assert stats["total_tracks_created"] >= 1
