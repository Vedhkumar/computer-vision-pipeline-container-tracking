"""
Unit Tests — Container Detector
================================
Tests the YOLOv8 detection wrapper for correct behaviour, output format,
and configuration handling.  Uses synthetic images to avoid requiring
actual model weights in CI.
"""

import numpy as np
import pytest

from app.core.detector import Detection, ContainerDetector


class TestDetection:
    """Test the Detection dataclass."""

    def test_detection_properties(self):
        """Verify width, height, area, and center calculations."""
        det = Detection(
            bbox=np.array([100, 200, 300, 400], dtype=np.float32),
            confidence=0.95,
            class_id=7,
            class_name="truck",
            frame_id=42,
        )

        assert det.width == 200.0
        assert det.height == 200.0
        assert det.area == 40000.0
        assert det.center == (200.0, 300.0)

    def test_detection_to_dict(self):
        """Verify JSON serialisation."""
        det = Detection(
            bbox=np.array([10, 20, 30, 40], dtype=np.float32),
            confidence=0.87,
            class_id=0,
            class_name="person",
        )

        result = det.to_dict()
        assert result["confidence"] == 0.87
        assert result["class_name"] == "person"
        assert "bbox" in result
        assert len(result["bbox"]) == 4


class TestContainerDetector:
    """Test detector initialisation and configuration."""

    def test_default_configuration(self):
        """Detector should use settings defaults when no args provided."""
        detector = ContainerDetector()
        info = detector.get_model_info()

        assert info["loaded"] is False  # lazy loading
        assert info["confidence_threshold"] == 0.35
        assert info["iou_threshold"] == 0.45

    def test_custom_configuration(self):
        """Detector should accept custom thresholds."""
        detector = ContainerDetector(
            confidence=0.7,
            iou_threshold=0.6,
            device="cpu",
        )
        info = detector.get_model_info()

        assert info["confidence_threshold"] == 0.7
        assert info["iou_threshold"] == 0.6
        assert info["device"] == "cpu"

    def test_relevant_classes_defined(self):
        """Ensure container-relevant COCO classes are configured."""
        assert "truck" in ContainerDetector.CONTAINER_RELEVANT_CLASSES
        assert "train" in ContainerDetector.CONTAINER_RELEVANT_CLASSES
        assert "boat" in ContainerDetector.CONTAINER_RELEVANT_CLASSES
