"""
Unit Tests — Inference Pipeline
================================
Tests the end-to-end pipeline orchestrator for correct composition
of detection, tracking, and OCR stages.
"""

import numpy as np
import pytest

from app.core.pipeline import InferencePipeline, FrameResult


class TestInferencePipeline:
    """Test pipeline initialisation and state management."""

    def test_pipeline_initialises(self):
        """Pipeline should initialise without loading the model."""
        pipeline = InferencePipeline(enable_ocr=False)
        assert pipeline._frame_count == 0
        assert pipeline.enable_ocr is False

    def test_pipeline_reset(self):
        """Reset should clear all internal state."""
        pipeline = InferencePipeline(enable_ocr=False)
        pipeline._frame_count = 42
        pipeline._unique_ids.add("MSCU1234567")
        pipeline._latencies.extend([10.0, 20.0])

        pipeline.reset()

        assert pipeline._frame_count == 0
        assert len(pipeline._unique_ids) == 0
        assert len(pipeline._latencies) == 0

    def test_pipeline_stats_empty(self):
        """Stats on a fresh pipeline should show zero activity."""
        pipeline = InferencePipeline(enable_ocr=False)
        stats = pipeline.get_stats()

        assert stats["frames_processed"] == 0
        assert stats["avg_latency_ms"] == 0
        assert len(stats["unique_container_ids"]) == 0

    def test_preprocess_frame_passthrough(self):
        """Small frames should pass through without resizing."""
        pipeline = InferencePipeline(enable_ocr=False)
        frame = np.zeros((480, 640, 3), dtype=np.uint8)

        result = pipeline._preprocess_frame(frame)

        assert result.shape == (480, 640, 3)

    def test_preprocess_frame_downsample(self):
        """Large frames should be downsampled to max dimensions."""
        pipeline = InferencePipeline(enable_ocr=False)
        frame = np.zeros((2160, 3840, 3), dtype=np.uint8)  # 4K

        result = pipeline._preprocess_frame(frame)

        assert result.shape[1] <= 1280
        assert result.shape[0] <= 720


class TestFrameResult:
    """Test FrameResult serialisation."""

    def test_to_dict(self):
        """FrameResult should serialise to a valid dictionary."""
        result = FrameResult(
            frame_id=0,
            detections=[],
            tracks=[],
            ocr_results={},
            timing={"total": 15.5},
        )

        d = result.to_dict()
        assert d["frame_id"] == 0
        assert d["num_detections"] == 0
        assert d["timing_ms"]["total"] == 15.5
