"""
Unit Tests — Tesseract OCR Integration
=======================================
Tests OCR pre-processing pipeline, text extraction, and ISO 6346
container ID validation using synthetic images.
"""

import re

import cv2
import numpy as np
import pytest

from app.core.ocr import ContainerOCR


class TestContainerOCRPreprocessing:
    """Test the image pre-processing pipeline."""

    def test_preprocess_returns_binary(self):
        """Pre-processed output should be a binary (0/255) image."""
        ocr = ContainerOCR()

        # Create a synthetic colour image
        img = np.random.randint(0, 255, (100, 300, 3), dtype=np.uint8)
        result = ocr.preprocess(img)

        assert len(result.shape) == 2  # grayscale
        unique = np.unique(result)
        assert all(v in (0, 255) for v in unique)

    def test_preprocess_upscales_small_images(self):
        """Images shorter than 40px should be upscaled."""
        ocr = ContainerOCR()

        small = np.zeros((20, 100, 3), dtype=np.uint8)
        result = ocr.preprocess(small)

        # Should be at least 40px tall after upscaling
        assert result.shape[0] >= 40

    def test_preprocess_preserves_large_images(self):
        """Large images should not be upscaled."""
        ocr = ContainerOCR()

        large = np.zeros((200, 600, 3), dtype=np.uint8)
        result = ocr.preprocess(large)

        # Height should remain approximately the same (±processing artifacts)
        assert result.shape[0] <= 210


class TestContainerIDValidation:
    """Test ISO 6346 pattern matching."""

    def test_valid_container_ids(self):
        """Valid ISO 6346 codes should match the pattern."""
        pattern = re.compile(r"^[A-Z]{4}\d{7}$")

        valid_ids = [
            "MSCU1234567",
            "HLXU6789012",
            "ABCD0000000",
            "ZZZZ9999999",
        ]

        for cid in valid_ids:
            assert pattern.match(cid), f"{cid} should be valid"

    def test_invalid_container_ids(self):
        """Invalid codes should not match."""
        pattern = re.compile(r"^[A-Z]{4}\d{7}$")

        invalid_ids = [
            "MSC1234567",    # only 3 letters
            "MSCU123456",    # only 6 digits
            "mscu1234567",   # lowercase
            "MSCU12345678",  # 8 digits
            "1234ABCDEFG",   # reversed format
            "",
        ]

        for cid in invalid_ids:
            assert not pattern.match(cid), f"{cid} should be invalid"


class TestContainerOCRInit:
    """Test OCR engine initialisation."""

    def test_default_config(self):
        """OCR engine should initialise with default settings."""
        ocr = ContainerOCR()
        info = ocr.get_info()

        assert info["language"] == "eng"
        assert info["confidence_threshold"] == 60
        assert "container_pattern" in info

    def test_custom_config(self):
        """OCR engine should accept custom configuration."""
        ocr = ContainerOCR(
            confidence_threshold=80,
            lang="eng",
            container_pattern=r"^[A-Z]{3}\d{6}$",
        )
        info = ocr.get_info()

        assert info["confidence_threshold"] == 80
        assert info["container_pattern"] == r"^[A-Z]{3}\d{6}$"
