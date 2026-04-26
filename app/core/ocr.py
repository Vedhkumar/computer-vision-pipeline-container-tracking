"""
Tesseract OCR Integration
==========================
Extracts container identification codes (ISO 6346 standard) from cropped
detection regions using Tesseract OCR with extensive pre-processing to
handle real-world conditions: variable lighting, motion blur, partial
occlusion, and perspective distortion.

ISO 6346 Container Code Format
-------------------------------
A valid container code consists of:
  - 4 uppercase letters (owner code + equipment category)
  - 7 digits (serial number + check digit)
  Example: MSCU1234567, HLXU6789012

Pre-processing Pipeline
-----------------------
1. Crop the bounding box region from the frame.
2. Convert to grayscale.
3. Apply CLAHE (Contrast Limited Adaptive Histogram Equalisation) to
   normalise lighting variations.
4. Apply bilateral filter to reduce noise while preserving edges.
5. Apply adaptive thresholding for binarisation.
6. Optionally deskew the text region.
7. Run Tesseract with page segmentation mode 7 (single text line).
8. Post-process: strip whitespace, validate against ISO 6346 regex.
"""

from __future__ import annotations

import re
import time
from typing import List, Optional, Tuple

import cv2
import numpy as np
import pytesseract
from loguru import logger
from PIL import Image

from app.config import settings


class ContainerOCR:
    """
    OCR engine for extracting container identification codes from image regions.

    Parameters
    ----------
    tesseract_cmd : str
        Path to the tesseract binary.
    confidence_threshold : int
        Minimum per-character confidence (0–100).
    lang : str
        Tesseract language pack.
    container_pattern : str
        Regex pattern for ISO 6346 container codes.
    """

    def __init__(
        self,
        tesseract_cmd: Optional[str] = None,
        confidence_threshold: Optional[int] = None,
        lang: Optional[str] = None,
        container_pattern: Optional[str] = None,
    ) -> None:
        # Configure Tesseract binary path
        pytesseract.pytesseract.tesseract_cmd = (
            tesseract_cmd or settings.tesseract_cmd
        )
        self._confidence_threshold = (
            confidence_threshold or settings.ocr_confidence_threshold
        )
        self._lang = lang or settings.ocr_lang
        self._pattern = re.compile(
            container_pattern or settings.container_id_pattern
        )

        # Tesseract configuration : PSM 7 = single line of text
        # OEM 3 = default (LSTM + legacy fallback)
        self._tesseract_config = (
            "--oem 3 --psm 7 "
            "-c tessedit_char_whitelist=ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789"
        )

        # CLAHE for contrast normalisation
        self._clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))

        logger.info(
            "OCR engine initialised | lang={} conf_thr={} pattern={}",
            self._lang,
            self._confidence_threshold,
            self._pattern.pattern,
        )

    # ── Pre-processing ──────────────────────────────────────────────────

    def preprocess(self, crop: np.ndarray) -> np.ndarray:
        """
        Apply the full pre-processing pipeline to a cropped detection region.

        Parameters
        ----------
        crop : np.ndarray
            BGR image crop from the original frame.

        Returns
        -------
        np.ndarray
            Binary (thresholded) grayscale image ready for OCR.
        """
        # 1. Convert to grayscale
        gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)

        # 2. Resize if too small (Tesseract struggles below ~30px height)
        h, w = gray.shape[:2]
        if h < 40:
            scale = 40 / h
            gray = cv2.resize(
                gray, None, fx=scale, fy=scale, interpolation=cv2.INTER_CUBIC
            )

        # 3. CLAHE contrast normalisation — critical for outdoor lighting
        gray = self._clahe.apply(gray)

        # 4. Bilateral filter — smooths noise, preserves text edges
        gray = cv2.bilateralFilter(gray, d=9, sigmaColor=75, sigmaSpace=75)

        # 5. Adaptive thresholding — robust to shadow gradients
        binary = cv2.adaptiveThreshold(
            gray,
            255,
            cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
            cv2.THRESH_BINARY,
            blockSize=11,
            C=2,
        )

        # 6. Morphological operations to clean up
        kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (2, 2))
        binary = cv2.morphologyEx(binary, cv2.MORPH_CLOSE, kernel)

        return binary

    def _deskew(self, image: np.ndarray) -> np.ndarray:
        """
        Deskew a binary image by detecting the dominant text angle.
        Uses moments-based skew estimation.
        """
        coords = np.column_stack(np.where(image > 0))
        if len(coords) < 10:
            return image

        angle = cv2.minAreaRect(coords)[-1]

        if angle < -45:
            angle = -(90 + angle)
        else:
            angle = -angle

        if abs(angle) < 0.5:
            return image  # negligible skew

        h, w = image.shape[:2]
        center = (w // 2, h // 2)
        rotation_matrix = cv2.getRotationMatrix2D(center, angle, 1.0)
        rotated = cv2.warpAffine(
            image,
            rotation_matrix,
            (w, h),
            flags=cv2.INTER_CUBIC,
            borderMode=cv2.BORDER_REPLICATE,
        )
        return rotated

    # ── OCR Execution ───────────────────────────────────────────────────

    def extract_text(self, crop: np.ndarray) -> Tuple[str, float]:
        """
        Extract text from a cropped image region.

        Returns
        -------
        Tuple[str, float]
            (extracted_text, average_confidence)
        """
        t0 = time.perf_counter()

        preprocessed = self.preprocess(crop)
        preprocessed = self._deskew(preprocessed)

        # Convert to PIL for pytesseract
        pil_image = Image.fromarray(preprocessed)

        # Get detailed character-level data
        data = pytesseract.image_to_data(
            pil_image,
            lang=self._lang,
            config=self._tesseract_config,
            output_type=pytesseract.Output.DICT,
        )

        # Filter characters by confidence
        text_parts = []
        confidences = []

        for i, conf in enumerate(data["conf"]):
            try:
                conf_val = int(conf)
            except (ValueError, TypeError):
                continue

            if conf_val >= self._confidence_threshold and data["text"][i].strip():
                text_parts.append(data["text"][i].strip())
                confidences.append(conf_val)

        full_text = "".join(text_parts).upper().strip()
        avg_confidence = (
            sum(confidences) / len(confidences) if confidences else 0.0
        )

        elapsed_ms = (time.perf_counter() - t0) * 1000
        logger.debug(
            "OCR result: '{}' (conf={:.1f}%, {:.1f}ms)",
            full_text,
            avg_confidence,
            elapsed_ms,
        )

        return full_text, avg_confidence

    def extract_container_id(
        self, crop: np.ndarray
    ) -> Optional[Tuple[str, float]]:
        """
        Extract and validate an ISO 6346 container identification code.

        Parameters
        ----------
        crop : np.ndarray
            BGR image crop that potentially contains a container ID.

        Returns
        -------
        Optional[Tuple[str, float]]
            (container_id, confidence) if a valid code is found, else None.
        """
        raw_text, confidence = self.extract_text(crop)

        if not raw_text:
            return None

        # Remove spaces and special characters
        cleaned = re.sub(r"[^A-Z0-9]", "", raw_text)

        # Try to find an ISO 6346 pattern in the cleaned text
        # Check exact match first
        if self._pattern.match(cleaned):
            logger.info(
                "Container ID detected: {} (conf={:.1f}%)",
                cleaned,
                confidence,
            )
            return (cleaned, confidence)

        # Sliding window search within longer strings
        for start in range(len(cleaned) - 10):
            candidate = cleaned[start : start + 11]
            if self._pattern.match(candidate):
                logger.info(
                    "Container ID found in substring: {} (conf={:.1f}%)",
                    candidate,
                    confidence,
                )
                return (candidate, confidence)

        logger.trace(
            "No valid container ID in text: '{}'", raw_text
        )
        return None

    def extract_all_text_regions(
        self, frame: np.ndarray, bboxes: List[np.ndarray]
    ) -> List[Optional[Tuple[str, float]]]:
        """
        Run OCR on multiple bounding box regions from a single frame.

        Parameters
        ----------
        frame : np.ndarray
            Full BGR frame.
        bboxes : List[np.ndarray]
            List of [x1, y1, x2, y2] bounding boxes.

        Returns
        -------
        List[Optional[Tuple[str, float]]]
            Container ID results (or None) for each bbox.
        """
        results = []
        h, w = frame.shape[:2]

        for bbox in bboxes:
            x1 = max(0, int(bbox[0]))
            y1 = max(0, int(bbox[1]))
            x2 = min(w, int(bbox[2]))
            y2 = min(h, int(bbox[3]))

            if x2 - x1 < 10 or y2 - y1 < 10:
                results.append(None)
                continue

            crop = frame[y1:y2, x1:x2]
            result = self.extract_container_id(crop)
            results.append(result)

        return results

    def get_info(self) -> dict:
        """Return OCR engine configuration for diagnostics."""
        try:
            version = pytesseract.get_tesseract_version()
        except Exception:
            version = "unknown"

        return {
            "tesseract_version": str(version),
            "language": self._lang,
            "confidence_threshold": self._confidence_threshold,
            "container_pattern": self._pattern.pattern,
        }
