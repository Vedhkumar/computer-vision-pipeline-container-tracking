"""
Visualization Utilities
=======================
Drawing functions for overlaying bounding boxes, track IDs, container
codes, and trajectory trails on video frames.  Uses a carefully chosen
colour palette that remains legible across varying backgrounds.
"""

from __future__ import annotations

from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np

from app.core.detector import Detection
from app.core.tracker import Track


# ────────────────────────────────────────────────────────────────────────────
# Colour Palette (designed for visibility on diverse backgrounds)
# ────────────────────────────────────────────────────────────────────────────

# 20 distinct, high-contrast colours (BGR format for OpenCV)
TRACK_COLOURS = [
    (255, 85, 85),     # coral red
    (85, 255, 85),     # lime green
    (85, 85, 255),     # vivid blue
    (255, 255, 85),    # yellow
    (255, 85, 255),    # magenta
    (85, 255, 255),    # cyan
    (255, 170, 85),    # orange
    (170, 85, 255),    # purple
    (85, 255, 170),    # mint
    (255, 85, 170),    # pink
    (170, 255, 85),    # chartreuse
    (85, 170, 255),    # sky blue
    (255, 220, 170),   # peach
    (170, 255, 220),   # seafoam
    (220, 170, 255),   # lavender
    (255, 170, 220),   # rose
    (170, 220, 255),   # baby blue
    (220, 255, 170),   # pale lime
    (255, 200, 200),   # light salmon
    (200, 200, 255),   # periwinkle
]


def get_track_colour(track_id: int) -> Tuple[int, int, int]:
    """Get a deterministic colour for a track ID."""
    return TRACK_COLOURS[track_id % len(TRACK_COLOURS)]


# ────────────────────────────────────────────────────────────────────────────
# Visualiser
# ────────────────────────────────────────────────────────────────────────────

class Visualizer:
    """
    Draws detection and tracking annotations on video frames.

    Parameters
    ----------
    font_scale : float
        Text size multiplier.
    thickness : int
        Line and text thickness in pixels.
    show_confidence : bool
        Display confidence scores alongside labels.
    show_trajectory : bool
        Draw track history trails.
    trail_length : int
        Maximum number of historical positions to draw in trail.
    """

    def __init__(
        self,
        font_scale: float = 0.6,
        thickness: int = 2,
        show_confidence: bool = True,
        show_trajectory: bool = True,
        trail_length: int = 30,
    ) -> None:
        self.font_scale = font_scale
        self.thickness = thickness
        self.show_confidence = show_confidence
        self.show_trajectory = show_trajectory
        self.trail_length = trail_length
        self._font = cv2.FONT_HERSHEY_SIMPLEX

    def draw_detection(
        self,
        frame: np.ndarray,
        detection: Detection,
        colour: Tuple[int, int, int] = (0, 255, 0),
    ) -> np.ndarray:
        """Draw a bounding box and label for a single detection."""
        x1, y1, x2, y2 = detection.bbox.astype(int)

        # Bounding box
        cv2.rectangle(frame, (x1, y1), (x2, y2), colour, self.thickness)

        # Label background
        label = detection.class_name
        if self.show_confidence:
            label += f" {detection.confidence:.2f}"

        (tw, th), baseline = cv2.getTextSize(
            label, self._font, self.font_scale, self.thickness
        )
        cv2.rectangle(
            frame,
            (x1, y1 - th - baseline - 4),
            (x1 + tw + 4, y1),
            colour,
            -1,
        )

        # Label text (always black for readability)
        cv2.putText(
            frame,
            label,
            (x1 + 2, y1 - baseline - 2),
            self._font,
            self.font_scale,
            (0, 0, 0),
            self.thickness,
        )

        return frame

    def draw_track(
        self,
        frame: np.ndarray,
        track: Track,
    ) -> np.ndarray:
        """Draw a tracked object with its ID, container code, and trail."""
        colour = get_track_colour(track.track_id)
        x1, y1, x2, y2 = track.bbox.astype(int)

        # Bounding box (thicker for confirmed tracks)
        box_thickness = self.thickness + 1
        cv2.rectangle(frame, (x1, y1), (x2, y2), colour, box_thickness)

        # ── Label ───────────────────────────────────────────────────────
        parts = [f"ID:{track.track_id}"]
        if track.container_id:
            parts.append(track.container_id)
        if self.show_confidence:
            parts.append(f"{track.confidence:.2f}")
        label = " | ".join(parts)

        (tw, th), baseline = cv2.getTextSize(
            label, self._font, self.font_scale, self.thickness
        )
        cv2.rectangle(
            frame,
            (x1, y1 - th - baseline - 6),
            (x1 + tw + 6, y1),
            colour,
            -1,
        )
        cv2.putText(
            frame,
            label,
            (x1 + 3, y1 - baseline - 3),
            self._font,
            self.font_scale,
            (0, 0, 0),
            self.thickness,
        )

        # ── Trajectory trail ────────────────────────────────────────────
        if self.show_trajectory and len(track.history) > 1:
            history = track.history[-self.trail_length :]
            for i in range(1, len(history)):
                p1 = self._bbox_center(history[i - 1])
                p2 = self._bbox_center(history[i])

                # Fade older points
                alpha = i / len(history)
                trail_colour = tuple(int(c * alpha) for c in colour)

                cv2.line(frame, p1, p2, trail_colour, max(1, self.thickness - 1))

        # ── Center dot ──────────────────────────────────────────────────
        center = self._bbox_center(track.bbox)
        cv2.circle(frame, center, 4, colour, -1)

        return frame

    def draw_frame_result(
        self,
        frame: np.ndarray,
        result,
    ) -> np.ndarray:
        """
        Draw all detections, tracks, and an info overlay for a FrameResult.
        """
        annotated = frame.copy()

        # Draw detections (thin, semi-transparent green)
        for det in result.detections:
            self.draw_detection(annotated, det, colour=(0, 200, 0))

        # Draw tracks (coloured by ID, with labels and trails)
        for track in result.tracks:
            self.draw_track(annotated, track)

        # ── Info overlay (top-left) ─────────────────────────────────────
        info_lines = [
            f"Frame: {result.frame_id}",
            f"Detections: {len(result.detections)}",
            f"Tracks: {len(result.tracks)}",
        ]

        if result.timing:
            total = result.timing.get("total", 0)
            info_lines.append(f"Latency: {total:.1f}ms")
            fps = 1000 / total if total > 0 else 0
            info_lines.append(f"FPS: {fps:.1f}")

        # Container IDs detected
        ids = [
            v for v in result.ocr_results.values() if v is not None
        ]
        if ids:
            info_lines.append(f"Containers: {', '.join(ids)}")

        # Draw semi-transparent background
        y_offset = 10
        max_width = 0
        for line in info_lines:
            (tw, th), _ = cv2.getTextSize(
                line, self._font, self.font_scale * 0.8, 1
            )
            max_width = max(max_width, tw)

        overlay = annotated.copy()
        cv2.rectangle(
            overlay,
            (5, 5),
            (max_width + 20, y_offset + len(info_lines) * 22 + 5),
            (0, 0, 0),
            -1,
        )
        cv2.addWeighted(overlay, 0.6, annotated, 0.4, 0, annotated)

        for line in info_lines:
            cv2.putText(
                annotated,
                line,
                (10, y_offset + 15),
                self._font,
                self.font_scale * 0.8,
                (255, 255, 255),
                1,
            )
            y_offset += 22

        return annotated

    @staticmethod
    def _bbox_center(bbox: np.ndarray) -> Tuple[int, int]:
        """Get the pixel center of a bounding box."""
        cx = int((bbox[0] + bbox[2]) / 2)
        cy = int((bbox[1] + bbox[3]) / 2)
        return (cx, cy)
