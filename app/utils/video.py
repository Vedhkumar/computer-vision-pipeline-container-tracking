"""
Video I/O Utilities
===================
Helpers for reading video files and camera streams with OpenCV,
including metadata extraction and frame iteration.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Generator, Optional, Tuple

import cv2
import numpy as np
from loguru import logger


@dataclass
class VideoInfo:
    """Metadata about a video source."""

    path: str
    width: int
    height: int
    fps: float
    total_frames: int
    duration_seconds: float
    codec: str

    def to_dict(self) -> dict:
        return {
            "path": self.path,
            "resolution": f"{self.width}x{self.height}",
            "fps": round(self.fps, 2),
            "total_frames": self.total_frames,
            "duration_seconds": round(self.duration_seconds, 2),
            "codec": self.codec,
        }


def get_video_info(video_path: str | Path) -> VideoInfo:
    """Extract metadata from a video file."""
    path = Path(video_path)
    cap = cv2.VideoCapture(str(path))

    if not cap.isOpened():
        raise RuntimeError(f"Cannot open video: {path}")

    try:
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        codec_int = int(cap.get(cv2.CAP_PROP_FOURCC))
        codec = "".join(chr((codec_int >> 8 * i) & 0xFF) for i in range(4))

        return VideoInfo(
            path=str(path),
            width=width,
            height=height,
            fps=fps,
            total_frames=total_frames,
            duration_seconds=total_frames / fps if fps > 0 else 0,
            codec=codec,
        )
    finally:
        cap.release()


def read_frames(
    video_path: str | Path,
    max_frames: Optional[int] = None,
    skip_n: int = 1,
    resize: Optional[Tuple[int, int]] = None,
) -> Generator[Tuple[int, np.ndarray], None, None]:
    """
    Generator that yields (frame_id, frame) tuples from a video file.

    Parameters
    ----------
    video_path : str or Path
        Path to the video file.
    max_frames : int, optional
        Maximum number of frames to yield.
    skip_n : int
        Yield every Nth frame (1 = every frame).
    resize : Tuple[int, int], optional
        Resize frames to (width, height).

    Yields
    ------
    Tuple[int, np.ndarray]
        (frame_index, BGR frame)
    """
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"Cannot open video: {video_path}")

    frame_id = 0
    yielded = 0

    try:
        while True:
            ret, frame = cap.read()
            if not ret:
                break

            if frame_id % skip_n == 0:
                if resize:
                    frame = cv2.resize(frame, resize, interpolation=cv2.INTER_AREA)
                yield frame_id, frame
                yielded += 1

                if max_frames and yielded >= max_frames:
                    break

            frame_id += 1
    finally:
        cap.release()

    logger.debug("Read {} frames from {}", yielded, video_path)


def create_video_writer(
    output_path: str | Path,
    fps: float,
    width: int,
    height: int,
    codec: str = "mp4v",
) -> cv2.VideoWriter:
    """Create an OpenCV VideoWriter with the specified parameters."""
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    fourcc = cv2.VideoWriter_fourcc(*codec)
    writer = cv2.VideoWriter(str(output_path), fourcc, fps, (width, height))

    if not writer.isOpened():
        raise RuntimeError(f"Cannot create video writer: {output_path}")

    logger.info(
        "Video writer created: {} ({}x{} @ {:.1f} FPS)",
        output_path.name,
        width,
        height,
        fps,
    )
    return writer
