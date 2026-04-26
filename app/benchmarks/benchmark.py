"""
Benchmarking Suite
==================
Measures detection precision, recall, F1, and per-frame latency across
varying conditions (baseline, low-light, occlusion) using synthetic
test scenarios.

Usage:
    python -m app.benchmarks.benchmark
    python scripts/run_benchmark.py --video data/samples/test.mp4

Output:
    Prints a formatted report and optionally saves results as JSON.
"""

from __future__ import annotations

import json
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional

import cv2
import numpy as np
from loguru import logger

from app.config import settings, PROJECT_ROOT
from app.core.detector import ContainerDetector
from app.core.tracker import IoUTracker
from app.core.pipeline import InferencePipeline
from app.utils.metrics import (
    DetectionMetrics,
    LatencyProfile,
    compute_detection_metrics,
)


# ────────────────────────────────────────────────────────────────────────────
# Benchmark Scenarios
# ────────────────────────────────────────────────────────────────────────────

@dataclass
class BenchmarkScenario:
    """Definition of a test scenario for benchmarking."""

    name: str
    description: str
    frame_modifier: Optional[callable] = None  # f(frame) -> frame

    def apply(self, frame: np.ndarray) -> np.ndarray:
        """Apply the scenario's frame modifier."""
        if self.frame_modifier:
            return self.frame_modifier(frame.copy())
        return frame


def _darken_frame(frame: np.ndarray) -> np.ndarray:
    """Simulate low-light conditions by reducing brightness by 60%."""
    return (frame * 0.4).astype(np.uint8)


def _add_occlusion(frame: np.ndarray) -> np.ndarray:
    """Simulate partial occlusion with black rectangles."""
    h, w = frame.shape[:2]
    # Add 3 random occlusion rectangles
    for _ in range(3):
        x1 = np.random.randint(0, w - 100)
        y1 = np.random.randint(0, h - 100)
        x2 = x1 + np.random.randint(50, 150)
        y2 = y1 + np.random.randint(50, 150)
        cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 0, 0), -1)
    return frame


def _add_noise(frame: np.ndarray) -> np.ndarray:
    """Simulate sensor noise."""
    noise = np.random.normal(0, 25, frame.shape).astype(np.int16)
    noisy = np.clip(frame.astype(np.int16) + noise, 0, 255).astype(np.uint8)
    return noisy


def _add_blur(frame: np.ndarray) -> np.ndarray:
    """Simulate motion blur."""
    return cv2.GaussianBlur(frame, (15, 15), 0)


# Default benchmark scenarios
DEFAULT_SCENARIOS = [
    BenchmarkScenario(
        name="baseline",
        description="Unmodified frames (ideal conditions)",
    ),
    BenchmarkScenario(
        name="low_light",
        description="Simulated low-light (40% brightness)",
        frame_modifier=_darken_frame,
    ),
    BenchmarkScenario(
        name="occlusion",
        description="Partial occlusion with random rectangles",
        frame_modifier=_add_occlusion,
    ),
    BenchmarkScenario(
        name="sensor_noise",
        description="Gaussian noise (σ=25) simulating sensor noise",
        frame_modifier=_add_noise,
    ),
    BenchmarkScenario(
        name="motion_blur",
        description="Gaussian blur (k=15) simulating motion blur",
        frame_modifier=_add_blur,
    ),
]


# ────────────────────────────────────────────────────────────────────────────
# Benchmark Runner
# ────────────────────────────────────────────────────────────────────────────

@dataclass
class ScenarioResult:
    """Result of running one benchmark scenario."""

    scenario_name: str
    scenario_description: str
    num_frames: int
    latency: dict  # LatencyProfile.to_dict()
    detection_metrics: Optional[dict] = None  # DetectionMetrics.to_dict()

    def to_dict(self) -> dict:
        return {
            "scenario": self.scenario_name,
            "description": self.scenario_description,
            "num_frames": self.num_frames,
            "latency": self.latency,
            "detection_metrics": self.detection_metrics,
        }


class PipelineBenchmark:
    """
    Benchmarks the inference pipeline across multiple scenarios.

    Usage:
        benchmark = PipelineBenchmark()
        results = benchmark.run_on_video("data/samples/test.mp4")
        benchmark.print_report(results)
    """

    def __init__(
        self,
        pipeline: Optional[InferencePipeline] = None,
        scenarios: Optional[List[BenchmarkScenario]] = None,
        warmup_frames: int = 10,
        num_frames: int = 100,
    ) -> None:
        self.pipeline = pipeline or InferencePipeline(enable_ocr=True)
        self.scenarios = scenarios or DEFAULT_SCENARIOS
        self.warmup_frames = warmup_frames
        self.num_frames = num_frames

    def run_on_video(
        self,
        video_path: str | Path,
    ) -> List[ScenarioResult]:
        """
        Run all benchmark scenarios on a video file.

        Parameters
        ----------
        video_path : str or Path
            Path to test video.

        Returns
        -------
        List[ScenarioResult]
        """
        video_path = Path(video_path)
        if not video_path.exists():
            raise FileNotFoundError(f"Video not found: {video_path}")

        results: List[ScenarioResult] = []

        for scenario in self.scenarios:
            logger.info("Running benchmark: {}", scenario.name)
            result = self._run_scenario(video_path, scenario)
            results.append(result)

        return results

    def run_on_synthetic(self) -> List[ScenarioResult]:
        """
        Run benchmarks on synthetic frames (no video file required).
        Creates 640×480 frames with random shapes to simulate objects.
        """
        results: List[ScenarioResult] = []

        for scenario in self.scenarios:
            logger.info("Running synthetic benchmark: {}", scenario.name)
            latency_profile = LatencyProfile()
            self.pipeline.reset()

            for i in range(self.warmup_frames + self.num_frames):
                # Generate synthetic frame with random coloured rectangles
                frame = np.random.randint(100, 200, (480, 640, 3), dtype=np.uint8)
                for _ in range(np.random.randint(1, 5)):
                    x1 = np.random.randint(0, 500)
                    y1 = np.random.randint(0, 350)
                    x2 = x1 + np.random.randint(50, 140)
                    y2 = y1 + np.random.randint(50, 130)
                    colour = tuple(int(c) for c in np.random.randint(0, 255, 3))
                    cv2.rectangle(frame, (x1, y1), (x2, y2), colour, -1)

                frame = scenario.apply(frame)

                t0 = time.perf_counter()
                self.pipeline.process_frame(frame, frame_id=i)
                elapsed_ms = (time.perf_counter() - t0) * 1000

                if i >= self.warmup_frames:
                    latency_profile.add(elapsed_ms)

            results.append(
                ScenarioResult(
                    scenario_name=scenario.name,
                    scenario_description=scenario.description,
                    num_frames=self.num_frames,
                    latency=latency_profile.to_dict(),
                )
            )

        return results

    def _run_scenario(
        self,
        video_path: Path,
        scenario: BenchmarkScenario,
    ) -> ScenarioResult:
        """Run a single scenario on a video file."""
        cap = cv2.VideoCapture(str(video_path))
        if not cap.isOpened():
            raise RuntimeError(f"Cannot open: {video_path}")

        latency_profile = LatencyProfile()
        self.pipeline.reset()
        frame_id = 0

        try:
            while frame_id < self.warmup_frames + self.num_frames:
                ret, frame = cap.read()
                if not ret:
                    # Loop video if shorter than needed
                    cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
                    ret, frame = cap.read()
                    if not ret:
                        break

                frame = scenario.apply(frame)

                t0 = time.perf_counter()
                self.pipeline.process_frame(frame, frame_id=frame_id)
                elapsed_ms = (time.perf_counter() - t0) * 1000

                if frame_id >= self.warmup_frames:
                    latency_profile.add(elapsed_ms)

                frame_id += 1
        finally:
            cap.release()

        return ScenarioResult(
            scenario_name=scenario.name,
            scenario_description=scenario.description,
            num_frames=latency_profile.count,
            latency=latency_profile.to_dict(),
        )

    @staticmethod
    def print_report(results: List[ScenarioResult]) -> None:
        """Print a formatted benchmark report to stdout."""
        print("\n" + "=" * 80)
        print("  PIPELINE BENCHMARK REPORT")
        print("=" * 80)

        for r in results:
            print(f"\n{'─' * 60}")
            print(f"  Scenario: {r.scenario_name}")
            print(f"  {r.scenario_description}")
            print(f"{'─' * 60}")
            print(f"  Frames processed : {r.num_frames}")

            lat = r.latency
            print(f"  Mean latency     : {lat.get('mean_ms', 0):.2f} ms")
            print(f"  Median latency   : {lat.get('median_ms', 0):.2f} ms")
            print(f"  P95 latency      : {lat.get('p95_ms', 0):.2f} ms")
            print(f"  P99 latency      : {lat.get('p99_ms', 0):.2f} ms")
            print(f"  Min / Max        : {lat.get('min_ms', 0):.2f} / {lat.get('max_ms', 0):.2f} ms")

            mean_ms = lat.get("mean_ms", 0)
            fps = 1000 / mean_ms if mean_ms > 0 else 0
            print(f"  Effective FPS    : {fps:.1f}")

            if r.detection_metrics:
                dm = r.detection_metrics
                print(f"  Precision        : {dm.get('precision', 0):.4f}")
                print(f"  Recall           : {dm.get('recall', 0):.4f}")
                print(f"  F1 Score         : {dm.get('f1_score', 0):.4f}")

        print(f"\n{'=' * 80}\n")

    @staticmethod
    def save_report(
        results: List[ScenarioResult],
        output_path: str | Path,
    ) -> None:
        """Save benchmark results as JSON."""
        output_path = Path(output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)

        data = [r.to_dict() for r in results]
        output_path.write_text(json.dumps(data, indent=2))
        logger.info("Benchmark report saved to {}", output_path)


# ────────────────────────────────────────────────────────────────────────────
# CLI Entry Point
# ────────────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Run pipeline benchmarks")
    parser.add_argument(
        "--video",
        type=str,
        default=None,
        help="Path to test video (omit for synthetic benchmark)",
    )
    parser.add_argument("--frames", type=int, default=50)
    parser.add_argument("--warmup", type=int, default=5)
    parser.add_argument("--output", type=str, default=None)

    args = parser.parse_args()

    benchmark = PipelineBenchmark(
        num_frames=args.frames,
        warmup_frames=args.warmup,
    )

    if args.video:
        results = benchmark.run_on_video(args.video)
    else:
        results = benchmark.run_on_synthetic()

    benchmark.print_report(results)

    if args.output:
        benchmark.save_report(results, args.output)
