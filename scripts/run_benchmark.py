#!/usr/bin/env python3
"""
Run Pipeline Benchmarks
=======================
Convenience script for running the benchmarking suite from the command line.

Usage:
    python scripts/run_benchmark.py
    python scripts/run_benchmark.py --video data/samples/test.mp4
    python scripts/run_benchmark.py --frames 200 --output results.json
"""

import argparse
import sys
from pathlib import Path

# Add project root to path
PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from app.benchmarks.benchmark import PipelineBenchmark


def main():
    parser = argparse.ArgumentParser(description="Run pipeline benchmarks")
    parser.add_argument(
        "--video",
        type=str,
        default=None,
        help="Path to test video file (omit for synthetic frames)",
    )
    parser.add_argument(
        "--frames",
        type=int,
        default=50,
        help="Number of frames to benchmark (excluding warmup)",
    )
    parser.add_argument(
        "--warmup",
        type=int,
        default=5,
        help="Number of warmup frames (not included in metrics)",
    )
    parser.add_argument(
        "--output",
        type=str,
        default=None,
        help="Save results to JSON file",
    )
    parser.add_argument(
        "--no-ocr",
        action="store_true",
        help="Disable OCR for detection-only benchmarks",
    )

    args = parser.parse_args()

    from app.core.pipeline import InferencePipeline

    pipeline = InferencePipeline(enable_ocr=not args.no_ocr)
    benchmark = PipelineBenchmark(
        pipeline=pipeline,
        num_frames=args.frames,
        warmup_frames=args.warmup,
    )

    print(f"\n{'═' * 60}")
    print(f"  Container Tracking Pipeline — Benchmark Suite")
    print(f"  Frames: {args.frames} (+{args.warmup} warmup)")
    print(f"  OCR: {'disabled' if args.no_ocr else 'enabled'}")
    print(f"  Source: {args.video or 'synthetic frames'}")
    print(f"{'═' * 60}\n")

    if args.video:
        results = benchmark.run_on_video(args.video)
    else:
        results = benchmark.run_on_synthetic()

    benchmark.print_report(results)

    if args.output:
        benchmark.save_report(results, args.output)
        print(f"Results saved to: {args.output}")


if __name__ == "__main__":
    main()
