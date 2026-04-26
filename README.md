<h1 align="center">
  🚢 Computer Vision Pipeline — Container Tracking
</h1>

<p align="center">
  <strong>End-to-end CV inference pipeline for detecting and tracking shipping containers across video frames</strong>
</p>

<p align="center">
  <img src="https://img.shields.io/badge/Python-3.11-3776AB?logo=python&logoColor=white" alt="Python">
  <img src="https://img.shields.io/badge/YOLOv8-Ultralytics-00FFFF?logo=yolo&logoColor=white" alt="YOLOv8">
  <img src="https://img.shields.io/badge/OpenCV-4.10-5C3EE8?logo=opencv&logoColor=white" alt="OpenCV">
  <img src="https://img.shields.io/badge/Tesseract-OCR-4285F4?logo=google&logoColor=white" alt="Tesseract">
  <img src="https://img.shields.io/badge/FastAPI-0.115-009688?logo=fastapi&logoColor=white" alt="FastAPI">
  <img src="https://img.shields.io/badge/Docker-Containerised-2496ED?logo=docker&logoColor=white" alt="Docker">
</p>

---

## Overview

Production-grade computer vision inference service that detects shipping containers in video feeds, tracks them across frames using IoU-based multi-object tracking, and extracts ISO 6346 container identification codes via Tesseract OCR — all served through a containerised FastAPI application with Prometheus monitoring.

### Key Capabilities

| Capability | Implementation |
|---|---|
| **Object Detection** | YOLOv8 (Ultralytics) with configurable confidence thresholds tuned to minimise false negatives |
| **Multi-Object Tracking** | IoU-based greedy assignment with max-age and min-hits parameters for occlusion handling |
| **OCR Extraction** | Tesseract with CLAHE + adaptive thresholding pre-processing for ISO 6346 code validation |
| **Live Inference** | WebSocket endpoint for real-time video frame streaming |
| **Benchmarking** | Automated precision/recall/latency profiling across lighting and occlusion scenarios |
| **Monitoring** | Prometheus metrics (latency histogram, detection count, active tracks) |

---

## Architecture

```
┌──────────────────────────────────────────────────────────────────────────┐
│                        FastAPI Application                               │
│                                                                          │
│  ┌──────────┐    ┌──────────┐    ┌──────────┐    ┌──────────────────┐   │
│  │  REST API │    │WebSocket │    │ /metrics │    │   Swagger UI     │   │
│  │  /api/v1  │    │ /ws/live │    │Prometheus│    │   /docs          │   │
│  └─────┬─────┘    └─────┬────┘    └──────────┘    └──────────────────┘   │
│        │                │                                                 │
│  ┌─────▼────────────────▼─────────────────────────────────────────────┐  │
│  │                    Inference Pipeline                               │  │
│  │                                                                     │  │
│  │  ┌───────────┐    ┌───────────┐    ┌───────────┐                   │  │
│  │  │  YOLOv8   │───▶│    IoU    │───▶│ Tesseract │                   │  │
│  │  │ Detector  │    │  Tracker  │    │    OCR    │                   │  │
│  │  └───────────┘    └───────────┘    └───────────┘                   │  │
│  │       ▲                                                             │  │
│  │       │            Pre-processing                                   │  │
│  │  ┌────┴────┐   (resize, CLAHE, adaptive threshold)                 │  │
│  │  │  Frame  │                                                        │  │
│  │  │  Input  │                                                        │  │
│  │  └─────────┘                                                        │  │
│  └─────────────────────────────────────────────────────────────────────┘  │
└──────────────────────────────────────────────────────────────────────────┘
```

---

## Project Structure

```
computer-vision-pipeline-container-tracking/
├── app/
│   ├── __init__.py                 # Package metadata
│   ├── main.py                     # FastAPI application entrypoint
│   ├── config.py                   # Pydantic-based configuration
│   ├── api/
│   │   ├── routes.py               # REST endpoints (detect, health, stats)
│   │   └── websocket.py            # WebSocket live feed endpoint
│   ├── core/
│   │   ├── detector.py             # YOLOv8 detection wrapper
│   │   ├── tracker.py              # IoU multi-object tracker
│   │   ├── ocr.py                  # Tesseract OCR with preprocessing
│   │   └── pipeline.py             # End-to-end pipeline orchestrator
│   ├── models/
│   │   └── schemas.py              # Pydantic request/response models
│   ├── utils/
│   │   ├── video.py                # Video I/O helpers
│   │   ├── visualization.py        # Bounding box rendering & HUD overlay
│   │   └── metrics.py              # Prometheus + precision/recall metrics
│   └── benchmarks/
│       └── benchmark.py            # Multi-scenario benchmarking suite
├── tests/
│   ├── test_detector.py            # Detection unit tests
│   ├── test_tracker.py             # Tracker + IoU computation tests
│   ├── test_ocr.py                 # OCR preprocessing + validation tests
│   ├── test_pipeline.py            # Pipeline orchestrator tests
│   └── test_api.py                 # API integration tests
├── scripts/
│   ├── download_model.py           # Download YOLOv8 weights
│   └── run_benchmark.py            # CLI benchmark runner
├── monitoring/
│   └── prometheus.yml              # Prometheus scrape configuration
├── models/                         # YOLOv8 weight files (git-ignored)
├── data/
│   ├── samples/                    # Sample test videos
│   ├── uploads/                    # Uploaded files (runtime)
│   └── outputs/                    # Processed output videos
├── Dockerfile                      # Multi-stage production image
├── docker-compose.yml              # Service orchestration
├── requirements.txt                # Pinned Python dependencies
├── pytest.ini                      # Test configuration
├── .env.example                    # Environment variable template
├── EXPLANATION.md                  # Detailed architectural explanation
└── README.md                       # This file
```

---

## Quick Start

### Prerequisites

- Python 3.11+
- Tesseract OCR (`apt install tesseract-ocr`)
- Docker & Docker Compose (for containerised deployment)

### Local Development

```bash
# 1. Clone the repository
git clone https://github.com/yourusername/computer-vision-pipeline-container-tracking.git
cd computer-vision-pipeline-container-tracking

# 2. Create virtual environment
python -m venv venv
source venv/bin/activate

# 3. Install dependencies
pip install -r requirements.txt

# 4. Configure environment
cp .env.example .env

# 5. Download YOLOv8 model weights
python scripts/download_model.py --size n

# 6. Start the inference service
uvicorn app.main:app --host 0.0.0.0 --port 8000 --reload
```

### Docker Deployment

```bash
# Build and start the service
docker compose up -d --build

# With Prometheus monitoring
docker compose --profile monitoring up -d --build

# View logs
docker compose logs -f inference

# Stop services
docker compose down
```

---

## API Reference

### REST Endpoints

| Method | Endpoint | Description |
|---|---|---|
| `GET` | `/api/v1/health` | Service health check |
| `GET` | `/api/v1/config` | Current pipeline configuration |
| `GET` | `/api/v1/stats` | Runtime statistics |
| `POST` | `/api/v1/detect/image` | Single-image detection + OCR |
| `POST` | `/api/v1/detect/video` | Full-video pipeline processing |
| `POST` | `/api/v1/detect/frame` | Stateful single-frame tracking |
| `POST` | `/api/v1/pipeline/reset` | Reset tracking state |

### WebSocket

| Endpoint | Protocol |
|---|---|
| `ws://localhost:8000/ws/live` | Binary JPEG → JSON results |

### Example: Single Image Detection

```bash
curl -X POST http://localhost:8000/api/v1/detect/image \
  -F "file=@container_image.jpg" \
  -F "enable_ocr=true"
```

Response:
```json
{
  "num_detections": 3,
  "detections": [
    {
      "bbox": {"x1": 120.5, "y1": 80.3, "x2": 450.7, "y2": 320.1},
      "confidence": 0.92,
      "class_id": 7,
      "class_name": "truck"
    }
  ],
  "ocr_results": ["MSCU1234567", null, "HLXU6789012"],
  "timing_ms": {"detection": 45.2, "ocr": 120.5}
}
```

### Interactive API Docs

- **Swagger UI**: `http://localhost:8000/docs`
- **ReDoc**: `http://localhost:8000/redoc`

---

## Configuration

All parameters are configurable via environment variables or `.env` file:

| Variable | Default | Description |
|---|---|---|
| `YOLO_MODEL_PATH` | `models/yolov8n.pt` | Path to YOLOv8 weights |
| `YOLO_CONFIDENCE_THRESHOLD` | `0.35` | Detection confidence (tuned low for FN minimisation) |
| `YOLO_IOU_THRESHOLD` | `0.45` | NMS IoU threshold |
| `YOLO_DEVICE` | `cpu` | Inference device (`cpu`, `cuda`, `0`) |
| `TRACKER_IOU_THRESHOLD` | `0.3` | Track-detection association threshold |
| `TRACKER_MAX_AGE` | `30` | Frames before unmatched track deletion |
| `TRACKER_MIN_HITS` | `3` | Consecutive hits for track confirmation |
| `OCR_CONFIDENCE_THRESHOLD` | `60` | Minimum OCR character confidence |
| `CONTAINER_ID_PATTERN` | `^[A-Z]{4}\d{7}$` | ISO 6346 regex pattern |

---

## Benchmarking

Run precision, recall, and latency benchmarks across multiple scenarios:

```bash
# Synthetic benchmark (no video required)
python scripts/run_benchmark.py

# Benchmark with a video file
python scripts/run_benchmark.py --video data/samples/test.mp4 --frames 200

# Save results to JSON
python scripts/run_benchmark.py --output benchmarks/results/report.json
```

### Benchmark Scenarios

| Scenario | Description |
|---|---|
| `baseline` | Unmodified frames (ideal conditions) |
| `low_light` | 40% brightness simulation |
| `occlusion` | Random rectangles occluding parts of the frame |
| `sensor_noise` | Gaussian noise (σ=25) |
| `motion_blur` | Gaussian blur (k=15) |

---

## Testing

```bash
# Run all tests
pytest

# Run with coverage
pytest --cov=app --cov-report=html

# Run specific test module
pytest tests/test_tracker.py -v
```

---

## Monitoring

The service exposes Prometheus-compatible metrics at `/metrics`:

| Metric | Type | Description |
|---|---|---|
| `pipeline_frames_total` | Counter | Total frames processed |
| `pipeline_detections_total` | Counter | Total detections produced |
| `pipeline_latency_seconds` | Histogram | Per-frame inference latency |
| `pipeline_container_ids_total` | Counter | Unique container IDs detected |
| `pipeline_tracking_active` | Gauge | Currently active tracks |

---

## Design Decisions

### 1. Low Confidence Threshold (0.35)
In physical deployment environments (ports, rail yards), the cost of a **silent failure** (missed container) far exceeds the cost of a few extra false positives. We deliberately tune the confidence threshold lower and rely on the tracker's `min_hits` parameter to filter transient false positives over multiple frames.

### 2. IoU-Only Tracking (No Kalman Filter)
Shipping containers move on predictable, slow trajectories relative to camera frame rate. IoU-based association is sufficient, deterministic, and avoids the tuning burden of a motion model. The `max_age` parameter handles temporary occlusion gracefully.

### 3. Multi-Stage Docker Build
The production image uses a two-stage build to keep the final image lean (~1.2 GB vs ~3.5 GB with build tools). System-level OCR dependencies are installed only in the runtime stage.

---

## Tech Stack

| Component | Technology | Purpose |
|---|---|---|
| Object Detection | **YOLOv8** (Ultralytics) | Real-time object detection |
| Computer Vision | **OpenCV 4.10** | Frame I/O, preprocessing, video handling |
| OCR | **Tesseract** + pytesseract | Container code extraction |
| API | **FastAPI** + Uvicorn | Async HTTP/WebSocket service |
| Containerisation | **Docker** + Docker Compose | Reproducible deployment |
| Monitoring | **Prometheus** | Metrics collection and alerting |
| Testing | **pytest** | Unit and integration tests |
| Logging | **Loguru** | Structured, zero-config logging |

---

## License

MIT License — see [LICENSE](LICENSE) for details.
