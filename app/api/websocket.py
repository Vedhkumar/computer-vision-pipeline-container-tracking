"""
WebSocket Live Feed
===================
Provides a WebSocket endpoint for real-time video frame streaming.
Clients send raw JPEG frames as binary messages; the server runs the
full inference pipeline and returns JSON results for each frame.

Protocol
--------
Client → Server : binary (JPEG-encoded frame)
Server → Client : JSON (FrameResult)

Usage with Python client:
    import asyncio
    import websockets
    import cv2, json

    async def stream():
        async with websockets.connect("ws://localhost:8000/ws/live") as ws:
            cap = cv2.VideoCapture(0)
            while True:
                ret, frame = cap.read()
                _, buffer = cv2.imencode(".jpg", frame)
                await ws.send(buffer.tobytes())
                result = json.loads(await ws.recv())
                print(result)
"""

from __future__ import annotations

import json
import time

import cv2
import numpy as np
from fastapi import APIRouter, WebSocket, WebSocketDisconnect
from loguru import logger

from app.api.routes import get_pipeline

ws_router = APIRouter()


@ws_router.websocket("/ws/live")
async def websocket_live_feed(websocket: WebSocket):
    """
    WebSocket endpoint for live video frame inference.

    Accepts binary JPEG frames and returns JSON inference results.
    Maintains tracking state across the WebSocket session lifetime.
    """
    await websocket.accept()
    logger.info("WebSocket client connected: {}", websocket.client)

    pipeline = get_pipeline()
    pipeline.reset()  # Fresh state for this session
    frame_count = 0

    try:
        while True:
            # Receive binary frame data
            data = await websocket.receive_bytes()

            # Decode JPEG to OpenCV frame
            nparr = np.frombuffer(data, np.uint8)
            frame = cv2.imdecode(nparr, cv2.IMREAD_COLOR)

            if frame is None:
                await websocket.send_json({
                    "error": "Failed to decode frame",
                    "frame_id": frame_count,
                })
                continue

            # Run inference pipeline
            t0 = time.perf_counter()
            result = pipeline.process_frame(frame, frame_id=frame_count)
            total_ms = (time.perf_counter() - t0) * 1000

            # Send result as JSON
            response = {
                "frame_id": result.frame_id,
                "num_detections": len(result.detections),
                "num_tracks": len(result.tracks),
                "tracks": [
                    {
                        "track_id": t.track_id,
                        "bbox": t.bbox.tolist(),
                        "class_name": t.class_name,
                        "confidence": round(t.confidence, 3),
                        "container_id": t.container_id,
                    }
                    for t in result.tracks
                ],
                "ocr_results": {
                    str(k): v for k, v in result.ocr_results.items()
                },
                "latency_ms": round(total_ms, 2),
            }

            await websocket.send_json(response)
            frame_count += 1

    except WebSocketDisconnect:
        logger.info(
            "WebSocket client disconnected after {} frames",
            frame_count,
        )
    except Exception as e:
        logger.error("WebSocket error: {}", str(e))
        try:
            await websocket.close(code=1011, reason=str(e))
        except Exception:
            pass
