"""
Integration Tests — FastAPI Application
========================================
Tests the API endpoints using FastAPI's test client.
"""

import pytest
from fastapi.testclient import TestClient

from app.main import app


@pytest.fixture
def client():
    """Create a test client for the FastAPI application."""
    return TestClient(app)


class TestHealthEndpoint:
    """Test the /api/v1/health endpoint."""

    def test_health_returns_200(self, client):
        """Health check should return 200 OK."""
        resp = client.get("/api/v1/health")
        assert resp.status_code == 200

    def test_health_response_format(self, client):
        """Health response should contain required fields."""
        resp = client.get("/api/v1/health")
        data = resp.json()

        assert data["status"] == "healthy"
        assert "service" in data
        assert "version" in data
        assert "uptime_seconds" in data


class TestConfigEndpoint:
    """Test the /api/v1/config endpoint."""

    def test_config_returns_200(self, client):
        """Config endpoint should return 200 OK."""
        resp = client.get("/api/v1/config")
        assert resp.status_code == 200

    def test_config_response_fields(self, client):
        """Config should expose non-sensitive pipeline parameters."""
        resp = client.get("/api/v1/config")
        data = resp.json()

        assert "yolo_model" in data
        assert "confidence_threshold" in data
        assert "device" in data
        assert "tracker_iou_threshold" in data


class TestRootEndpoint:
    """Test the root landing page."""

    def test_root_returns_html(self, client):
        """Root should return an HTML landing page."""
        resp = client.get("/")
        assert resp.status_code == 200
        assert "text/html" in resp.headers["content-type"]
        assert "Container Tracking Pipeline" in resp.text


class TestDetectImageEndpoint:
    """Test the /api/v1/detect/image endpoint."""

    def test_reject_invalid_content_type(self, client):
        """Should reject non-image uploads."""
        resp = client.post(
            "/api/v1/detect/image",
            files={"file": ("test.txt", b"not an image", "text/plain")},
        )
        assert resp.status_code == 400


class TestPipelineReset:
    """Test the /api/v1/pipeline/reset endpoint."""

    def test_reset_returns_200(self, client):
        """Pipeline reset should succeed."""
        resp = client.post("/api/v1/pipeline/reset")
        assert resp.status_code == 200
        assert resp.json()["status"] == "ok"
