"""Tests for the REST API server module."""

from __future__ import annotations

import pytest
from starlette.testclient import TestClient

from edgeinfer.models import ModelFormat, ModelRegistry, QuantizationType, TaskType
from edgeinfer.resources import ResourceBudget
from edgeinfer.server import create_server


@pytest.fixture()
def client() -> TestClient:
    """Create a test client with a populated server."""
    registry = ModelRegistry()
    registry.register(
        model_id="test-model",
        name="Test Model 7B",
        model_format=ModelFormat.GGUF,
        task_type=TaskType.CHAT,
        parameter_count=7000,
        path="/models/test.gguf",
        size_bytes=4_000_000_000,
        quantization=QuantizationType.Q4_K_M,
    )
    budget = ResourceBudget(max_memory_mb=65536.0, max_loaded_models=4)
    server = create_server(registry=registry, budget=budget)
    return TestClient(server.app)


class TestRootEndpoint:
    """Test the root endpoint."""

    def test_root(self, client: TestClient) -> None:
        """Root returns server info."""
        resp = client.get("/")
        assert resp.status_code == 200
        data = resp.json()
        assert data["name"] == "edgeinfer"
        assert data["version"] == "0.1.0"


class TestHealthEndpoint:
    """Test the health endpoint."""

    def test_health(self, client: TestClient) -> None:
        """Health endpoint returns status."""
        resp = client.get("/health")
        assert resp.status_code == 200
        data = resp.json()
        assert data["status"] == "healthy"
        assert "total_requests" in data
        assert "uptime_seconds" in data


class TestModelsEndpoints:
    """Test model listing and detail endpoints."""

    def test_list_models(self, client: TestClient) -> None:
        """List models returns registered models."""
        resp = client.get("/v1/models")
        assert resp.status_code == 200
        data = resp.json()
        assert data["object"] == "list"
        assert len(data["data"]) == 1
        assert data["data"][0]["id"] == "test-model"

    def test_get_model(self, client: TestClient) -> None:
        """Get specific model returns details."""
        resp = client.get("/v1/models/test-model")
        assert resp.status_code == 200
        data = resp.json()
        assert data["id"] == "test-model"
        assert data["name"] == "Test Model 7B"
        assert "versions" in data

    def test_get_model_not_found(self, client: TestClient) -> None:
        """Get nonexistent model returns 404."""
        resp = client.get("/v1/models/nonexistent")
        assert resp.status_code == 404


class TestCompletionsEndpoint:
    """Test the /v1/completions endpoint."""

    def test_completions_success(self, client: TestClient) -> None:
        """Successful completion returns expected format."""
        # Load model first
        client.post("/v1/models/test-model/load")

        resp = client.post(
            "/v1/completions",
            json={
                "model": "test-model",
                "prompt": "Explain networking.",
                "max_tokens": 64,
            },
        )
        assert resp.status_code == 200
        data = resp.json()
        assert data["object"] == "text_completion"
        assert data["model"] == "test-model"
        assert len(data["choices"]) == 1
        assert "text" in data["choices"][0]
        assert data["usage"]["total_tokens"] > 0

    def test_completions_missing_params(self, client: TestClient) -> None:
        """Missing required params returns 400."""
        resp = client.post("/v1/completions", json={"model": "test-model"})
        assert resp.status_code == 400

    def test_completions_model_not_found(self, client: TestClient) -> None:
        """Unknown model returns 404."""
        resp = client.post(
            "/v1/completions",
            json={
                "model": "ghost",
                "prompt": "test",
            },
        )
        assert resp.status_code == 404

    def test_completions_model_not_loaded(self, client: TestClient) -> None:
        """Unloaded model returns 503."""
        resp = client.post(
            "/v1/completions",
            json={
                "model": "test-model",
                "prompt": "test",
            },
        )
        assert resp.status_code == 503


class TestChatCompletionsEndpoint:
    """Test the /v1/chat/completions endpoint."""

    def test_chat_completions_success(self, client: TestClient) -> None:
        """Successful chat completion returns expected format."""
        client.post("/v1/models/test-model/load")

        resp = client.post(
            "/v1/chat/completions",
            json={
                "model": "test-model",
                "messages": [
                    {"role": "user", "content": "Hello there."},
                ],
                "max_tokens": 64,
            },
        )
        assert resp.status_code == 200
        data = resp.json()
        assert data["object"] == "chat.completion"
        assert data["choices"][0]["message"]["role"] == "assistant"
        assert data["usage"]["total_tokens"] > 0

    def test_chat_completions_missing_messages(self, client: TestClient) -> None:
        """Missing messages returns 400."""
        resp = client.post("/v1/chat/completions", json={"model": "test-model"})
        assert resp.status_code == 400

    def test_chat_completions_not_loaded(self, client: TestClient) -> None:
        """Unloaded model returns 503."""
        resp = client.post(
            "/v1/chat/completions",
            json={
                "model": "test-model",
                "messages": [{"role": "user", "content": "test"}],
            },
        )
        assert resp.status_code == 503


class TestTokenCountEndpoint:
    """Test the token count endpoint."""

    def test_token_count(self, client: TestClient) -> None:
        """Token count returns positive count."""
        resp = client.post("/v1/token/count", json={"text": "Hello world, this is a test."})
        assert resp.status_code == 200
        data = resp.json()
        assert data["token_count"] > 0
        assert data["text_length"] > 0


class TestMetricsEndpoint:
    """Test the Prometheus metrics endpoint."""

    def test_metrics(self, client: TestClient) -> None:
        """Metrics endpoint returns Prometheus format."""
        resp = client.get("/metrics")
        assert resp.status_code == 200
        assert "edgeinfer_requests_total" in resp.text


class TestModelLoadUnload:
    """Test model load/unload endpoints."""

    def test_load_model(self, client: TestClient) -> None:
        """Loading a model returns success."""
        resp = client.post("/v1/models/test-model/load")
        assert resp.status_code == 200
        assert resp.json()["loaded"] is True

    def test_unload_model(self, client: TestClient) -> None:
        """Unloading a model returns success."""
        client.post("/v1/models/test-model/load")
        resp = client.post("/v1/models/test-model/unload")
        assert resp.status_code == 200
        assert resp.json()["loaded"] is False

    def test_load_nonexistent(self, client: TestClient) -> None:
        """Loading nonexistent model returns 404."""
        resp = client.post("/v1/models/ghost/load")
        assert resp.status_code == 404

    def test_unload_nonexistent(self, client: TestClient) -> None:
        """Unloading nonexistent model returns 404."""
        resp = client.post("/v1/models/ghost/unload")
        assert resp.status_code == 404


class TestResourcesEndpoint:
    """Test the resources endpoint."""

    def test_resources(self, client: TestClient) -> None:
        """Resources endpoint returns budget and usage."""
        resp = client.get("/v1/resources")
        assert resp.status_code == 200
        data = resp.json()
        assert "budget" in data
        assert "usage" in data
        assert data["budget"]["max_memory_mb"] > 0


class TestBenchmarkEndpoint:
    """Test the benchmark endpoint."""

    def test_benchmark_no_models(self, client: TestClient) -> None:
        """Benchmark with no loaded models returns empty."""
        resp = client.post("/v1/benchmark", json={})
        assert resp.status_code == 200
        data = resp.json()
        assert data["benchmarks"] == []

    def test_benchmark_with_loaded(self, client: TestClient) -> None:
        """Benchmark with loaded model returns results."""
        client.post("/v1/models/test-model/load")
        resp = client.post("/v1/benchmark", json={"iterations": 1})
        assert resp.status_code == 200
        data = resp.json()
        assert len(data["benchmarks"]) == 1
        assert data["benchmarks"][0]["model_id"] == "test-model"
