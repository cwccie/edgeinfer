"""Tests for the health monitoring / metrics module."""

from __future__ import annotations

from edgeinfer.metrics import MetricsCollector


class TestMetricsCollector:
    """Test suite for MetricsCollector."""

    def test_empty_health(self, metrics: MetricsCollector) -> None:
        """Health snapshot with no requests returns zeros."""
        health = metrics.get_health()
        assert health.total_requests == 0
        assert health.total_errors == 0
        assert health.error_rate == 0.0
        assert health.latency_p50_ms == 0.0

    def test_record_successful_request(self, metrics: MetricsCollector) -> None:
        """Recording a successful request updates totals."""
        metrics.record_request("model-a", latency_ms=50.0, tokens=10, success=True)
        health = metrics.get_health()
        assert health.total_requests == 1
        assert health.total_errors == 0
        assert health.tokens_generated == 10

    def test_record_failed_request(self, metrics: MetricsCollector) -> None:
        """Recording a failed request increments error count."""
        metrics.record_request("model-a", latency_ms=0.0, tokens=0, success=False)
        health = metrics.get_health()
        assert health.total_errors == 1
        assert health.error_rate == 1.0

    def test_error_rate_calculation(self, metrics: MetricsCollector) -> None:
        """Error rate is errors / total_requests."""
        metrics.record_request("m", latency_ms=10.0, success=True)
        metrics.record_request("m", latency_ms=10.0, success=True)
        metrics.record_request("m", latency_ms=0.0, success=False)
        metrics.record_request("m", latency_ms=10.0, success=True)
        health = metrics.get_health()
        assert health.total_requests == 4
        assert health.total_errors == 1
        assert health.error_rate == 0.25

    def test_latency_percentiles(self, metrics: MetricsCollector) -> None:
        """Latency percentiles are computed correctly."""
        for ms in [10.0, 20.0, 30.0, 40.0, 50.0, 60.0, 70.0, 80.0, 90.0, 100.0]:
            metrics.record_request("m", latency_ms=ms, success=True)
        health = metrics.get_health()
        assert health.latency_p50_ms > 0
        assert health.latency_p90_ms > health.latency_p50_ms
        assert health.latency_p99_ms >= health.latency_p90_ms

    def test_queue_depth(self, metrics: MetricsCollector) -> None:
        """Queue depth is tracked via set_queue_depth."""
        metrics.set_queue_depth(5)
        health = metrics.get_health()
        assert health.queue_depth == 5

    def test_model_metrics(self, metrics: MetricsCollector) -> None:
        """Per-model metrics are isolated."""
        metrics.record_request("model-a", latency_ms=10.0, success=True)
        metrics.record_request("model-a", latency_ms=20.0, success=True)
        metrics.record_request("model-b", latency_ms=100.0, success=False)

        a_metrics = metrics.get_model_metrics("model-a")
        assert a_metrics["total_requests"] == 2
        assert a_metrics["error_rate"] == 0.0
        assert a_metrics["avg_latency_ms"] == 15.0

        b_metrics = metrics.get_model_metrics("model-b")
        assert b_metrics["total_requests"] == 1
        assert b_metrics["error_rate"] == 1.0

    def test_model_metrics_empty(self, metrics: MetricsCollector) -> None:
        """Model metrics for unknown model returns zeros."""
        result = metrics.get_model_metrics("nonexistent")
        assert result["total_requests"] == 0

    def test_prometheus_exposition(self, metrics: MetricsCollector) -> None:
        """Prometheus output contains expected metric names."""
        metrics.record_request("m", latency_ms=50.0, tokens=20, success=True)
        output = metrics.prometheus_exposition()
        assert "edgeinfer_requests_total" in output
        assert "edgeinfer_errors_total" in output
        assert "edgeinfer_latency_p50_ms" in output
        assert "edgeinfer_tokens_total" in output
        assert "# HELP" in output
        assert "# TYPE" in output

    def test_reset(self, metrics: MetricsCollector) -> None:
        """Reset clears all collected data."""
        metrics.record_request("m", latency_ms=50.0, tokens=20, success=True)
        metrics.reset()
        health = metrics.get_health()
        assert health.total_requests == 0
        assert health.tokens_generated == 0

    def test_throughput_positive(self, metrics: MetricsCollector) -> None:
        """Throughput is positive after requests."""
        for _ in range(10):
            metrics.record_request("m", latency_ms=5.0, success=True)
        health = metrics.get_health()
        assert health.throughput_rps > 0.0

    def test_uptime_tracked(self, metrics: MetricsCollector) -> None:
        """Uptime increases over time."""
        health = metrics.get_health()
        assert health.uptime_seconds >= 0.0
