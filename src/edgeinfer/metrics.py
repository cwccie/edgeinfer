"""Health monitoring: latency percentiles, throughput, error rates, and Prometheus metrics."""

from __future__ import annotations

import math
import threading
import time
from dataclasses import dataclass


@dataclass
class LatencyRecord:
    """A single recorded latency measurement."""

    timestamp: float
    latency_ms: float
    model_id: str
    success: bool = True


@dataclass
class HealthSnapshot:
    """Point-in-time health metrics."""

    total_requests: int
    total_errors: int
    error_rate: float
    throughput_rps: float
    latency_p50_ms: float
    latency_p90_ms: float
    latency_p99_ms: float
    queue_depth: int
    uptime_seconds: float
    tokens_generated: int


class MetricsCollector:
    """Collects and computes inference metrics for health monitoring."""

    def __init__(self) -> None:
        self._records: list[LatencyRecord] = []
        self._lock = threading.Lock()
        self._start_time = time.monotonic()
        self._total_errors: int = 0
        self._total_tokens: int = 0
        self._queue_depth: int = 0

    def record_request(
        self,
        model_id: str,
        latency_ms: float,
        tokens: int = 0,
        success: bool = True,
    ) -> None:
        """Record a completed inference request."""
        with self._lock:
            self._records.append(
                LatencyRecord(
                    timestamp=time.time(),
                    latency_ms=latency_ms,
                    model_id=model_id,
                    success=success,
                )
            )
            self._total_tokens += tokens
            if not success:
                self._total_errors += 1

    def set_queue_depth(self, depth: int) -> None:
        """Update the current queue depth."""
        with self._lock:
            self._queue_depth = depth

    def _percentile(self, values: list[float], pct: float) -> float:
        """Compute a percentile from a sorted list of values."""
        if not values:
            return 0.0
        sorted_vals = sorted(values)
        k = (len(sorted_vals) - 1) * (pct / 100.0)
        f = math.floor(k)
        c = math.ceil(k)
        if f == c:
            return sorted_vals[int(k)]
        return sorted_vals[f] * (c - k) + sorted_vals[c] * (k - f)

    def get_health(self) -> HealthSnapshot:
        """Compute a health snapshot from collected metrics."""
        with self._lock:
            total = len(self._records)
            uptime = time.monotonic() - self._start_time
            latencies = [r.latency_ms for r in self._records]

            if total == 0:
                return HealthSnapshot(
                    total_requests=0,
                    total_errors=0,
                    error_rate=0.0,
                    throughput_rps=0.0,
                    latency_p50_ms=0.0,
                    latency_p90_ms=0.0,
                    latency_p99_ms=0.0,
                    queue_depth=self._queue_depth,
                    uptime_seconds=round(uptime, 2),
                    tokens_generated=self._total_tokens,
                )

            error_rate = self._total_errors / total if total > 0 else 0.0
            throughput = total / uptime if uptime > 0 else 0.0

            return HealthSnapshot(
                total_requests=total,
                total_errors=self._total_errors,
                error_rate=round(error_rate, 4),
                throughput_rps=round(throughput, 2),
                latency_p50_ms=round(self._percentile(latencies, 50), 2),
                latency_p90_ms=round(self._percentile(latencies, 90), 2),
                latency_p99_ms=round(self._percentile(latencies, 99), 2),
                queue_depth=self._queue_depth,
                uptime_seconds=round(uptime, 2),
                tokens_generated=self._total_tokens,
            )

    def get_model_metrics(self, model_id: str) -> dict[str, float]:
        """Get metrics for a specific model."""
        with self._lock:
            model_records = [r for r in self._records if r.model_id == model_id]
            if not model_records:
                return {
                    "total_requests": 0,
                    "error_rate": 0.0,
                    "avg_latency_ms": 0.0,
                    "p99_latency_ms": 0.0,
                }
            latencies = [r.latency_ms for r in model_records]
            errors = sum(1 for r in model_records if not r.success)
            return {
                "total_requests": len(model_records),
                "error_rate": round(errors / len(model_records), 4),
                "avg_latency_ms": round(sum(latencies) / len(latencies), 2),
                "p99_latency_ms": round(self._percentile(latencies, 99), 2),
            }

    def prometheus_exposition(self) -> str:
        """Generate Prometheus text exposition format."""
        health = self.get_health()
        lines = [
            "# HELP edgeinfer_requests_total Total inference requests.",
            "# TYPE edgeinfer_requests_total counter",
            f"edgeinfer_requests_total {health.total_requests}",
            "",
            "# HELP edgeinfer_errors_total Total inference errors.",
            "# TYPE edgeinfer_errors_total counter",
            f"edgeinfer_errors_total {health.total_errors}",
            "",
            "# HELP edgeinfer_error_rate Current error rate.",
            "# TYPE edgeinfer_error_rate gauge",
            f"edgeinfer_error_rate {health.error_rate}",
            "",
            "# HELP edgeinfer_throughput_rps Requests per second.",
            "# TYPE edgeinfer_throughput_rps gauge",
            f"edgeinfer_throughput_rps {health.throughput_rps}",
            "",
            "# HELP edgeinfer_latency_p50_ms 50th percentile latency in ms.",
            "# TYPE edgeinfer_latency_p50_ms gauge",
            f"edgeinfer_latency_p50_ms {health.latency_p50_ms}",
            "",
            "# HELP edgeinfer_latency_p90_ms 90th percentile latency in ms.",
            "# TYPE edgeinfer_latency_p90_ms gauge",
            f"edgeinfer_latency_p90_ms {health.latency_p90_ms}",
            "",
            "# HELP edgeinfer_latency_p99_ms 99th percentile latency in ms.",
            "# TYPE edgeinfer_latency_p99_ms gauge",
            f"edgeinfer_latency_p99_ms {health.latency_p99_ms}",
            "",
            "# HELP edgeinfer_queue_depth Current request queue depth.",
            "# TYPE edgeinfer_queue_depth gauge",
            f"edgeinfer_queue_depth {health.queue_depth}",
            "",
            "# HELP edgeinfer_uptime_seconds Server uptime in seconds.",
            "# TYPE edgeinfer_uptime_seconds gauge",
            f"edgeinfer_uptime_seconds {health.uptime_seconds}",
            "",
            "# HELP edgeinfer_tokens_total Total tokens generated.",
            "# TYPE edgeinfer_tokens_total counter",
            f"edgeinfer_tokens_total {health.tokens_generated}",
            "",
        ]
        return "\n".join(lines)

    def reset(self) -> None:
        """Reset all collected metrics."""
        with self._lock:
            self._records.clear()
            self._total_errors = 0
            self._total_tokens = 0
            self._queue_depth = 0
            self._start_time = time.monotonic()
