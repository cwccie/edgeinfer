"""Benchmarking: compare models on latency, quality, and memory footprint."""

from __future__ import annotations

import time
from dataclasses import dataclass, field

from edgeinfer.engine import InferenceEngine
from edgeinfer.models import ModelRegistry


@dataclass
class ModelBenchmark:
    """Benchmark results for a single model."""

    model_id: str
    model_name: str
    parameter_count: int
    quantization: str
    memory_mb: float
    quality_score: float
    avg_latency_ms: float
    min_latency_ms: float
    max_latency_ms: float
    p50_latency_ms: float
    p99_latency_ms: float
    tokens_per_second: float
    total_tokens: int
    num_requests: int


@dataclass
class BenchmarkReport:
    """Complete benchmark comparison report."""

    benchmarks: list[ModelBenchmark]
    total_elapsed_ms: float
    prompts_used: int
    generated_at: float = field(default_factory=time.time)

    def ranking_by_latency(self) -> list[ModelBenchmark]:
        """Return benchmarks sorted by average latency (fastest first)."""
        return sorted(self.benchmarks, key=lambda b: b.avg_latency_ms)

    def ranking_by_quality(self) -> list[ModelBenchmark]:
        """Return benchmarks sorted by quality score (best first)."""
        return sorted(self.benchmarks, key=lambda b: -b.quality_score)

    def ranking_by_efficiency(self) -> list[ModelBenchmark]:
        """Return benchmarks sorted by quality-per-MB (most efficient first)."""
        return sorted(
            self.benchmarks,
            key=lambda b: -(b.quality_score / max(0.1, b.memory_mb)),
        )

    def to_text(self) -> str:
        """Generate a human-readable benchmark report."""
        lines: list[str] = []
        lines.append("=" * 80)
        lines.append("EdgeInfer Benchmark Report")
        lines.append("=" * 80)
        lines.append(f"Prompts tested: {self.prompts_used}")
        lines.append(f"Total elapsed: {self.total_elapsed_ms:.1f} ms")
        lines.append("")

        # Table header
        header = (
            f"{'Model':<30} {'Params':>7} {'Quant':>7} {'Mem MB':>8} "
            f"{'Quality':>7} {'Avg ms':>8} {'P99 ms':>8} {'Tok/s':>7}"
        )
        lines.append(header)
        lines.append("-" * len(header))

        for b in self.ranking_by_quality():
            lines.append(
                f"{b.model_name:<30} {b.parameter_count:>6}M {b.quantization:>7} "
                f"{b.memory_mb:>8.1f} {b.quality_score:>7.4f} "
                f"{b.avg_latency_ms:>8.1f} {b.p99_latency_ms:>8.1f} "
                f"{b.tokens_per_second:>7.1f}"
            )

        lines.append("")
        lines.append("Ranking by efficiency (quality / memory):")
        for i, b in enumerate(self.ranking_by_efficiency(), 1):
            ratio = b.quality_score / max(0.1, b.memory_mb) * 1000
            lines.append(f"  {i}. {b.model_name} (score/GB: {ratio:.2f})")

        lines.append("=" * 80)
        return "\n".join(lines)


def _percentile(values: list[float], pct: float) -> float:
    """Compute percentile from a list of values."""
    if not values:
        return 0.0
    import math

    sorted_vals = sorted(values)
    k = (len(sorted_vals) - 1) * (pct / 100.0)
    f = math.floor(k)
    c = math.ceil(k)
    if f == c:
        return sorted_vals[int(k)]
    return sorted_vals[f] * (c - k) + sorted_vals[c] * (k - f)


DEFAULT_BENCHMARK_PROMPTS = [
    "Explain the concept of zero-trust networking in enterprise environments.",
    "Write a Python function that implements binary search on a sorted list.",
    "Summarize the key differences between TCP and UDP protocols.",
    "What are the security implications of running LLMs on-premises?",
    "Describe the CAP theorem and its relevance to distributed systems.",
]


class BenchmarkRunner:
    """Runs comparative benchmarks across registered models."""

    def __init__(
        self,
        registry: ModelRegistry,
        engine: InferenceEngine,
    ) -> None:
        self._registry = registry
        self._engine = engine

    def run(
        self,
        model_ids: list[str] | None = None,
        prompts: list[str] | None = None,
        max_tokens: int = 128,
        iterations: int = 3,
    ) -> BenchmarkReport:
        """Run benchmarks on specified models (or all loaded models)."""
        if prompts is None:
            prompts = DEFAULT_BENCHMARK_PROMPTS

        if model_ids is None:
            model_ids = [m.model_id for m in self._registry.list_models() if m.loaded]

        if not model_ids:
            return BenchmarkReport(
                benchmarks=[],
                total_elapsed_ms=0.0,
                prompts_used=0,
            )

        global_start = time.monotonic()
        benchmarks: list[ModelBenchmark] = []

        for model_id in model_ids:
            model = self._registry.get(model_id)
            if model is None or not model.loaded:
                continue

            latencies: list[float] = []
            total_tokens = 0

            for _iteration in range(iterations):
                for prompt in prompts:
                    result = self._engine.infer(
                        model_id=model_id,
                        prompt=prompt,
                        max_tokens=max_tokens,
                        simulate_latency=False,
                    )
                    latencies.append(result.latency_ms)
                    total_tokens += result.tokens_generated

            num_requests = len(latencies)
            total_time_ms = sum(latencies) if latencies else 0.0
            avg_latency = total_time_ms / num_requests if num_requests else 0.0
            tps = (total_tokens / (total_time_ms / 1000.0)) if total_time_ms > 0 else 0.0

            current_version = model.current
            quant_str = current_version.quantization.value if current_version else "unknown"

            benchmarks.append(
                ModelBenchmark(
                    model_id=model_id,
                    model_name=model.name,
                    parameter_count=model.parameter_count,
                    quantization=quant_str,
                    memory_mb=model.estimated_memory_mb,
                    quality_score=model.quality_factor,
                    avg_latency_ms=round(avg_latency, 2),
                    min_latency_ms=round(min(latencies), 2) if latencies else 0.0,
                    max_latency_ms=round(max(latencies), 2) if latencies else 0.0,
                    p50_latency_ms=round(_percentile(latencies, 50), 2),
                    p99_latency_ms=round(_percentile(latencies, 99), 2),
                    tokens_per_second=round(tps, 1),
                    total_tokens=total_tokens,
                    num_requests=num_requests,
                )
            )

        global_elapsed = (time.monotonic() - global_start) * 1000.0
        return BenchmarkReport(
            benchmarks=benchmarks,
            total_elapsed_ms=round(global_elapsed, 2),
            prompts_used=len(prompts),
        )
