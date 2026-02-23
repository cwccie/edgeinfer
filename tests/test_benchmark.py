"""Tests for the benchmarking module."""

from __future__ import annotations

from edgeinfer.benchmark import BenchmarkRunner, _percentile
from edgeinfer.models import ModelRegistry


class TestPercentile:
    """Test the percentile helper."""

    def test_empty_list(self) -> None:
        """Percentile of empty list returns 0."""
        assert _percentile([], 50) == 0.0

    def test_single_value(self) -> None:
        """Percentile of single value returns that value."""
        assert _percentile([42.0], 99) == 42.0

    def test_median_odd(self) -> None:
        """Median of odd-length list."""
        assert _percentile([1.0, 2.0, 3.0], 50) == 2.0

    def test_p99(self) -> None:
        """P99 is near max for large list."""
        values = [float(i) for i in range(1, 101)]
        p99 = _percentile(values, 99)
        assert 99.0 <= p99 <= 100.0


class TestBenchmarkRunner:
    """Test suite for BenchmarkRunner."""

    def test_run_no_loaded_models(
        self,
        benchmark_runner: BenchmarkRunner,
    ) -> None:
        """Benchmark with no loaded models returns empty report."""
        report = benchmark_runner.run()
        assert len(report.benchmarks) == 0
        assert report.prompts_used == 0

    def test_run_with_loaded_models(
        self,
        benchmark_runner: BenchmarkRunner,
        populated_registry: ModelRegistry,
    ) -> None:
        """Benchmark produces results for loaded models."""
        populated_registry.set_loaded("llama-7b-q4", True)
        populated_registry.set_loaded("mistral-7b-q8", True)

        report = benchmark_runner.run(iterations=1)
        assert len(report.benchmarks) == 2
        assert report.prompts_used > 0
        assert report.total_elapsed_ms > 0

        for b in report.benchmarks:
            assert b.avg_latency_ms > 0
            assert b.quality_score > 0
            assert b.memory_mb > 0
            assert b.tokens_per_second > 0

    def test_run_specific_models(
        self,
        benchmark_runner: BenchmarkRunner,
        populated_registry: ModelRegistry,
    ) -> None:
        """Benchmark only specified model IDs."""
        populated_registry.set_loaded("llama-7b-q4", True)
        populated_registry.set_loaded("mistral-7b-q8", True)

        report = benchmark_runner.run(model_ids=["llama-7b-q4"], iterations=1)
        assert len(report.benchmarks) == 1
        assert report.benchmarks[0].model_id == "llama-7b-q4"

    def test_run_custom_prompts(
        self,
        benchmark_runner: BenchmarkRunner,
        populated_registry: ModelRegistry,
    ) -> None:
        """Benchmark with custom prompts."""
        populated_registry.set_loaded("llama-7b-q4", True)
        prompts = ["Custom prompt one.", "Custom prompt two."]
        report = benchmark_runner.run(prompts=prompts, iterations=1)
        assert report.prompts_used == 2

    def test_report_rankings(
        self,
        benchmark_runner: BenchmarkRunner,
        populated_registry: ModelRegistry,
    ) -> None:
        """Report ranking methods return sorted results."""
        populated_registry.set_loaded("llama-7b-q4", True)
        populated_registry.set_loaded("mistral-7b-q8", True)

        report = benchmark_runner.run(iterations=1)

        by_latency = report.ranking_by_latency()
        assert len(by_latency) == 2
        assert by_latency[0].avg_latency_ms <= by_latency[1].avg_latency_ms

        by_quality = report.ranking_by_quality()
        assert by_quality[0].quality_score >= by_quality[1].quality_score

        by_efficiency = report.ranking_by_efficiency()
        assert len(by_efficiency) == 2

    def test_report_to_text(
        self,
        benchmark_runner: BenchmarkRunner,
        populated_registry: ModelRegistry,
    ) -> None:
        """Text report contains expected sections."""
        populated_registry.set_loaded("llama-7b-q4", True)
        report = benchmark_runner.run(iterations=1)
        text = report.to_text()
        assert "EdgeInfer Benchmark Report" in text
        assert "Ranking by efficiency" in text
