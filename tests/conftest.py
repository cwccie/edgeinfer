"""Shared fixtures for edgeinfer tests."""

from __future__ import annotations

import pytest

from edgeinfer.benchmark import BenchmarkRunner
from edgeinfer.engine import InferenceEngine
from edgeinfer.metrics import MetricsCollector
from edgeinfer.models import (
    ModelFormat,
    ModelRegistry,
    QuantizationType,
    TaskType,
)
from edgeinfer.resources import ResourceBudget, ResourceManager


@pytest.fixture()
def registry() -> ModelRegistry:
    """Create a fresh model registry."""
    return ModelRegistry()


@pytest.fixture()
def populated_registry(registry: ModelRegistry) -> ModelRegistry:
    """Create a registry with pre-registered models."""
    registry.register(
        model_id="llama-7b-q4",
        name="Llama 2 7B Q4_K_M",
        model_format=ModelFormat.GGUF,
        task_type=TaskType.CHAT,
        parameter_count=7000,
        path="/models/llama-7b-q4.gguf",
        size_bytes=4_000_000_000,
        quantization=QuantizationType.Q4_K_M,
    )
    registry.register(
        model_id="mistral-7b-q8",
        name="Mistral 7B Q8",
        model_format=ModelFormat.GGUF,
        task_type=TaskType.TEXT_GENERATION,
        parameter_count=7000,
        path="/models/mistral-7b-q8.gguf",
        size_bytes=7_500_000_000,
        quantization=QuantizationType.Q8_0,
    )
    registry.register(
        model_id="phi-3-onnx",
        name="Phi-3 Mini ONNX",
        model_format=ModelFormat.ONNX,
        task_type=TaskType.CHAT,
        parameter_count=3800,
        path="/models/phi-3-mini.onnx",
        size_bytes=7_600_000_000,
        quantization=QuantizationType.NONE,
    )
    return registry


@pytest.fixture()
def engine(populated_registry: ModelRegistry) -> InferenceEngine:
    """Create an inference engine with populated models."""
    return InferenceEngine(populated_registry)


@pytest.fixture()
def resource_manager(populated_registry: ModelRegistry) -> ResourceManager:
    """Create a resource manager with default budget."""
    budget = ResourceBudget(
        max_memory_mb=32768.0,
        max_loaded_models=3,
        max_concurrent_requests=16,
    )
    return ResourceManager(populated_registry, budget)


@pytest.fixture()
def metrics() -> MetricsCollector:
    """Create a fresh metrics collector."""
    return MetricsCollector()


@pytest.fixture()
def benchmark_runner(
    populated_registry: ModelRegistry,
    engine: InferenceEngine,
) -> BenchmarkRunner:
    """Create a benchmark runner."""
    return BenchmarkRunner(populated_registry, engine)
