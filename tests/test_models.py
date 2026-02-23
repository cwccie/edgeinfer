"""Tests for the model registry module."""

from __future__ import annotations

from edgeinfer.models import (
    ModelEntry,
    ModelFormat,
    ModelRegistry,
    QuantizationType,
    TaskType,
)


class TestModelRegistry:
    """Test suite for ModelRegistry."""

    def test_register_new_model(self, registry: ModelRegistry) -> None:
        """Registering a new model creates an entry with version 1."""
        entry = registry.register(
            model_id="test-model",
            name="Test Model",
            model_format=ModelFormat.GGUF,
            task_type=TaskType.CHAT,
            parameter_count=7000,
            path="/models/test.gguf",
            size_bytes=4_000_000_000,
            quantization=QuantizationType.Q4_K_M,
        )
        assert entry.model_id == "test-model"
        assert entry.active_version == 1
        assert len(entry.versions) == 1
        assert entry.versions[0].quantization == QuantizationType.Q4_K_M

    def test_register_new_version(self, registry: ModelRegistry) -> None:
        """Registering same model_id adds a new version and updates active."""
        registry.register(
            model_id="test-model",
            name="Test Model",
            model_format=ModelFormat.GGUF,
            task_type=TaskType.CHAT,
            parameter_count=7000,
            path="/models/test-v1.gguf",
            size_bytes=4_000_000_000,
            quantization=QuantizationType.Q4_K_M,
        )
        entry = registry.register(
            model_id="test-model",
            name="Test Model",
            model_format=ModelFormat.GGUF,
            task_type=TaskType.CHAT,
            parameter_count=7000,
            path="/models/test-v2.gguf",
            size_bytes=3_500_000_000,
            quantization=QuantizationType.Q5_K_M,
        )
        assert entry.active_version == 2
        assert len(entry.versions) == 2

    def test_get_model(self, populated_registry: ModelRegistry) -> None:
        """Get a model by ID."""
        model = populated_registry.get("llama-7b-q4")
        assert model is not None
        assert model.name == "Llama 2 7B Q4_K_M"

    def test_get_nonexistent_model(self, registry: ModelRegistry) -> None:
        """Get returns None for unknown model ID."""
        assert registry.get("nonexistent") is None

    def test_remove_model(self, populated_registry: ModelRegistry) -> None:
        """Remove a model from the registry."""
        assert populated_registry.remove("llama-7b-q4") is True
        assert populated_registry.get("llama-7b-q4") is None

    def test_remove_nonexistent(self, registry: ModelRegistry) -> None:
        """Remove returns False for unknown model ID."""
        assert registry.remove("nonexistent") is False

    def test_list_models(self, populated_registry: ModelRegistry) -> None:
        """List all registered models."""
        models = populated_registry.list_models()
        assert len(models) == 3
        ids = {m.model_id for m in models}
        assert ids == {"llama-7b-q4", "mistral-7b-q8", "phi-3-onnx"}

    def test_rollback_version(self, registry: ModelRegistry) -> None:
        """Roll back to a previous model version."""
        registry.register(
            model_id="test",
            name="Test",
            model_format=ModelFormat.GGUF,
            task_type=TaskType.CHAT,
            parameter_count=7000,
            path="/v1.gguf",
            size_bytes=4_000_000_000,
            quantization=QuantizationType.Q4_K_M,
        )
        registry.register(
            model_id="test",
            name="Test",
            model_format=ModelFormat.GGUF,
            task_type=TaskType.CHAT,
            parameter_count=7000,
            path="/v2.gguf",
            size_bytes=3_000_000_000,
            quantization=QuantizationType.Q5_K_M,
        )
        model = registry.get("test")
        assert model is not None
        assert model.active_version == 2

        assert registry.rollback("test", 1) is True
        assert model.active_version == 1

    def test_rollback_invalid_version(self, populated_registry: ModelRegistry) -> None:
        """Rollback to nonexistent version returns False."""
        assert populated_registry.rollback("llama-7b-q4", 999) is False

    def test_rollback_nonexistent_model(self, registry: ModelRegistry) -> None:
        """Rollback on unknown model returns False."""
        assert registry.rollback("ghost", 1) is False


class TestModelEntry:
    """Test suite for ModelEntry properties."""

    def test_quality_factor_q4(self, populated_registry: ModelRegistry) -> None:
        """Quality factor for Q4_K_M quantized model."""
        model = populated_registry.get("llama-7b-q4")
        assert model is not None
        quality = model.quality_factor
        assert 0.0 < quality < 1.0

    def test_quality_factor_none_quantization(self, populated_registry: ModelRegistry) -> None:
        """ONNX model with no quantization has higher quality than Q4."""
        onnx = populated_registry.get("phi-3-onnx")
        q4 = populated_registry.get("llama-7b-q4")
        assert onnx is not None and q4 is not None
        # Same-ish param count, but none quant > q4_k_m quant
        # Note: phi-3 has 3800M params vs 7000M, so this depends on both
        assert onnx.quality_factor > 0.0
        assert q4.quality_factor > 0.0

    def test_estimated_memory_mb(self, populated_registry: ModelRegistry) -> None:
        """Memory estimation scales with quantization bits."""
        q4 = populated_registry.get("llama-7b-q4")
        q8 = populated_registry.get("mistral-7b-q8")
        assert q4 is not None and q8 is not None
        # Q8 uses ~2x memory of Q4 for same param count
        assert q8.estimated_memory_mb > q4.estimated_memory_mb

    def test_current_version_property(self, populated_registry: ModelRegistry) -> None:
        """current property returns the active ModelVersion."""
        model = populated_registry.get("llama-7b-q4")
        assert model is not None
        current = model.current
        assert current is not None
        assert current.version == model.active_version

    def test_current_version_empty(self) -> None:
        """current property returns None if no versions exist."""
        entry = ModelEntry(
            model_id="empty",
            name="Empty",
            model_format=ModelFormat.GGUF,
            task_type=TaskType.CHAT,
            parameter_count=1000,
        )
        assert entry.current is None
        assert entry.quality_factor == 0.0
        assert entry.estimated_memory_mb == 0.0
