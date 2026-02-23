"""Tests for the inference engine module."""

from __future__ import annotations

import pytest

from edgeinfer.engine import InferenceEngine, _estimate_token_count, _generate_mock_text
from edgeinfer.models import ModelRegistry


class TestTokenEstimation:
    """Test token counting heuristics."""

    def test_single_word(self) -> None:
        """Single word yields at least 1 token."""
        assert _estimate_token_count("hello") >= 1

    def test_sentence(self) -> None:
        """Sentence produces reasonable token estimate."""
        count = _estimate_token_count("The quick brown fox jumps over the lazy dog")
        assert 8 <= count <= 20

    def test_empty_string(self) -> None:
        """Empty string yields at least 1 token (minimum)."""
        assert _estimate_token_count("") >= 1


class TestMockTextGeneration:
    """Test deterministic mock text generation."""

    def test_deterministic(self) -> None:
        """Same prompt produces same output."""
        a = _generate_mock_text("test prompt", 64, 0.9)
        b = _generate_mock_text("test prompt", 64, 0.9)
        assert a == b

    def test_different_prompts(self) -> None:
        """Different prompts produce different output."""
        a = _generate_mock_text("prompt one", 64, 0.9)
        b = _generate_mock_text("prompt two", 64, 0.9)
        assert a != b

    def test_low_quality_shorter(self) -> None:
        """Low quality text is truncated compared to high quality."""
        high = _generate_mock_text("test", 128, 0.95)
        low = _generate_mock_text("test", 128, 0.5)
        assert len(low) < len(high)

    def test_respects_max_tokens(self) -> None:
        """Output length roughly scales with max_tokens."""
        short = _generate_mock_text("test", 16, 0.9)
        long = _generate_mock_text("test", 256, 0.9)
        assert len(long) > len(short)


class TestInferenceEngine:
    """Test suite for InferenceEngine."""

    def test_infer_success(
        self, engine: InferenceEngine, populated_registry: ModelRegistry
    ) -> None:
        """Inference on a loaded model produces a result."""
        populated_registry.set_loaded("llama-7b-q4", True)
        result = engine.infer("llama-7b-q4", "What is AI?", max_tokens=64)
        assert result.model_id == "llama-7b-q4"
        assert result.tokens_generated > 0
        assert result.latency_ms > 0
        assert result.quality_score > 0
        assert result.text != ""

    def test_infer_model_not_found(self, engine: InferenceEngine) -> None:
        """Inference on unknown model raises ValueError."""
        with pytest.raises(ValueError, match="Model not found"):
            engine.infer("nonexistent", "test")

    def test_infer_model_not_loaded(self, engine: InferenceEngine) -> None:
        """Inference on unloaded model raises RuntimeError."""
        with pytest.raises(RuntimeError, match="Model not loaded"):
            engine.infer("llama-7b-q4", "test")

    def test_infer_chat(self, engine: InferenceEngine, populated_registry: ModelRegistry) -> None:
        """Chat inference combines messages into prompt."""
        populated_registry.set_loaded("llama-7b-q4", True)
        messages = [
            {"role": "system", "content": "You are helpful."},
            {"role": "user", "content": "Hello there."},
        ]
        result = engine.infer_chat("llama-7b-q4", messages, max_tokens=64)
        assert result.model_id == "llama-7b-q4"
        assert result.tokens_generated > 0

    def test_infer_batch(self, engine: InferenceEngine, populated_registry: ModelRegistry) -> None:
        """Batch inference processes multiple prompts."""
        populated_registry.set_loaded("mistral-7b-q8", True)
        prompts = ["Prompt one", "Prompt two", "Prompt three"]
        batch = engine.infer_batch("mistral-7b-q8", prompts, max_tokens=32)
        assert batch.batch_size == 3
        assert len(batch.results) == 3
        assert all(r.model_id == "mistral-7b-q8" for r in batch.results)

    def test_request_count_increments(
        self, engine: InferenceEngine, populated_registry: ModelRegistry
    ) -> None:
        """Request counter increments with each inference."""
        populated_registry.set_loaded("llama-7b-q4", True)
        assert engine.request_count == 0
        engine.infer("llama-7b-q4", "test", max_tokens=16)
        assert engine.request_count == 1
        engine.infer("llama-7b-q4", "test2", max_tokens=16)
        assert engine.request_count == 2

    def test_token_count_method(self, engine: InferenceEngine) -> None:
        """count_tokens method returns positive integer."""
        count = engine.count_tokens("Hello world, how are you today?")
        assert count > 0
        assert isinstance(count, int)

    def test_stream_stub(self, engine: InferenceEngine, populated_registry: ModelRegistry) -> None:
        """stream_stub returns a list of text chunks."""
        populated_registry.set_loaded("llama-7b-q4", True)
        chunks = engine.stream_stub("llama-7b-q4", "test prompt", max_tokens=64)
        assert len(chunks) > 0
        # Reconstruct should approximate original
        reconstructed = "".join(chunks)
        assert len(reconstructed) > 0
