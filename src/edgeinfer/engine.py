"""Inference engine with mock inference, configurable latency/quality, and batch support."""

from __future__ import annotations

import hashlib
import math
import time
from dataclasses import dataclass

from edgeinfer.models import (
    QUANTIZATION_SPEED,
    ModelEntry,
    ModelRegistry,
)


@dataclass
class InferenceResult:
    """Result of a single inference call."""

    model_id: str
    text: str
    tokens_generated: int
    prompt_tokens: int
    latency_ms: float
    quality_score: float
    finish_reason: str = "stop"


@dataclass
class BatchResult:
    """Result of a batch inference call."""

    results: list[InferenceResult]
    total_latency_ms: float
    batch_size: int


def _estimate_token_count(text: str) -> int:
    """Rough token count estimation (words * 1.3)."""
    words = len(text.split())
    return max(1, int(words * 1.3))


def _generate_mock_text(prompt: str, max_tokens: int, quality: float) -> str:
    """Generate deterministic mock text based on prompt hash and quality level."""
    h = hashlib.sha256(prompt.encode()).hexdigest()[:8]
    seed_int = int(h, 16)

    quality_label = "high" if quality > 0.9 else "medium" if quality > 0.75 else "low"
    base_words = [
        "The",
        "analysis",
        "indicates",
        "that",
        "the",
        "requested",
        "operation",
        "has",
        "been",
        "processed",
        "successfully",
        "with",
        "the",
        "following",
        "observations",
        "noted",
        "during",
        "evaluation",
        "of",
        "the",
        "input",
        "parameters",
        "and",
        "contextual",
        "factors",
        "relevant",
        "to",
        "this",
        "inference",
        "task",
        "completion",
        "sequence",
        "identifier",
    ]
    # Rotate words based on seed for variation
    offset = seed_int % len(base_words)
    rotated = base_words[offset:] + base_words[:offset]

    # Build output respecting max_tokens (approx 1 token per 0.75 words)
    target_words = max(3, int(max_tokens * 0.75))
    words: list[str] = []
    for i in range(target_words):
        words.append(rotated[i % len(rotated)])

    result = " ".join(words)
    if quality_label == "low":
        result = result[: int(len(result) * 0.7)]
    return result.strip()


class InferenceEngine:
    """Mock inference engine with configurable latency and quality behavior."""

    def __init__(
        self,
        registry: ModelRegistry,
        base_latency_ms: float = 50.0,
        latency_per_token_ms: float = 5.0,
    ) -> None:
        self._registry = registry
        self._base_latency_ms = base_latency_ms
        self._latency_per_token_ms = latency_per_token_ms
        self._request_count: int = 0
        self._total_tokens: int = 0

    @property
    def request_count(self) -> int:
        """Total inference requests processed."""
        return self._request_count

    @property
    def total_tokens(self) -> int:
        """Total tokens generated across all requests."""
        return self._total_tokens

    def _compute_latency(
        self,
        model: ModelEntry,
        prompt_tokens: int,
        max_tokens: int,
    ) -> float:
        """Compute estimated latency in ms for a request."""
        current = model.current
        if current is None:
            return self._base_latency_ms

        speed_mult = QUANTIZATION_SPEED.get(current.quantization, 1.0)
        # Larger models are slower (log scale)
        size_mult = 1.0 + 0.3 * math.log2(max(1, model.parameter_count / 7))
        token_latency = self._latency_per_token_ms * speed_mult * size_mult * max_tokens
        prompt_overhead = prompt_tokens * 0.1 * speed_mult
        return round(self._base_latency_ms + token_latency + prompt_overhead, 2)

    def infer(
        self,
        model_id: str,
        prompt: str,
        max_tokens: int = 128,
        temperature: float = 0.7,
        simulate_latency: bool = False,
    ) -> InferenceResult:
        """Run mock inference on a single prompt."""
        model = self._registry.get(model_id)
        if model is None:
            raise ValueError(f"Model not found: {model_id}")
        if not model.loaded:
            raise RuntimeError(f"Model not loaded: {model_id}")

        prompt_tokens = _estimate_token_count(prompt)
        quality = model.quality_factor
        latency_ms = self._compute_latency(model, prompt_tokens, max_tokens)

        if simulate_latency:
            time.sleep(latency_ms / 1000.0)

        text = _generate_mock_text(prompt, max_tokens, quality)
        tokens_generated = _estimate_token_count(text)

        self._request_count += 1
        self._total_tokens += tokens_generated

        return InferenceResult(
            model_id=model_id,
            text=text,
            tokens_generated=tokens_generated,
            prompt_tokens=prompt_tokens,
            latency_ms=latency_ms,
            quality_score=quality,
        )

    def infer_chat(
        self,
        model_id: str,
        messages: list[dict[str, str]],
        max_tokens: int = 128,
        temperature: float = 0.7,
        simulate_latency: bool = False,
    ) -> InferenceResult:
        """Run mock chat inference on a message list."""
        combined_prompt = " ".join(msg.get("content", "") for msg in messages if msg.get("content"))
        return self.infer(
            model_id=model_id,
            prompt=combined_prompt,
            max_tokens=max_tokens,
            temperature=temperature,
            simulate_latency=simulate_latency,
        )

    def infer_batch(
        self,
        model_id: str,
        prompts: list[str],
        max_tokens: int = 128,
        temperature: float = 0.7,
    ) -> BatchResult:
        """Run inference on a batch of prompts."""
        start = time.monotonic()
        results: list[InferenceResult] = []
        for prompt in prompts:
            result = self.infer(
                model_id=model_id,
                prompt=prompt,
                max_tokens=max_tokens,
                temperature=temperature,
                simulate_latency=False,
            )
            results.append(result)
        elapsed_ms = (time.monotonic() - start) * 1000.0
        return BatchResult(
            results=results,
            total_latency_ms=round(elapsed_ms, 2),
            batch_size=len(prompts),
        )

    def count_tokens(self, text: str) -> int:
        """Estimate token count for a text string."""
        return _estimate_token_count(text)

    def stream_stub(
        self,
        model_id: str,
        prompt: str,
        max_tokens: int = 128,
    ) -> list[str]:
        """Return a list of token chunks simulating streaming output."""
        result = self.infer(
            model_id=model_id,
            prompt=prompt,
            max_tokens=max_tokens,
            simulate_latency=False,
        )
        words = result.text.split()
        # Chunk into groups of 3 words
        chunks: list[str] = []
        for i in range(0, len(words), 3):
            chunk = " ".join(words[i : i + 3])
            if chunks:
                chunk = " " + chunk
            chunks.append(chunk)
        return chunks
