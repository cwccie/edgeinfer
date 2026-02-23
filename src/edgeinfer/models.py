"""Model registry for GGUF and ONNX models with metadata, versioning, and rollback."""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from enum import StrEnum


class ModelFormat(StrEnum):
    """Supported model file formats."""

    GGUF = "gguf"
    ONNX = "onnx"


class QuantizationType(StrEnum):
    """Common quantization levels for GGUF models."""

    F32 = "f32"
    F16 = "f16"
    Q8_0 = "q8_0"
    Q6_K = "q6_k"
    Q5_K_M = "q5_k_m"
    Q4_K_M = "q4_k_m"
    Q4_0 = "q4_0"
    Q3_K_M = "q3_k_m"
    Q2_K = "q2_k"
    NONE = "none"


class TaskType(StrEnum):
    """Inference task categories."""

    TEXT_GENERATION = "text-generation"
    CHAT = "chat"
    EMBEDDING = "embedding"
    CLASSIFICATION = "classification"
    SUMMARIZATION = "summarization"


# Approximate quality factor by quantization (1.0 = full precision)
QUANTIZATION_QUALITY: dict[QuantizationType, float] = {
    QuantizationType.F32: 1.0,
    QuantizationType.F16: 0.99,
    QuantizationType.Q8_0: 0.97,
    QuantizationType.Q6_K: 0.94,
    QuantizationType.Q5_K_M: 0.91,
    QuantizationType.Q4_K_M: 0.87,
    QuantizationType.Q4_0: 0.83,
    QuantizationType.Q3_K_M: 0.78,
    QuantizationType.Q2_K: 0.70,
    QuantizationType.NONE: 1.0,
}

# Approximate latency multiplier by quantization (lower = faster)
QUANTIZATION_SPEED: dict[QuantizationType, float] = {
    QuantizationType.F32: 4.0,
    QuantizationType.F16: 2.0,
    QuantizationType.Q8_0: 1.2,
    QuantizationType.Q6_K: 1.0,
    QuantizationType.Q5_K_M: 0.9,
    QuantizationType.Q4_K_M: 0.8,
    QuantizationType.Q4_0: 0.75,
    QuantizationType.Q3_K_M: 0.7,
    QuantizationType.Q2_K: 0.6,
    QuantizationType.NONE: 2.0,
}


@dataclass
class ModelVersion:
    """A specific version of a registered model."""

    version: int
    path: str
    size_bytes: int
    quantization: QuantizationType
    registered_at: float = field(default_factory=time.time)
    metadata: dict[str, str] = field(default_factory=dict)


@dataclass
class ModelEntry:
    """A model entry in the registry with version history."""

    model_id: str
    name: str
    model_format: ModelFormat
    task_type: TaskType
    parameter_count: int  # in millions
    versions: list[ModelVersion] = field(default_factory=list)
    active_version: int = 0
    loaded: bool = False
    created_at: float = field(default_factory=time.time)

    @property
    def current(self) -> ModelVersion | None:
        """Return the active version, or None if no versions exist."""
        for v in self.versions:
            if v.version == self.active_version:
                return v
        return None

    @property
    def quality_factor(self) -> float:
        """Estimated quality based on parameter count and quantization."""
        current = self.current
        if current is None:
            return 0.0
        quant_quality = QUANTIZATION_QUALITY.get(current.quantization, 0.85)
        # Larger models produce higher quality (log scale, normalized to 70B)
        import math

        size_factor = min(1.0, 0.5 + 0.5 * math.log2(max(1, self.parameter_count)) / 16.0)
        return round(quant_quality * size_factor, 4)

    @property
    def estimated_memory_mb(self) -> float:
        """Estimate memory footprint in MB based on params and quantization."""
        current = self.current
        if current is None:
            return 0.0
        # Rough: params_M * bytes_per_param / 1MB
        bits_map: dict[QuantizationType, float] = {
            QuantizationType.F32: 32.0,
            QuantizationType.F16: 16.0,
            QuantizationType.Q8_0: 8.0,
            QuantizationType.Q6_K: 6.0,
            QuantizationType.Q5_K_M: 5.0,
            QuantizationType.Q4_K_M: 4.5,
            QuantizationType.Q4_0: 4.0,
            QuantizationType.Q3_K_M: 3.5,
            QuantizationType.Q2_K: 2.5,
            QuantizationType.NONE: 16.0,
        }
        bits = bits_map.get(current.quantization, 4.5)
        return round(self.parameter_count * bits / 8.0, 1)


class ModelRegistry:
    """Central registry for managing models, versions, and lifecycle."""

    def __init__(self) -> None:
        self._models: dict[str, ModelEntry] = {}

    @property
    def models(self) -> dict[str, ModelEntry]:
        """Read-only access to the model store."""
        return dict(self._models)

    def register(
        self,
        model_id: str,
        name: str,
        model_format: ModelFormat,
        task_type: TaskType,
        parameter_count: int,
        path: str,
        size_bytes: int,
        quantization: QuantizationType = QuantizationType.Q4_K_M,
        metadata: dict[str, str] | None = None,
    ) -> ModelEntry:
        """Register a new model or add a new version to an existing model."""
        if model_id in self._models:
            entry = self._models[model_id]
            next_version = max(v.version for v in entry.versions) + 1 if entry.versions else 1
        else:
            entry = ModelEntry(
                model_id=model_id,
                name=name,
                model_format=model_format,
                task_type=task_type,
                parameter_count=parameter_count,
            )
            self._models[model_id] = entry
            next_version = 1

        version = ModelVersion(
            version=next_version,
            path=path,
            size_bytes=size_bytes,
            quantization=quantization,
            metadata=metadata or {},
        )
        entry.versions.append(version)
        entry.active_version = next_version
        return entry

    def get(self, model_id: str) -> ModelEntry | None:
        """Retrieve a model entry by ID."""
        return self._models.get(model_id)

    def remove(self, model_id: str) -> bool:
        """Remove a model from the registry."""
        if model_id in self._models:
            del self._models[model_id]
            return True
        return False

    def list_models(self) -> list[ModelEntry]:
        """Return all registered models."""
        return list(self._models.values())

    def rollback(self, model_id: str, target_version: int) -> bool:
        """Roll back a model to a previous version."""
        entry = self._models.get(model_id)
        if entry is None:
            return False
        version_ids = [v.version for v in entry.versions]
        if target_version not in version_ids:
            return False
        entry.active_version = target_version
        return True

    def set_loaded(self, model_id: str, loaded: bool) -> bool:
        """Mark a model as loaded or unloaded."""
        entry = self._models.get(model_id)
        if entry is None:
            return False
        entry.loaded = loaded
        return True
