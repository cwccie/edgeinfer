"""Resource management: CPU/memory budgets, model loading/unloading, and queue management."""

from __future__ import annotations

import threading
import time
from collections import deque
from dataclasses import dataclass, field

from edgeinfer.models import ModelEntry, ModelRegistry


@dataclass
class ResourceBudget:
    """System resource limits."""

    max_memory_mb: float = 16384.0  # 16 GB default
    max_cpu_percent: float = 80.0
    max_concurrent_requests: int = 32
    max_loaded_models: int = 4


@dataclass
class ResourceUsage:
    """Current resource consumption snapshot."""

    memory_used_mb: float = 0.0
    cpu_percent: float = 0.0
    loaded_model_count: int = 0
    queue_depth: int = 0
    active_requests: int = 0


@dataclass
class QueuedRequest:
    """A request waiting in the inference queue."""

    request_id: str
    model_id: str
    prompt: str
    max_tokens: int
    enqueued_at: float = field(default_factory=time.time)
    priority: int = 0  # higher = more urgent


class ResourceManager:
    """Manages CPU/memory budgets, model lifecycle, and request queuing."""

    def __init__(
        self,
        registry: ModelRegistry,
        budget: ResourceBudget | None = None,
    ) -> None:
        self._registry = registry
        self._budget = budget or ResourceBudget()
        self._memory_used_mb: float = 0.0
        self._active_requests: int = 0
        self._queue: deque[QueuedRequest] = deque()
        self._lock = threading.Lock()
        self._request_counter: int = 0

    @property
    def budget(self) -> ResourceBudget:
        """Current resource budget."""
        return self._budget

    def get_usage(self) -> ResourceUsage:
        """Return current resource usage snapshot."""
        with self._lock:
            loaded = sum(1 for m in self._registry.list_models() if m.loaded)
            return ResourceUsage(
                memory_used_mb=round(self._memory_used_mb, 1),
                cpu_percent=round(
                    min(
                        100.0,
                        (self._active_requests / max(1, self._budget.max_concurrent_requests))
                        * 100.0,
                    ),
                    1,
                ),
                loaded_model_count=loaded,
                queue_depth=len(self._queue),
                active_requests=self._active_requests,
            )

    def can_load_model(self, model: ModelEntry) -> bool:
        """Check if a model can be loaded within budget constraints."""
        with self._lock:
            loaded_count = sum(1 for m in self._registry.list_models() if m.loaded)
            if loaded_count >= self._budget.max_loaded_models:
                return False
            needed = model.estimated_memory_mb
            return self._memory_used_mb + needed <= self._budget.max_memory_mb

    def load_model(self, model_id: str) -> bool:
        """Load a model into memory, respecting budget constraints."""
        model = self._registry.get(model_id)
        if model is None:
            return False
        if model.loaded:
            return True
        if not self.can_load_model(model):
            return False
        with self._lock:
            self._memory_used_mb += model.estimated_memory_mb
        self._registry.set_loaded(model_id, True)
        return True

    def unload_model(self, model_id: str) -> bool:
        """Unload a model, freeing its memory allocation."""
        model = self._registry.get(model_id)
        if model is None:
            return False
        if not model.loaded:
            return True
        with self._lock:
            self._memory_used_mb = max(0.0, self._memory_used_mb - model.estimated_memory_mb)
        self._registry.set_loaded(model_id, False)
        return True

    def enqueue_request(
        self,
        model_id: str,
        prompt: str,
        max_tokens: int = 128,
        priority: int = 0,
    ) -> QueuedRequest | None:
        """Add a request to the queue if within limits."""
        with self._lock:
            total_pending = len(self._queue) + self._active_requests
            if total_pending >= self._budget.max_concurrent_requests:
                return None
            self._request_counter += 1
            req = QueuedRequest(
                request_id=f"req-{self._request_counter:06d}",
                model_id=model_id,
                prompt=prompt,
                max_tokens=max_tokens,
                priority=priority,
            )
            self._queue.append(req)
            return req

    def dequeue_request(self) -> QueuedRequest | None:
        """Pop the highest-priority request from the queue."""
        with self._lock:
            if not self._queue:
                return None
            # Sort by priority descending, then by enqueue time ascending
            items = sorted(
                self._queue,
                key=lambda r: (-r.priority, r.enqueued_at),
            )
            chosen = items[0]
            self._queue.remove(chosen)
            self._active_requests += 1
            return chosen

    def complete_request(self) -> None:
        """Signal that an active request has completed."""
        with self._lock:
            self._active_requests = max(0, self._active_requests - 1)

    def auto_unload_least_used(self) -> str | None:
        """Unload the least recently registered loaded model to free memory."""
        loaded_models = [m for m in self._registry.list_models() if m.loaded]
        if not loaded_models:
            return None
        # Unload oldest by creation time
        oldest = min(loaded_models, key=lambda m: m.created_at)
        self.unload_model(oldest.model_id)
        return oldest.model_id
