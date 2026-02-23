"""Tests for the resource management module."""

from __future__ import annotations

from edgeinfer.models import ModelRegistry
from edgeinfer.resources import ResourceBudget, ResourceManager


class TestResourceManager:
    """Test suite for ResourceManager."""

    def test_load_model_success(
        self, resource_manager: ResourceManager, populated_registry: ModelRegistry
    ) -> None:
        """Loading a model within budget succeeds."""
        assert resource_manager.load_model("llama-7b-q4") is True
        model = populated_registry.get("llama-7b-q4")
        assert model is not None
        assert model.loaded is True

    def test_load_model_already_loaded(self, resource_manager: ResourceManager) -> None:
        """Loading an already-loaded model returns True."""
        resource_manager.load_model("llama-7b-q4")
        assert resource_manager.load_model("llama-7b-q4") is True

    def test_load_model_not_found(self, resource_manager: ResourceManager) -> None:
        """Loading a nonexistent model returns False."""
        assert resource_manager.load_model("ghost") is False

    def test_load_exceeds_model_limit(self, populated_registry: ModelRegistry) -> None:
        """Loading beyond max_loaded_models fails."""

        budget = ResourceBudget(max_memory_mb=999999.0, max_loaded_models=1)
        rm = ResourceManager(populated_registry, budget)
        assert rm.load_model("llama-7b-q4") is True
        assert rm.load_model("mistral-7b-q8") is False

    def test_load_exceeds_memory_limit(self, populated_registry: ModelRegistry) -> None:
        """Loading beyond memory budget fails."""
        budget = ResourceBudget(max_memory_mb=1.0, max_loaded_models=10)
        rm = ResourceManager(populated_registry, budget)
        assert rm.load_model("llama-7b-q4") is False

    def test_unload_model(
        self, resource_manager: ResourceManager, populated_registry: ModelRegistry
    ) -> None:
        """Unloading a model frees resources."""
        resource_manager.load_model("llama-7b-q4")
        usage_before = resource_manager.get_usage()
        assert usage_before.loaded_model_count == 1

        assert resource_manager.unload_model("llama-7b-q4") is True
        model = populated_registry.get("llama-7b-q4")
        assert model is not None
        assert model.loaded is False

        usage_after = resource_manager.get_usage()
        assert usage_after.loaded_model_count == 0
        assert usage_after.memory_used_mb < usage_before.memory_used_mb

    def test_unload_nonexistent(self, resource_manager: ResourceManager) -> None:
        """Unloading a nonexistent model returns False."""
        assert resource_manager.unload_model("ghost") is False

    def test_unload_already_unloaded(self, resource_manager: ResourceManager) -> None:
        """Unloading an already-unloaded model returns True."""
        assert resource_manager.unload_model("llama-7b-q4") is True

    def test_get_usage_snapshot(self, resource_manager: ResourceManager) -> None:
        """get_usage returns a valid snapshot."""
        usage = resource_manager.get_usage()
        assert usage.memory_used_mb >= 0.0
        assert usage.loaded_model_count >= 0
        assert usage.queue_depth >= 0

    def test_enqueue_request(self, resource_manager: ResourceManager) -> None:
        """Enqueuing a request returns a QueuedRequest."""
        req = resource_manager.enqueue_request("llama-7b-q4", "test prompt", max_tokens=64)
        assert req is not None
        assert req.model_id == "llama-7b-q4"
        assert req.request_id.startswith("req-")

    def test_enqueue_exceeds_limit(self, populated_registry: ModelRegistry) -> None:
        """Enqueuing beyond max concurrent returns None."""
        budget = ResourceBudget(max_concurrent_requests=2)
        rm = ResourceManager(populated_registry, budget)
        assert rm.enqueue_request("m1", "p1") is not None
        assert rm.enqueue_request("m2", "p2") is not None
        assert rm.enqueue_request("m3", "p3") is None

    def test_dequeue_priority(self, resource_manager: ResourceManager) -> None:
        """Higher priority requests are dequeued first."""
        resource_manager.enqueue_request("m1", "low", priority=1)
        resource_manager.enqueue_request("m2", "high", priority=10)
        resource_manager.enqueue_request("m3", "mid", priority=5)

        first = resource_manager.dequeue_request()
        assert first is not None
        assert first.priority == 10

    def test_dequeue_empty(self, resource_manager: ResourceManager) -> None:
        """Dequeuing from empty queue returns None."""
        assert resource_manager.dequeue_request() is None

    def test_complete_request(self, resource_manager: ResourceManager) -> None:
        """Completing a request decrements active count."""
        resource_manager.enqueue_request("m1", "p1")
        resource_manager.dequeue_request()
        usage = resource_manager.get_usage()
        assert usage.active_requests == 1
        resource_manager.complete_request()
        usage = resource_manager.get_usage()
        assert usage.active_requests == 0

    def test_auto_unload_least_used(self, resource_manager: ResourceManager) -> None:
        """auto_unload removes the oldest loaded model."""
        resource_manager.load_model("llama-7b-q4")
        resource_manager.load_model("mistral-7b-q8")
        unloaded = resource_manager.auto_unload_least_used()
        assert unloaded is not None

    def test_auto_unload_empty(self, resource_manager: ResourceManager) -> None:
        """auto_unload returns None when nothing is loaded."""
        assert resource_manager.auto_unload_least_used() is None
