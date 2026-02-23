"""REST API server: OpenAI-compatible endpoints with Starlette/Uvicorn."""

from __future__ import annotations

import json
import logging
import time

from starlette.applications import Starlette
from starlette.requests import Request
from starlette.responses import JSONResponse, PlainTextResponse
from starlette.routing import Route

from edgeinfer.benchmark import BenchmarkRunner
from edgeinfer.engine import InferenceEngine
from edgeinfer.metrics import MetricsCollector
from edgeinfer.models import ModelRegistry
from edgeinfer.resources import ResourceBudget, ResourceManager

logger = logging.getLogger("edgeinfer.server")


class EdgeInferServer:
    """OpenAI-compatible REST API server for edge inference."""

    def __init__(
        self,
        registry: ModelRegistry,
        engine: InferenceEngine,
        resource_manager: ResourceManager,
        metrics: MetricsCollector,
        benchmark_runner: BenchmarkRunner,
    ) -> None:
        self._registry = registry
        self._engine = engine
        self._resources = resource_manager
        self._metrics = metrics
        self._benchmark = benchmark_runner
        self._app = self._build_app()

    @property
    def app(self) -> Starlette:
        """Return the Starlette ASGI application."""
        return self._app

    def _build_app(self) -> Starlette:
        """Construct the Starlette application with routes."""
        routes = [
            Route("/", self._handle_root, methods=["GET"]),
            Route("/health", self._handle_health, methods=["GET"]),
            Route("/v1/models", self._handle_list_models, methods=["GET"]),
            Route("/v1/models/{model_id:path}", self._handle_get_model, methods=["GET"]),
            Route("/v1/completions", self._handle_completions, methods=["POST"]),
            Route("/v1/chat/completions", self._handle_chat_completions, methods=["POST"]),
            Route("/v1/token/count", self._handle_token_count, methods=["POST"]),
            Route("/metrics", self._handle_metrics, methods=["GET"]),
            Route("/v1/benchmark", self._handle_benchmark, methods=["POST"]),
            Route("/v1/resources", self._handle_resources, methods=["GET"]),
            Route("/v1/models/{model_id:path}/load", self._handle_load_model, methods=["POST"]),
            Route("/v1/models/{model_id:path}/unload", self._handle_unload_model, methods=["POST"]),
        ]
        return Starlette(routes=routes)

    async def _handle_root(self, request: Request) -> JSONResponse:
        """Root endpoint with server info."""
        return JSONResponse(
            {
                "name": "edgeinfer",
                "version": "0.1.0",
                "status": "running",
            }
        )

    async def _handle_health(self, request: Request) -> JSONResponse:
        """Health check endpoint."""
        health = self._metrics.get_health()
        usage = self._resources.get_usage()
        return JSONResponse(
            {
                "status": "healthy",
                "total_requests": health.total_requests,
                "error_rate": health.error_rate,
                "throughput_rps": health.throughput_rps,
                "latency_p50_ms": health.latency_p50_ms,
                "latency_p99_ms": health.latency_p99_ms,
                "queue_depth": usage.queue_depth,
                "memory_used_mb": usage.memory_used_mb,
                "loaded_models": usage.loaded_model_count,
                "uptime_seconds": health.uptime_seconds,
            }
        )

    async def _handle_list_models(self, request: Request) -> JSONResponse:
        """List all registered models (OpenAI-compatible)."""
        models = self._registry.list_models()
        data = []
        for m in models:
            current = m.current
            data.append(
                {
                    "id": m.model_id,
                    "object": "model",
                    "created": int(m.created_at),
                    "owned_by": "edgeinfer",
                    "name": m.name,
                    "format": m.model_format.value,
                    "task": m.task_type.value,
                    "parameters_m": m.parameter_count,
                    "loaded": m.loaded,
                    "active_version": m.active_version,
                    "quantization": current.quantization.value if current else None,
                    "memory_mb": m.estimated_memory_mb,
                    "quality_score": m.quality_factor,
                }
            )
        return JSONResponse({"object": "list", "data": data})

    async def _handle_get_model(self, request: Request) -> JSONResponse:
        """Get a single model by ID."""
        model_id = request.path_params["model_id"]
        model = self._registry.get(model_id)
        if model is None:
            return JSONResponse(
                {"error": {"message": f"Model not found: {model_id}", "type": "not_found"}},
                status_code=404,
            )
        current = model.current
        return JSONResponse(
            {
                "id": model.model_id,
                "object": "model",
                "created": int(model.created_at),
                "owned_by": "edgeinfer",
                "name": model.name,
                "format": model.model_format.value,
                "task": model.task_type.value,
                "parameters_m": model.parameter_count,
                "loaded": model.loaded,
                "active_version": model.active_version,
                "versions": [
                    {
                        "version": v.version,
                        "quantization": v.quantization.value,
                        "size_bytes": v.size_bytes,
                    }
                    for v in model.versions
                ],
                "quantization": current.quantization.value if current else None,
                "memory_mb": model.estimated_memory_mb,
                "quality_score": model.quality_factor,
            }
        )

    async def _handle_completions(self, request: Request) -> JSONResponse:
        """OpenAI-compatible /v1/completions endpoint."""
        try:
            body = await request.json()
        except json.JSONDecodeError:
            return JSONResponse(
                {"error": {"message": "Invalid JSON body", "type": "invalid_request"}},
                status_code=400,
            )

        model_id = body.get("model", "")
        prompt = body.get("prompt", "")
        max_tokens = body.get("max_tokens", 128)
        temperature = body.get("temperature", 0.7)

        if not model_id or not prompt:
            return JSONResponse(
                {"error": {"message": "model and prompt are required", "type": "invalid_request"}},
                status_code=400,
            )

        model = self._registry.get(model_id)
        if model is None:
            return JSONResponse(
                {"error": {"message": f"Model not found: {model_id}", "type": "not_found"}},
                status_code=404,
            )
        if not model.loaded:
            return JSONResponse(
                {"error": {"message": f"Model not loaded: {model_id}", "type": "model_not_loaded"}},
                status_code=503,
            )

        try:
            result = self._engine.infer(
                model_id=model_id,
                prompt=prompt,
                max_tokens=max_tokens,
                temperature=temperature,
            )
            self._metrics.record_request(
                model_id=model_id,
                latency_ms=result.latency_ms,
                tokens=result.tokens_generated,
                success=True,
            )
        except Exception as exc:
            self._metrics.record_request(
                model_id=model_id,
                latency_ms=0.0,
                success=False,
            )
            return JSONResponse(
                {"error": {"message": str(exc), "type": "inference_error"}},
                status_code=500,
            )

        return JSONResponse(
            {
                "id": f"cmpl-{int(time.time() * 1000)}",
                "object": "text_completion",
                "created": int(time.time()),
                "model": model_id,
                "choices": [
                    {
                        "text": result.text,
                        "index": 0,
                        "finish_reason": result.finish_reason,
                    }
                ],
                "usage": {
                    "prompt_tokens": result.prompt_tokens,
                    "completion_tokens": result.tokens_generated,
                    "total_tokens": result.prompt_tokens + result.tokens_generated,
                },
            }
        )

    async def _handle_chat_completions(self, request: Request) -> JSONResponse:
        """OpenAI-compatible /v1/chat/completions endpoint."""
        try:
            body = await request.json()
        except json.JSONDecodeError:
            return JSONResponse(
                {"error": {"message": "Invalid JSON body", "type": "invalid_request"}},
                status_code=400,
            )

        model_id = body.get("model", "")
        messages = body.get("messages", [])
        max_tokens = body.get("max_tokens", 128)
        temperature = body.get("temperature", 0.7)

        if not model_id or not messages:
            return JSONResponse(
                {
                    "error": {
                        "message": "model and messages are required",
                        "type": "invalid_request",
                    }
                },
                status_code=400,
            )

        model = self._registry.get(model_id)
        if model is None:
            return JSONResponse(
                {"error": {"message": f"Model not found: {model_id}", "type": "not_found"}},
                status_code=404,
            )
        if not model.loaded:
            return JSONResponse(
                {"error": {"message": f"Model not loaded: {model_id}", "type": "model_not_loaded"}},
                status_code=503,
            )

        try:
            result = self._engine.infer_chat(
                model_id=model_id,
                messages=messages,
                max_tokens=max_tokens,
                temperature=temperature,
            )
            self._metrics.record_request(
                model_id=model_id,
                latency_ms=result.latency_ms,
                tokens=result.tokens_generated,
                success=True,
            )
        except Exception as exc:
            self._metrics.record_request(
                model_id=model_id,
                latency_ms=0.0,
                success=False,
            )
            return JSONResponse(
                {"error": {"message": str(exc), "type": "inference_error"}},
                status_code=500,
            )

        return JSONResponse(
            {
                "id": f"chatcmpl-{int(time.time() * 1000)}",
                "object": "chat.completion",
                "created": int(time.time()),
                "model": model_id,
                "choices": [
                    {
                        "index": 0,
                        "message": {
                            "role": "assistant",
                            "content": result.text,
                        },
                        "finish_reason": result.finish_reason,
                    }
                ],
                "usage": {
                    "prompt_tokens": result.prompt_tokens,
                    "completion_tokens": result.tokens_generated,
                    "total_tokens": result.prompt_tokens + result.tokens_generated,
                },
            }
        )

    async def _handle_token_count(self, request: Request) -> JSONResponse:
        """Count tokens in provided text."""
        try:
            body = await request.json()
        except json.JSONDecodeError:
            return JSONResponse(
                {"error": {"message": "Invalid JSON body", "type": "invalid_request"}},
                status_code=400,
            )
        text = body.get("text", "")
        count = self._engine.count_tokens(text)
        return JSONResponse({"text_length": len(text), "token_count": count})

    async def _handle_metrics(self, request: Request) -> PlainTextResponse:
        """Prometheus-compatible metrics endpoint."""
        usage = self._resources.get_usage()
        self._metrics.set_queue_depth(usage.queue_depth)
        return PlainTextResponse(
            self._metrics.prometheus_exposition(),
            media_type="text/plain; version=0.0.4; charset=utf-8",
        )

    async def _handle_benchmark(self, request: Request) -> JSONResponse:
        """Run benchmarks on models."""
        try:
            body = await request.json()
        except json.JSONDecodeError:
            body = {}

        model_ids = body.get("model_ids")
        prompts = body.get("prompts")
        max_tokens = body.get("max_tokens", 128)
        iterations = body.get("iterations", 3)

        report = self._benchmark.run(
            model_ids=model_ids,
            prompts=prompts,
            max_tokens=max_tokens,
            iterations=iterations,
        )
        return JSONResponse(
            {
                "total_elapsed_ms": report.total_elapsed_ms,
                "prompts_used": report.prompts_used,
                "benchmarks": [
                    {
                        "model_id": b.model_id,
                        "model_name": b.model_name,
                        "parameter_count": b.parameter_count,
                        "quantization": b.quantization,
                        "memory_mb": b.memory_mb,
                        "quality_score": b.quality_score,
                        "avg_latency_ms": b.avg_latency_ms,
                        "p99_latency_ms": b.p99_latency_ms,
                        "tokens_per_second": b.tokens_per_second,
                    }
                    for b in report.benchmarks
                ],
            }
        )

    async def _handle_resources(self, request: Request) -> JSONResponse:
        """Show resource usage and budget."""
        usage = self._resources.get_usage()
        budget = self._resources.budget
        return JSONResponse(
            {
                "budget": {
                    "max_memory_mb": budget.max_memory_mb,
                    "max_cpu_percent": budget.max_cpu_percent,
                    "max_concurrent_requests": budget.max_concurrent_requests,
                    "max_loaded_models": budget.max_loaded_models,
                },
                "usage": {
                    "memory_used_mb": usage.memory_used_mb,
                    "cpu_percent": usage.cpu_percent,
                    "loaded_model_count": usage.loaded_model_count,
                    "queue_depth": usage.queue_depth,
                    "active_requests": usage.active_requests,
                },
            }
        )

    async def _handle_load_model(self, request: Request) -> JSONResponse:
        """Load a model into memory."""
        model_id = request.path_params["model_id"]
        success = self._resources.load_model(model_id)
        if not success:
            model = self._registry.get(model_id)
            if model is None:
                return JSONResponse(
                    {"error": {"message": f"Model not found: {model_id}"}},
                    status_code=404,
                )
            return JSONResponse(
                {"error": {"message": f"Cannot load model: insufficient resources for {model_id}"}},
                status_code=503,
            )
        return JSONResponse({"model_id": model_id, "loaded": True})

    async def _handle_unload_model(self, request: Request) -> JSONResponse:
        """Unload a model from memory."""
        model_id = request.path_params["model_id"]
        success = self._resources.unload_model(model_id)
        if not success:
            return JSONResponse(
                {"error": {"message": f"Model not found: {model_id}"}},
                status_code=404,
            )
        return JSONResponse({"model_id": model_id, "loaded": False})


def create_server(
    registry: ModelRegistry | None = None,
    budget: ResourceBudget | None = None,
) -> EdgeInferServer:
    """Factory function to create a fully wired server instance."""
    if registry is None:
        registry = ModelRegistry()
    engine = InferenceEngine(registry)
    resource_manager = ResourceManager(registry, budget)
    metrics = MetricsCollector()
    benchmark_runner = BenchmarkRunner(registry, engine)
    return EdgeInferServer(
        registry=registry,
        engine=engine,
        resource_manager=resource_manager,
        metrics=metrics,
        benchmark_runner=benchmark_runner,
    )
