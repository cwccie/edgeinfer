"""CLI interface: serve, models, benchmark, health commands via Click."""

from __future__ import annotations

import json
import logging
import sys

import click

from edgeinfer import __version__


def _setup_logging(verbose: bool) -> None:
    """Configure logging level."""
    level = logging.DEBUG if verbose else logging.INFO
    logging.basicConfig(
        level=level,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
        stream=sys.stderr,
    )


@click.group()
@click.version_option(version=__version__, prog_name="edgeinfer")
@click.option("--verbose", "-v", is_flag=True, help="Enable debug logging.")
@click.pass_context
def main(ctx: click.Context, verbose: bool) -> None:
    """EdgeInfer: On-prem LLM inference server for CPU-only enterprise."""
    ctx.ensure_object(dict)
    ctx.obj["verbose"] = verbose
    _setup_logging(verbose)


@main.command()
@click.option("--host", default="0.0.0.0", help="Bind host address.")
@click.option("--port", default=8080, type=int, help="Bind port.")
@click.option("--max-memory-mb", default=16384.0, type=float, help="Max memory budget in MB.")
@click.option("--max-models", default=4, type=int, help="Max concurrently loaded models.")
@click.option("--max-concurrent", default=32, type=int, help="Max concurrent requests.")
@click.pass_context
def serve(
    ctx: click.Context,
    host: str,
    port: int,
    max_memory_mb: float,
    max_models: int,
    max_concurrent: int,
) -> None:
    """Start the EdgeInfer REST API server."""
    import uvicorn

    from edgeinfer.resources import ResourceBudget
    from edgeinfer.server import create_server

    logger = logging.getLogger("edgeinfer.cli")
    budget = ResourceBudget(
        max_memory_mb=max_memory_mb,
        max_loaded_models=max_models,
        max_concurrent_requests=max_concurrent,
    )
    server = create_server(budget=budget)
    logger.info("Starting EdgeInfer server on %s:%d", host, port)
    logger.info(
        "Budget: memory=%dMB, max_models=%d, max_concurrent=%d",
        int(max_memory_mb),
        max_models,
        max_concurrent,
    )
    uvicorn.run(server.app, host=host, port=port, log_level="info")


@main.command()
@click.option("--format", "output_format", type=click.Choice(["table", "json"]), default="table")
def models(output_format: str) -> None:
    """List registered models (connects to running server)."""
    import httpx

    try:
        resp = httpx.get("http://localhost:8080/v1/models", timeout=5.0)
        data = resp.json()
    except httpx.ConnectError:
        click.echo("Error: cannot connect to EdgeInfer server at localhost:8080", err=True)
        sys.exit(1)

    if output_format == "json":
        click.echo(json.dumps(data, indent=2))
        return

    models_list = data.get("data", [])
    if not models_list:
        click.echo("No models registered.")
        return

    header = f"{'ID':<30} {'Format':>6} {'Params':>7} {'Quant':>7} {'Loaded':>6} {'Mem MB':>8}"
    click.echo(header)
    click.echo("-" * len(header))
    for m in models_list:
        click.echo(
            f"{m['id']:<30} {m['format']:>6} {m['parameters_m']:>6}M "
            f"{m.get('quantization', 'n/a'):>7} {'yes' if m['loaded'] else 'no':>6} "
            f"{m['memory_mb']:>8.1f}"
        )


@main.command()
@click.option("--format", "output_format", type=click.Choice(["table", "json"]), default="table")
@click.option("--max-tokens", default=128, type=int, help="Max tokens per inference.")
@click.option("--iterations", default=3, type=int, help="Iterations per prompt.")
def benchmark(output_format: str, max_tokens: int, iterations: int) -> None:
    """Run benchmarks on loaded models (connects to running server)."""
    import httpx

    try:
        resp = httpx.post(
            "http://localhost:8080/v1/benchmark",
            json={"max_tokens": max_tokens, "iterations": iterations},
            timeout=30.0,
        )
        data = resp.json()
    except httpx.ConnectError:
        click.echo("Error: cannot connect to EdgeInfer server at localhost:8080", err=True)
        sys.exit(1)

    if output_format == "json":
        click.echo(json.dumps(data, indent=2))
        return

    benchmarks = data.get("benchmarks", [])
    if not benchmarks:
        click.echo("No benchmark results (are any models loaded?).")
        return

    click.echo(f"Elapsed: {data['total_elapsed_ms']:.1f}ms | Prompts: {data['prompts_used']}")
    click.echo("")
    header = (
        f"{'Model':<30} {'Quant':>7} {'Mem MB':>8} "
        f"{'Quality':>7} {'Avg ms':>8} {'P99 ms':>8} {'Tok/s':>7}"
    )
    click.echo(header)
    click.echo("-" * len(header))
    for b in sorted(benchmarks, key=lambda x: -x["quality_score"]):
        click.echo(
            f"{b['model_name']:<30} {b['quantization']:>7} {b['memory_mb']:>8.1f} "
            f"{b['quality_score']:>7.4f} {b['avg_latency_ms']:>8.1f} "
            f"{b['p99_latency_ms']:>8.1f} {b['tokens_per_second']:>7.1f}"
        )


@main.command()
@click.option("--format", "output_format", type=click.Choice(["table", "json"]), default="table")
def health(output_format: str) -> None:
    """Show server health metrics (connects to running server)."""
    import httpx

    try:
        resp = httpx.get("http://localhost:8080/health", timeout=5.0)
        data = resp.json()
    except httpx.ConnectError:
        click.echo("Error: cannot connect to EdgeInfer server at localhost:8080", err=True)
        sys.exit(1)

    if output_format == "json":
        click.echo(json.dumps(data, indent=2))
        return

    click.echo("EdgeInfer Health Status")
    click.echo("=" * 40)
    click.echo(f"  Status:         {data['status']}")
    click.echo(f"  Total requests: {data['total_requests']}")
    click.echo(f"  Error rate:     {data['error_rate']:.2%}")
    click.echo(f"  Throughput:     {data['throughput_rps']:.1f} req/s")
    click.echo(f"  Latency P50:    {data['latency_p50_ms']:.1f} ms")
    click.echo(f"  Latency P99:    {data['latency_p99_ms']:.1f} ms")
    click.echo(f"  Queue depth:    {data['queue_depth']}")
    click.echo(f"  Memory used:    {data['memory_used_mb']:.1f} MB")
    click.echo(f"  Loaded models:  {data['loaded_models']}")
    click.echo(f"  Uptime:         {data['uptime_seconds']:.0f}s")


if __name__ == "__main__":
    main()
