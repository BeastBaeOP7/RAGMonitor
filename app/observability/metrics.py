from contextlib import contextmanager
from time import perf_counter
from typing import Iterator
from app.models.telemetry import CostMetrics

from app.models.telemetry import (
    LatencyMetrics,
    RequestTelemetry,
    Stage,
    StageTelemetry,
)


@contextmanager
def measure_latency() -> Iterator[dict[str, float]]:
    """
    Measure the execution time of a block in milliseconds.

    The measured latency is returned through the yielded dictionary.
    """

    start = perf_counter()

    result: dict[str, float] = {}

    try:
        yield result
    finally:
        end = perf_counter()
        result["latency_ms"] = (end - start) * 1000


def record_stage_latency(
    telemetry: RequestTelemetry,
    stage: Stage,
    latency_ms: float,
) -> None:
    """Record latency for a pipeline stage."""

    telemetry.stages.append(
        StageTelemetry(
            stage=stage,
            latency=LatencyMetrics(
                latency_ms=latency_ms,
            ),
        )
    )

from app.models.telemetry import TokenUsage


def create_token_usage(
    input_tokens: int = 0,
    output_tokens: int = 0,
) -> TokenUsage:
    """Create a token usage record."""

    return TokenUsage(
        input_tokens=input_tokens,
        output_tokens=output_tokens,
        total_tokens=input_tokens + output_tokens,
    )

def add_token_usage(
    telemetry: RequestTelemetry,
    usage: TokenUsage,
) -> None:
    """Add token usage to request-level totals."""

    telemetry.total_tokens.input_tokens += usage.input_tokens
    telemetry.total_tokens.output_tokens += usage.output_tokens
    telemetry.total_tokens.total_tokens += usage.total_tokens
def add_cost(
    telemetry: RequestTelemetry,
    cost: CostMetrics,
) -> None:
    """Add cost to request-level totals."""

    telemetry.total_cost.input_cost += cost.input_cost
    telemetry.total_cost.output_cost += cost.output_cost
    telemetry.total_cost.embedding_cost += cost.embedding_cost
    telemetry.total_cost.total_cost += cost.total_cost