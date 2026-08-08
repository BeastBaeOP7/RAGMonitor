from contextlib import contextmanager
from time import perf_counter
from typing import Iterator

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