from app.models.telemetry import (
    CostMetrics,
    FailureEvent,
    FailureType,
    RequestTelemetry,
    Stage,
    StageTelemetry,
    TokenUsage,
)
import time

from app.observability.metrics import (
    measure_latency,
    record_stage_latency,
)

def test_token_usage():
    usage = TokenUsage(
        input_tokens=100,
        output_tokens=50,
        total_tokens=150,
    )

    assert usage.total_tokens == 150


def test_cost_metrics():
    cost = CostMetrics(
        input_cost=0.001,
        output_cost=0.002,
        total_cost=0.003,
    )

    assert cost.total_cost == 0.003


def test_failure_event():
    failure = FailureEvent(
        failure_type=FailureType.RETRIEVAL_FAILURE,
        stage=Stage.RETRIEVAL,
        message="No relevant documents found",
    )

    assert failure.stage == Stage.RETRIEVAL


def test_request_telemetry():
    telemetry = RequestTelemetry(
        request_id="req-001",
        trace_id="trace-001",
    )

    telemetry.stages.append(
        StageTelemetry(
            stage=Stage.RETRIEVAL,
        )
    )

    assert telemetry.request_id == "req-001"
    assert len(telemetry.stages) == 1

def test_measure_latency():
    with measure_latency() as metrics:
        time.sleep(0.01)

    assert "latency_ms" in metrics
    assert metrics["latency_ms"] >= 10


def test_record_stage_latency():
    telemetry = RequestTelemetry(
        request_id="req-001",
    )

    record_stage_latency(
        telemetry=telemetry,
        stage=Stage.RETRIEVAL,
        latency_ms=42.5,
    )

    assert len(telemetry.stages) == 1
    assert telemetry.stages[0].stage == Stage.RETRIEVAL
    assert telemetry.stages[0].latency.latency_ms == 42.5