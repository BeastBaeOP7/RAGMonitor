from enum import Enum

from pydantic import BaseModel, Field

from app.models.evaluation import EvaluationScore


class Stage(str, Enum):
    QUERY = "query"
    EMBEDDING = "embedding"
    RETRIEVAL = "retrieval"
    RERANKING = "reranking"
    CONTEXT = "context"
    GENERATION = "generation"
    CITATION = "citation"
    VALIDATION = "validation"


class FailureType(str, Enum):
    RETRIEVAL_FAILURE = "retrieval_failure"
    RERANKING_FAILURE = "reranking_failure"
    CONTEXT_FAILURE = "context_failure"
    LLM_FAILURE = "llm_failure"
    RETRIEVAL = "retrieval"
    RERANKING = "reranking"
    CONTEXT = "context"
    GENERATION = "generation"
    CITATION_FAILURE = "citation_failure"
    VALIDATION_FAILURE = "validation_failure"
    TIMEOUT = "timeout"
    RATE_LIMIT = "rate_limit"
    UNKNOWN = "unknown"


class TokenUsage(BaseModel):
    input_tokens: int = 0
    output_tokens: int = 0
    total_tokens: int = 0


class CostMetrics(BaseModel):
    input_cost: float = 0.0
    output_cost: float = 0.0
    embedding_cost: float = 0.0
    total_cost: float = 0.0
    currency: str = "USD"


class LatencyMetrics(BaseModel):
    latency_ms: float = 0.0


class FailureEvent(BaseModel):
    failure_type: FailureType
    stage: Stage
    message: str
    failed: bool = True
    evidence: dict = Field(default_factory=dict)
    trace_id: str | None = None
    request_id: str | None = None


class StageTelemetry(BaseModel):
    stage: Stage
    latency: LatencyMetrics = Field(default_factory=LatencyMetrics)
    tokens: TokenUsage | None = None
    cost: CostMetrics | None = None
    metadata: dict = Field(default_factory=dict)


class RequestTelemetry(BaseModel):
    request_id: str
    trace_id: str | None = None

    stages: list[StageTelemetry] = Field(default_factory=list)

    total_latency: LatencyMetrics = Field(
        default_factory=LatencyMetrics
    )

    total_tokens: TokenUsage = Field(
        default_factory=TokenUsage
    )

    total_cost: CostMetrics = Field(
        default_factory=CostMetrics
    )

    failures: list[FailureEvent] = Field(
        default_factory=list
    )

    scores: list[EvaluationScore] = Field(
        default_factory=list
    )