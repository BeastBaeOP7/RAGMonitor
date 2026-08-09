from app.models.telemetry import FailureEvent
from pydantic import BaseModel, Field
from app.models.evaluation import EvaluationResult
from app.models.retrieval import Context
from app.models.telemetry import CostMetrics, TokenUsage


class GenerationResult(BaseModel):
    model: str
    prompt: str
    response: str
    usage: TokenUsage = Field(default_factory=TokenUsage)
    cost: CostMetrics = Field(default_factory=CostMetrics)
    latency_ms: float = 0.0
    trace_id: str | None = None
    failure: FailureEvent | None = None
    evaluation: EvaluationResult | None = None


class QueryContext(BaseModel):
    query: str
    retrieved_documents: list[str] = Field(default_factory=list)
    reranked_documents: list[str] = Field(default_factory=list)
    context_chunks: list[str] = Field(default_factory=list)

    failure: FailureEvent | None = None