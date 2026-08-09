from app.models.responses import GenerationResult
from app.models.retrieval import (
    RerankingResult,
    RetrievalResult,
    Context,
)
from app.models.telemetry import (
    FailureEvent,
    FailureType,
    Stage,
)


class FailureDetector:
    """Detect likely root causes of RAG failures."""

    REFUSAL_PHRASES = (
        "i do not have enough information",
        "i don't have enough information",
        "the context does not contain",
        "i cannot answer",
        "i can't answer",
    )

    def detect(
        self,
        retrieval: RetrievalResult,
        reranking: RerankingResult,
        context: Context,
        generation: GenerationResult,
    ) -> FailureEvent | None:

        # 1. Nothing retrieved
        if not retrieval.documents:
            return FailureEvent(
                failure_type=FailureType.RETRIEVAL,
                stage=Stage.RETRIEVAL,
                message="No documents were retrieved.",
                evidence={
                    "documents_retrieved": 0,
                    "top_k": retrieval.top_k,
                },
            )

        # 2. Retrieval worked but reranking produced nothing
        if not reranking.documents:
            return FailureEvent(
                failure_type=FailureType.RERANKING,
                stage=Stage.RERANKING,
                message="Reranker produced no documents.",
                evidence={
                    "documents_retrieved": len(
                        retrieval.documents
                    ),
                    "documents_reranked": 0,
                },
            )

        # 3. No usable context
        if not context.chunks:
            return FailureEvent(
                failure_type=FailureType.CONTEXT,
                stage=Stage.CONTEXT,
                message="No context was available for generation.",
                evidence={
                    "documents_reranked": len(
                        reranking.documents
                    ),
                    "context_chunks": 0,
                },
            )

        # 4. Model explicitly refused because context was insufficient
        answer = generation.response.lower()

        if any(
            phrase in answer
            for phrase in self.REFUSAL_PHRASES
        ):
            return FailureEvent(
                failure_type=FailureType.GENERATION,
                stage=Stage.GENERATION,
                message=(
                    "The model indicated that the supplied "
                    "context was insufficient."
                ),
                evidence={
                    "context_chunks": len(
                        context.chunks
                    ),
                    "response": generation.response,
                },
            )

        return None