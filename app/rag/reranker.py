from sentence_transformers import CrossEncoder

from app.config.settings import get_settings
from app.models.retrieval import RerankedDocument, RerankingResult
from app.observability.metrics import measure_latency


class RerankerService:
    """Rerank retrieved documents using a local Cross-Encoder."""

    def __init__(self) -> None:
        settings = get_settings()

        if not settings.reranker_model:
            raise ValueError(
                "RERANKER_MODEL is not configured."
            )

        self.model_name = settings.reranker_model
        self.model = CrossEncoder(self.model_name)

    def rerank(
        self,
        query: str,
        documents: list,
        top_n: int = 5,
    ) -> RerankingResult:
        """
        Rerank retrieved documents against the query.

        Args:
            query: User's original query.
            documents: RetrievedDocument objects.
            top_n: Number of documents to keep.

        Returns:
            RerankingResult containing the highest-scoring documents.
        """

        if not documents:
            return RerankingResult(
                documents=[],
                latency_ms=0.0,
            )

        pairs = [
            [query, document.content]
            for document in documents
        ]

        with measure_latency() as metrics:
            scores = self.model.predict(pairs)

        scored_documents = [
            (
                document,
                float(score),
            )
            for document, score in zip(documents, scores)
        ]

        scored_documents.sort(
            key=lambda item: item[1],
            reverse=True,
        )

        reranked_documents = [
            RerankedDocument(
                document_id=document.document_id,
                content=document.content,
                score=document.score,
                rerank_score=score,
                metadata=document.metadata,
            )
            for document, score in scored_documents[:top_n]
        ]

        return RerankingResult(
            documents=reranked_documents,
            latency_ms=metrics["latency_ms"],
        )