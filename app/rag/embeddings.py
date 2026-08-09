from sentence_transformers import SentenceTransformer

from app.config.settings import get_settings
from app.models.telemetry import Stage
from app.observability.metrics import measure_latency


class EmbeddingService:
    """Generate local embeddings using Sentence Transformers."""

    def __init__(self) -> None:
        settings = get_settings()

        if not settings.embedding_model:
            raise ValueError(
                "EMBEDDING_MODEL is not configured."
            )

        self.model_name = settings.embedding_model
        self.model = SentenceTransformer(self.model_name)

    def embed_text(
        self,
        text: str,
    ) -> tuple[list[float], float]:
        """Generate an embedding and return latency."""

        with measure_latency() as metrics:
            embedding = self.model.encode(
                text,
                normalize_embeddings=True,
            )

        return embedding.tolist(), metrics["latency_ms"]

    def embed_documents(
        self,
        texts: list[str],
    ) -> tuple[list[list[float]], float]:
        """Generate embeddings and return latency."""

        with measure_latency() as metrics:
            embeddings = self.model.encode(
                texts,
                normalize_embeddings=True,
            )

        return embeddings.tolist(), metrics["latency_ms"]