from pathlib import Path

import chromadb

from app.config.settings import get_settings
from app.models.retrieval import (
    DocumentChunk,
    RetrievedDocument,
    RetrievalResult,
)
from app.observability.metrics import measure_latency
from app.rag.embeddings import EmbeddingService


class RetrieverService:
    """Store and retrieve document chunks using ChromaDB."""

    def __init__(
        self,
        collection_name: str = "rag_documents",
    ) -> None:
        settings = get_settings()

        persist_directory = Path(settings.chroma_persist_directory)
        persist_directory.mkdir(parents=True, exist_ok=True)

        self.client = chromadb.PersistentClient(
            path=str(persist_directory),
        )

        self.collection = self.client.get_or_create_collection(
            name=collection_name,
            metadata={"hnsw:space": "cosine"},
        )

        self.embedding_service = EmbeddingService()

    def add_documents(
        self,
        chunks: list[DocumentChunk],
    ) -> None:
        """Add document chunks and their embeddings to Chroma."""

        if not chunks:
            return

        texts = [chunk.content for chunk in chunks]
        embeddings, _ = self.embedding_service.embed_documents(texts)

        self.collection.upsert(
            ids=[chunk.chunk_id for chunk in chunks],
            embeddings=embeddings,
            documents=texts,
            metadatas=[
                {
                    **chunk.metadata,
                    "document_id": chunk.document_id,
                    "chunk_id": chunk.chunk_id,
                }
                for chunk in chunks
            ],
        )

    def retrieve(
        self,
        query: str,
        top_k: int = 5,
    ) -> RetrievalResult:
        """Retrieve the most relevant documents for a query."""

        with measure_latency() as metrics:
            query_embedding, _ = self.embedding_service.embed_text(query)

            results = self.collection.query(
                query_embeddings=[query_embedding],
                n_results=top_k,
            )

        result_documents = results.get("documents", [[]])[0]
        result_metadatas = results.get("metadatas", [[]])[0]
        result_distances = results.get("distances", [[]])[0]

        documents: list[RetrievedDocument] = []

        for content, metadata, distance in zip(
            result_documents,
            result_metadatas,
            result_distances,
        ):
            metadata = metadata or {}
            similarity_score = 1.0 - float(distance)

            documents.append(
                RetrievedDocument(
                    document_id=metadata.get("document_id", "unknown"),
                    content=content,
                    score=similarity_score,
                    metadata=metadata,
                )
            )

        return RetrievalResult(
            query=query,
            documents=documents,
            top_k=top_k,
            latency_ms=metrics["latency_ms"],
        )