from pydantic import BaseModel, Field


class DocumentChunk(BaseModel):
    document_id: str
    chunk_id: str
    content: str
    metadata: dict = Field(default_factory=dict)


class RetrievedDocument(BaseModel):
    document_id: str
    content: str
    score: float
    metadata: dict = Field(default_factory=dict)


class RetrievalResult(BaseModel):
    query: str
    documents: list[RetrievedDocument]
    top_k: int
    latency_ms: float = 0.0


class RerankedDocument(RetrievedDocument):
    rerank_score: float


class RerankingResult(BaseModel):
    documents: list[RerankedDocument]
    latency_ms: float = 0.0


class Context(BaseModel):
    chunks: list[RerankedDocument] = Field(default_factory=list)
    total_characters: int = 0
    truncated: bool = False