from pydantic import BaseModel, Field


class Citation(BaseModel):
    document_id: str
    source: str
    valid: bool = False
    supported: bool = False


class QueryResponse(BaseModel):
    answer: str
    citations: list[Citation] = Field(default_factory=list)
    trace_id: str | None = None