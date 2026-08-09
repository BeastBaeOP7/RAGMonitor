from typing import Any
from pydantic import BaseModel, Field

class EvaluationScore(BaseModel):
    name: str
    score: float = Field(ge=0.0, le=1.0)
    evaluator: str
    reason: str | None = None
    metadata: dict[str, Any] = Field(default_factory=dict)

class EvaluationResult(BaseModel):
    scores: list[EvaluationScore] = Field(default_factory=list)

    @property
    def overall_score(self) -> float:
        if not self.scores:
            return 0.0
        return sum(s.score for s in self.scores) / len(self.scores)
