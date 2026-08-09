from app.models.evaluation import EvaluationScore, EvaluationResult
from app.models.responses import GenerationResult
from app.models.retrieval import Context, RerankingResult, RetrievalResult

class EvaluationService:
    def __init__(self):
        self.evaluator_name = "heuristic-evaluator"
        self.refusal_phrases = (
            "i do not have enough information",
            "i don't have enough information",
            "the context does not contain",
            "i cannot answer",
            "i can't answer",
        )

    def evaluate(
        self,
        query: str,
        retrieval: RetrievalResult,
        reranking: RerankingResult,
        context: Context,
        generation: GenerationResult,
    ) -> EvaluationResult:
        
        scores = []
        
        # 1. Retrieval relevance
        retrieval_score = 0.0
        if retrieval.documents:
            retrieval_score = min(1.0, max((doc.score for doc in retrieval.documents), default=0.5))
        scores.append(EvaluationScore(
            name="retrieval_relevance",
            score=retrieval_score,
            evaluator=self.evaluator_name,
            reason="Max retrieval score" if retrieval.documents else "Empty retrieval"
        ))
        
        # 2. Context relevance
        context_score = 0.0
        if context.chunks:
            # Fraction of retrieved documents that made it into context
            context_score = min(1.0, len(context.chunks) / max(1, len(retrieval.documents)))
        scores.append(EvaluationScore(
            name="context_relevance",
            score=context_score,
            evaluator=self.evaluator_name,
            reason="Ratio of context chunks" if context.chunks else "Empty context"
        ))
        
        # 3. Answer relevance
        answer_score = 1.0
        ans_lower = generation.response.lower()
        if any(phrase in ans_lower for phrase in self.refusal_phrases):
            answer_score = 0.0
        scores.append(EvaluationScore(
            name="answer_relevance",
            score=answer_score,
            evaluator=self.evaluator_name,
            reason="Refusal detected" if answer_score == 0.0 else "Answer provided"
        ))
        
        # 4. Faithfulness
        faithfulness_score = 0.0 if answer_score == 0.0 else 1.0
        scores.append(EvaluationScore(
            name="faithfulness",
            score=faithfulness_score,
            evaluator=self.evaluator_name,
            reason="Derived from answer relevance"
        ))
        
        return EvaluationResult(scores=scores)
