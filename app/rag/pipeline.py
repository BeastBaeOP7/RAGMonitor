from app.evaluation.failure_detector import FailureDetector
from app.evaluation.evaluator import EvaluationService
from app.models.responses import GenerationResult
from app.models.retrieval import (
    Context,
    RerankingResult,
    RetrievalResult,
)
from app.observability.tracing import tracer
from app.rag.context import ContextBuilder
from app.rag.generator import GenerationService
from app.rag.reranker import RerankerService
from app.rag.retriever import RetrieverService


class RAGPipeline:
    """End-to-end retrieval augmented generation pipeline."""

    def __init__(
        self,
        retriever: RetrieverService | None = None,
        reranker: RerankerService | None = None,
        context_builder: ContextBuilder | None = None,
        generator: GenerationService | None = None,
    ) -> None:

        self.retriever = (
            retriever
            or RetrieverService()
        )

        self.reranker = (
            reranker
            or RerankerService()
        )

        self.context_builder = (
            context_builder
            or ContextBuilder()
        )

        self.generator = (
            generator
            or GenerationService()
        )

        self.failure_detector = FailureDetector()
        self.evaluator = EvaluationService()

    def run(
        self,
        query: str,
        top_k: int = 5,
        top_n: int = 3,
    ) -> GenerationResult:
        """Run the complete retrieval augmented generation pipeline."""

        with tracer.trace(
            "rag-request",
            input_data={
                "query": query,
            },
            metadata={
                "top_k": top_k,
                "top_n": top_n,
            },
            version="0.1.0",
        ) as trace:

            # ---------------------------------------------------------
            # Retrieval
            # ---------------------------------------------------------

            with tracer.span(
                "retrieval",
                input_data={
                    "query": query,
                    "top_k": top_k,
                },
            ) as retrieval_span:

                retrieval_result: RetrievalResult = (
                    self.retriever.retrieve(
                        query=query,
                        top_k=top_k,
                    )
                )

                retrieval_span.update(
                    output={
                        "documents_found": len(
                            retrieval_result.documents
                        ),
                        "documents": [
                            {
                                "document_id": document.document_id,
                                "score": document.score,
                            }
                            for document
                            in retrieval_result.documents
                        ],
                        "latency_ms": (
                            retrieval_result.latency_ms
                        ),
                    }
                )

            # ---------------------------------------------------------
            # Reranking
            # ---------------------------------------------------------

            with tracer.span(
                "reranking",
                input_data={
                    "query": query,
                    "candidate_count": len(
                        retrieval_result.documents
                    ),
                    "top_n": top_n,
                },
            ) as reranking_span:

                reranking_result: RerankingResult = (
                    self.reranker.rerank(
                        query=query,
                        documents=(
                            retrieval_result.documents
                        ),
                        top_n=top_n,
                    )
                )

                reranking_span.update(
                    output={
                        "documents_selected": len(
                            reranking_result.documents
                        ),
                        "documents": [
                            {
                                "document_id": document.document_id,
                                "retrieval_score": document.score,
                                "rerank_score": (
                                    document.rerank_score
                                ),
                            }
                            for document
                            in reranking_result.documents
                        ],
                        "latency_ms": (
                            reranking_result.latency_ms
                        ),
                    }
                )

            # ---------------------------------------------------------
            # Context Building
            # ---------------------------------------------------------

            with tracer.span(
                "context-building",
                input_data={
                    "document_count": len(
                        reranking_result.documents
                    ),
                },
            ) as context_span:

                context: Context = (
                    self.context_builder.build(
                        reranking_result.documents
                    )
                )

                context_text = "\n\n".join(
                    document.content
                    for document
                    in context.chunks
                )

                context_span.update(
                    output={
                        "chunks_used": len(
                            context.chunks
                        ),
                        "total_characters": (
                            context.total_characters
                        ),
                        "truncated": context.truncated,
                    }
                )

            # ---------------------------------------------------------
            # Generation
            # ---------------------------------------------------------

            with tracer.generation(
                "llm-generation",
                model=self.generator.model_name,
                input_data={
                    "query": query,
                    "context": context_text,
                },
            ) as generation_span:

                generation_result = (
                    self.generator.generate(
                        query=query,
                        context=context_text,
                    )
                )

                generation_span.update(
                    output={
                        "response": (
                            generation_result.response
                        ),
                    },
                    usage_details={
                        "prompt_tokens": (
                            generation_result.usage.input_tokens
                        ),
                        "completion_tokens": (
                            generation_result.usage.output_tokens
                        ),
                        "total_tokens": (
                            generation_result.usage.total_tokens
                        ),
                    },
                    cost_details={
                        "input": (
                            generation_result.cost.input_cost
                        ),
                        "output": (
                            generation_result.cost.output_cost
                        ),
                        "total": (
                            generation_result.cost.total_cost
                        ),
                    },
                )

            # ---------------------------------------------------------
            # Failure Detection
            # ---------------------------------------------------------

            failure = self.failure_detector.detect(
                retrieval=retrieval_result,
                reranking=reranking_result,
                context=context,
                generation=generation_result,
            )

            generation_result.failure = failure

            # ---------------------------------------------------------
            # Evaluation
            # ---------------------------------------------------------

            evaluation = self.evaluator.evaluate(
                query=query,
                retrieval=retrieval_result,
                reranking=reranking_result,
                context=context,
                generation=generation_result,
            )
            
            generation_result.evaluation = evaluation
            
            for score in evaluation.scores:
                tracer.score(
                    name=score.name,
                    value=score.score,
                    comment=score.reason,
                )

            # ---------------------------------------------------------
            # Update Root Trace
            # ---------------------------------------------------------

            trace.update(
                output={
                    "answer": generation_result.response,
                    "retrieved_documents": len(
                        retrieval_result.documents
                    ),
                    "reranked_documents": len(
                        reranking_result.documents
                    ),
                    "context_chunks": len(
                        context.chunks
                    ),
                    "latency_ms": (
                        generation_result.latency_ms
                    ),
                    "total_cost": (
                        generation_result.cost.total_cost
                    ),
                    "failure": failure.failed if failure else False,
                    "failure_type": (
                        failure.failure_type.value if failure else None
                    ),
                    "failure_reason": failure.message if failure else None,
                    "overall_score": evaluation.overall_score,
                    "evaluation_scores": {
                        s.name: s.score for s in evaluation.scores
                    },
                }
            )

            generation_result.trace_id = trace.trace_id

            return generation_result