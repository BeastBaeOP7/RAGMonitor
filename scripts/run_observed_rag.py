from pathlib import Path
import sys

# Add project root to Python path
PROJECT_ROOT = Path(__file__).resolve().parents[1]

if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from app.observability.tracing import tracer
from app.rag.ingestion import DocumentIngestionService
from app.rag.pipeline import RAGPipeline
from app.rag.retriever import RetrieverService


def find_demo_pdf() -> Path:
    """Find the single demo RAG PDF."""

    candidates = [
        PROJECT_ROOT / "data" / "documents" / "rag_test.pdf",
        PROJECT_ROOT / "data" / "rag_test.pdf",
        PROJECT_ROOT / "rag_test.pdf",
    ]

    for path in candidates:
        if path.exists():
            return path

    raise FileNotFoundError(
        "Could not find rag_test.pdf. "
        "Expected it in data/documents/rag_test.pdf"
    )


def main() -> None:
    query = "What is retrieval augmented generation?"

    print("=" * 60)
    print("AI MONITORING & OBSERVABILITY")
    print("=" * 60)
    print()
    print(f"Query: {query}")
    print()

    # ---------------------------------------------------------
    # 1. INGEST THE DEMO DOCUMENT
    # ---------------------------------------------------------

    pdf_path = find_demo_pdf()

    print("INDEXING")
    print("-" * 60)
    print(f"Document: {pdf_path.name}")

    ingestion = DocumentIngestionService()
    chunks = ingestion.load_pdf(pdf_path)

    print(f"Chunks created: {len(chunks)}")

    # ---------------------------------------------------------
    # 2. ADD DOCUMENTS TO CHROMA
    # ---------------------------------------------------------

    retriever = RetrieverService()
    retriever.add_documents(chunks)

    print("Document indexed successfully.")
    print()

    # ---------------------------------------------------------
    # 3. RUN THE OBSERVED RAG PIPELINE
    # ---------------------------------------------------------

    pipeline = RAGPipeline(
        retriever=retriever,
    )

    result = pipeline.run(
        query=query,
        top_k=5,
        top_n=3,
    )

    # ---------------------------------------------------------
    # 4. ANSWER
    # ---------------------------------------------------------

    print("ANSWER")
    print("-" * 60)
    print(result.response)
    print()

    # ---------------------------------------------------------
    # 5. FAILURE DETECTION
    # ---------------------------------------------------------

    print("FAILURE DETECTION")
    print("-" * 60)

    if result.failure is None:
        print("Status: No failure detected.")
    else:
        print(f"Failure type: {result.failure.failure_type.value}")
        print(f"Stage: {result.failure.stage.value}")
        print(f"Message: {result.failure.message}")
        print(f"Evidence: {result.failure.evidence}")

    print()

    # ---------------------------------------------------------
    # 6. EVALUATION
    # ---------------------------------------------------------

    print("EVALUATION")
    print("-" * 60)

    if result.evaluation is None:
        print("Evaluation unavailable.")
    else:
        for score in result.evaluation.scores:
            print(f"{score.name}: {score.score:.3f}")
            print(f"  Reason: {score.reason}")

        if result.evaluation.scores:
            overall_score = sum(
                score.score
                for score in result.evaluation.scores
            ) / len(result.evaluation.scores)

            print()
            print(f"Overall score: {overall_score:.3f}")

    print()

    # ---------------------------------------------------------
    # 7. MODEL
    # ---------------------------------------------------------

    print("MODEL")
    print("-" * 60)
    print(result.model)
    print()

    # ---------------------------------------------------------
    # 8. TOKENS
    # ---------------------------------------------------------

    print("TOKENS")
    print("-" * 60)
    print(f"Input:  {result.usage.input_tokens}")
    print(f"Output: {result.usage.output_tokens}")
    print(f"Total:  {result.usage.total_tokens}")
    print()

    # ---------------------------------------------------------
    # 9. COST
    # ---------------------------------------------------------

    print("COST")
    print("-" * 60)
    print(f"Input:  ${result.cost.input_cost:.8f}")
    print(f"Output: ${result.cost.output_cost:.8f}")
    print(f"Total:  ${result.cost.total_cost:.8f}")
    print()

    # ---------------------------------------------------------
    # 10. LATENCY
    # ---------------------------------------------------------

    print("LATENCY")
    print("-" * 60)
    print(f"Generation: {result.latency_ms:.2f} ms")
    print()

    # ---------------------------------------------------------
    # 11. LANGFUSE TRACE
    # ---------------------------------------------------------

    trace_id = result.trace_id

    print("TRACE")
    print("-" * 60)

    if trace_id:
        print(f"Trace ID: {trace_id}")
        print(f"Trace URL: {tracer.get_trace_url(trace_id)}")
    else:
        print("Trace ID unavailable.")

    # Ensure telemetry is exported before the script exits.
    tracer.flush()

    print()
    print("=" * 60)
    print("Done. Open Langfuse and inspect the trace.")
    print("=" * 60)


if __name__ == "__main__":
    main()