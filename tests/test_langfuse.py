from app.observability import tracer


def test_langfuse_trace():
    trace_id = None

    with tracer.trace(
        "test-rag-request",
        input_data={
            "query": "What is retrieval augmented generation?"
        },
        metadata={
            "test": True,
            "component": "observability",
        },
        version="0.1.0",
    ) as trace:

        trace_id = tracer.get_current_trace_id()

        with tracer.span(
            "test-retrieval",
            input_data={
                "query": "What is retrieval augmented generation?"
            },
        ) as retrieval:

            retrieval.update(
                output={
                    "documents_found": 3,
                }
            )

        with tracer.generation(
            "test-generation",
            model="test-model",
            input_data={
                "prompt": "Explain RAG."
            },
        ) as generation:

            generation.update(
                output="RAG combines retrieval with generation."
            )

        trace.update(
            output={
                "answer": "RAG combines retrieval with generation."
            }
        )

    tracer.flush()

    assert trace_id is not None