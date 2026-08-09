from app.config.settings import get_settings
from app.models.responses import GenerationResult
from app.models.telemetry import CostMetrics, TokenUsage
from app.observability.metrics import measure_latency

from langchain_openai import ChatOpenAI


class GenerationService:
    """Generate answers using GPT-4o-mini."""

    def __init__(self) -> None:
        settings = get_settings()

        self.model_name = "gpt-4o-mini"

        self.llm = ChatOpenAI(
            model=self.model_name,
            temperature=0,
            api_key=settings.openai_api_key,
        )

    def generate(
        self,
        query: str,
        context: str,
    ) -> GenerationResult:
        """Generate an answer from the supplied RAG context."""

        prompt = f"""You are a helpful assistant answering questions
using the provided context.

Rules:
- Answer using only the provided context.
- If the context does not contain enough information, say that you
  do not have enough information to answer.
- Do not invent facts.
- Be concise and accurate.

Context:
{context}

Question:
{query}
"""

        with measure_latency() as metrics:
            response = self.llm.invoke(prompt)

        answer = response.content

        usage_metadata = getattr(
            response,
            "usage_metadata",
            {},
        ) or {}

        input_tokens = int(
            usage_metadata.get("input_tokens", 0)
        )

        output_tokens = int(
            usage_metadata.get("output_tokens", 0)
        )

        total_tokens = int(
            usage_metadata.get(
                "total_tokens",
                input_tokens + output_tokens,
            )
        )

        # GPT-4o-mini pricing.
        # Input: $0.15 / 1M tokens
        # Output: $0.60 / 1M tokens
        input_cost = (
            input_tokens * 0.15 / 1_000_000
        )

        output_cost = (
            output_tokens * 0.60 / 1_000_000
        )

        total_cost = input_cost + output_cost

        return GenerationResult(
            model=self.model_name,
            prompt=prompt,
            response=answer,
            usage=TokenUsage(
                input_tokens=input_tokens,
                output_tokens=output_tokens,
                total_tokens=total_tokens,
            ),
            cost=CostMetrics(
                input_cost=input_cost,
                output_cost=output_cost,
                total_cost=total_cost,
            ),
            latency_ms=metrics["latency_ms"],
        )