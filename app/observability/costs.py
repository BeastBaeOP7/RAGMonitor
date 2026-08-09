from dataclasses import dataclass


@dataclass(frozen=True)
class ModelPricing:
    """Pricing information for one model."""

    input_per_1m_tokens: float
    output_per_1m_tokens: float


MODEL_PRICING: dict[str, ModelPricing] = {
    "gpt-4o-mini": ModelPricing(
        input_per_1m_tokens=0.15,
        output_per_1m_tokens=0.60,
    ),
}


def calculate_llm_cost(
    model: str,
    input_tokens: int,
    output_tokens: int,
) -> tuple[float, float, float]:
    """Calculate input, output, and total LLM cost."""
    pricing = MODEL_PRICING.get(model)
    if pricing is None:
        raise ValueError(f"No pricing configuration found for model: {model}")

    input_cost = (input_tokens / 1_000_000) * pricing.input_per_1m_tokens
    output_cost = (output_tokens / 1_000_000) * pricing.output_per_1m_tokens
    total_cost = input_cost + output_cost
    return input_cost, output_cost, total_cost