from app.models.retrieval import Context, RerankedDocument


class ContextBuilder:
    """Build the context supplied to the language model."""

    def __init__(self, max_characters: int = 12_000) -> None:
        self.max_characters = max_characters

    def build(self, documents: list[RerankedDocument]) -> Context:
        """Build bounded context from reranked documents."""

        chunks: list[RerankedDocument] = []
        total_characters = 0
        truncated = False

        for document in documents:
            content_length = len(document.content)

            if total_characters + content_length > self.max_characters:
                truncated = True
                break

            chunks.append(document)
            total_characters += content_length

        return Context(
            chunks=chunks,
            total_characters=total_characters,
            truncated=truncated,
        )