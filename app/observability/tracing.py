from contextlib import contextmanager
from typing import Any, Iterator

from langfuse import Langfuse

from app.config.settings import get_settings


class LangfuseTracer:
    """Central wrapper around the Langfuse v4 client."""

    def __init__(self) -> None:
        settings = get_settings()

        self.client = Langfuse(
            public_key=settings.langfuse_public_key,
            secret_key=settings.langfuse_secret_key,
            base_url="https://cloud.langfuse.com",
        )

    @contextmanager
    def trace(
        self,
        name: str,
        input_data: Any | None = None,
        metadata: dict[str, Any] | None = None,
        version: str | None = None,
    ) -> Iterator[Any]:
        """Create a root Langfuse observation."""

        with self.client.start_as_current_observation(
            name=name,
            as_type="span",
            input=input_data,
            metadata=metadata,
            version=version,
        ) as observation:
            yield observation

    @contextmanager
    def span(
        self,
        name: str,
        input_data: Any | None = None,
        metadata: dict[str, Any] | None = None,
    ) -> Iterator[Any]:
        """Create a nested span observation."""

        with self.client.start_as_current_observation(
            name=name,
            as_type="span",
            input=input_data,
            metadata=metadata,
        ) as observation:
            yield observation

    @contextmanager
    def generation(
        self,
        name: str,
        model: str,
        input_data: Any | None = None,
        metadata: dict[str, Any] | None = None,
    ) -> Iterator[Any]:
        """Create a nested LLM generation observation."""

        with self.client.start_as_current_observation(
            name=name,
            as_type="generation",
            model=model,
            input=input_data,
            metadata=metadata,
        ) as observation:
            yield observation

    def get_current_trace_id(self) -> str | None:
        """Get the active Langfuse trace ID."""

        return self.client.get_current_trace_id()

    def get_current_observation_id(self) -> str | None:
        """Get the active observation ID."""

        return self.client.get_current_observation_id()

    def get_trace_url(
        self,
        trace_id: str | None = None,
    ) -> str | None:
        """Get the URL for a Langfuse trace."""

        return self.client.get_trace_url(
            trace_id=trace_id,
        )

    def flush(self) -> None:
        """Flush pending Langfuse events."""

        self.client.flush()

    def score(self, name: str, value: float, comment: str | None = None) -> None:
        """Add an evaluation score to the active trace."""
        self.client.score_current_trace(
            name=name,
            value=value,
            comment=comment,
        )

    def shutdown(self) -> None:
        """Shutdown the Langfuse client."""

        self.client.shutdown()


tracer = LangfuseTracer()