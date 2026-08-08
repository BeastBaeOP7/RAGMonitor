from contextlib import contextmanager
from typing import Any, Iterator

from langfuse import Langfuse
from dotenv import load_dotenv

from app.config.settings import get_settings


load_dotenv()


class TracingManager:
    """Central interface between the application and Langfuse."""

    def __init__(self) -> None:
        settings = get_settings()

        if not settings.langfuse_public_key:
            raise ValueError(
                "LANGFUSE_PUBLIC_KEY is not configured. "
                "Check your .env file."
            )

        if not settings.langfuse_secret_key:
            raise ValueError(
                "LANGFUSE_SECRET_KEY is not configured. "
                "Check your .env file."
            )

        self.client = Langfuse(
            public_key=settings.langfuse_public_key,
            secret_key=settings.langfuse_secret_key,
            base_url=settings.langfuse_base_url,
        )

    @contextmanager
    def trace(
        self,
        name: str,
        *,
        input_data: Any = None,
        metadata: dict[str, Any] | None = None,
        version: str | None = None,
    ) -> Iterator[Any]:
        """Create a root observation representing one application request."""

        with self.client.start_as_current_observation(
            as_type="span",
            name=name,
            input=input_data,
            metadata=metadata,
            version=version,
        ) as trace:
            yield trace

    @contextmanager
    def span(
        self,
        name: str,
        *,
        input_data: Any = None,
        metadata: dict[str, Any] | None = None,
    ) -> Iterator[Any]:
        """Create a child span for a non-LLM operation."""

        with self.client.start_as_current_observation(
            as_type="span",
            name=name,
            input=input_data,
            metadata=metadata,
        ) as span:
            yield span

    @contextmanager
    def generation(
        self,
        name: str,
        *,
        model: str | None = None,
        input_data: Any = None,
        metadata: dict[str, Any] | None = None,
    ) -> Iterator[Any]:
        """Create a generation observation for an LLM operation."""

        with self.client.start_as_current_observation(
            as_type="generation",
            name=name,
            model=model,
            input=input_data,
            metadata=metadata,
        ) as generation:
            yield generation

    def get_current_trace_id(self) -> str | None:
        """Return the active Langfuse trace ID."""

        return self.client.get_current_trace_id()

    def get_trace_url(self, trace_id: str | None = None) -> str:
        """Return a URL for inspecting a trace in Langfuse."""

        return self.client.get_trace_url(trace_id=trace_id)

    def flush(self) -> None:
        """Flush pending telemetry to Langfuse."""

        self.client.flush()

    def shutdown(self) -> None:
        """Shutdown the Langfuse client cleanly."""

        self.client.shutdown()


tracer = TracingManager()