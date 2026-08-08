from functools import lru_cache

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    # Application
    environment: str = "development"

    # LLM
    openai_api_key: str = ""
    llm_model: str = ""

    # Embeddings
    embedding_model: str = ""

    # Reranker
    reranker_model: str = ""

    # Vector database
    chroma_persist_directory: str = "./data/embeddings"

    # Langfuse
    langfuse_public_key: str = ""
    langfuse_secret_key: str = ""
    langfuse_base_url: str = "https://cloud.langfuse.com"

    # Versioning
    rag_version: str = "0.1.0"
    prompt_version: str = "1"

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        case_sensitive=False,
        extra="ignore",
    )


@lru_cache
def get_settings() -> Settings:
    return Settings()