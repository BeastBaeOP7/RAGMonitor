from app.config.settings import get_settings
from langfuse import Langfuse


def main() -> None:
    settings = get_settings()

    langfuse = Langfuse(
        public_key=settings.langfuse_public_key,
        secret_key=settings.langfuse_secret_key,
        base_url=settings.langfuse_base_url,
    )

    result = langfuse.auth_check()

    print(f"Langfuse authentication successful: {result}")

    langfuse.shutdown()


if __name__ == "__main__":
    main()