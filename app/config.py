
from functools import lru_cache

from pydantic import Field, SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Application configuration loaded from environment variables."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        case_sensitive=True,
        extra="ignore",
    )

    # Groq
    GROQ_API_KEY: SecretStr
    GROQ_MODEL: str = "openai/gpt-oss-120b"

    # Gemini embeddings
    GEMINI_API_KEY: SecretStr
    EMBEDDING_MODEL: str = "gemini-embedding-001"
    EMBEDDING_DIMENSIONS: int = Field(default=768, gt=0)

    # Neon PostgreSQL
    DATABASE_URL: SecretStr

    # Application
    APP_ENV: str = "development"


@lru_cache
def get_settings() -> Settings:
    """Return a cached application settings instance."""
    return Settings()


settings = get_settings()
