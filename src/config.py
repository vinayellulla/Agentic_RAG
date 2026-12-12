from functools import lru_cache
from pathlib import Path
from typing import Literal

from pydantic import Field, SecretStr, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

PROJECT_ROOT = Path(__file__).parent.parent
ENV_FILE_PATH = PROJECT_ROOT / ".env"


class BaseConfigSettings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=str(ENV_FILE_PATH),
        extra="ignore",
        frozen=True,
        env_nested_delimiter="__",
        case_sensitive=False,
    )


class OpenSearchSettings(BaseConfigSettings):
    model_config = SettingsConfigDict(env_prefix="OPENSEARCH__")

    host: str = "http://localhost:9200"
    index_name: str = "arxiv-papers"


class LangSmithSettings(BaseConfigSettings):
    # Single underscore on purpose: the LangSmith SDK reads LANGSMITH_* itself.
    model_config = SettingsConfigDict(env_prefix="LANGSMITH_")

    tracing: bool = False  # off by default: free tier is capped at 5k traces/month
    api_key: SecretStr = SecretStr("")
    project: str = "arxiv-paper-curator"
    endpoint: str = "https://api.smith.langchain.com"


class Settings(BaseConfigSettings):
    app_version: str = "0.1.0"
    debug: bool = False
    environment: Literal["development", "staging", "production"] = "development"
    service_name: str = "rag-api"

    postgres_database_url: str  # required: no default, so a missing value fails at startup
    postgres_echo_sql: bool = False
    postgres_pool_size: int = 5

    opensearch: OpenSearchSettings = Field(default_factory=OpenSearchSettings)
    langsmith: LangSmithSettings = Field(default_factory=LangSmithSettings)

    @field_validator("postgres_database_url")
    @classmethod
    def validate_database_url(cls, v: str) -> str:
        if not v.startswith(("postgresql://", "postgresql+psycopg2://")):
            raise ValueError("Database URL must start with 'postgresql://' or 'postgresql+psycopg2://'")
        return v


@lru_cache
def get_settings() -> Settings:
    return Settings()