from functools import lru_cache
from pathlib import Path
from typing import Literal
import os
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
    chunk_index_suffix: str = "chunks"  # chunk index is named {index_name}-{suffix}



class ChunkingSettings(BaseConfigSettings):
    model_config = SettingsConfigDict(env_prefix="CHUNKING__")

    chunk_size: int = 600  # words per chunk
    overlap_size: int = 100  # words shared by two neighbouring chunks of a long section
    min_chunk_size: int = 100  # shorter sections are joined with the next one
    section_based: bool = True  # False: ignore sections and split the full text


class PDFParserSettings(BaseConfigSettings):
    model_config = SettingsConfigDict(
        env_file=[".env", str(ENV_FILE_PATH)],
        env_prefix="PDF_PARSER__",
        extra="ignore",
        frozen=True,
        case_sensitive=False,
    )

    max_pages: int = 30
    max_file_size_mb: int = 20
    do_ocr: bool = False
    do_table_structure: bool = True

class RedisSettings(BaseConfigSettings):
    model_config = SettingsConfigDict(
        env_file=[".env", str(ENV_FILE_PATH)],
        env_prefix="REDIS__",
        extra="ignore",
        frozen=True,
        case_sensitive=False,
    )

    host: str = "localhost"
    port: int = 6379
    password: str = ""
    db: int = 0
    decode_responses: bool = True
    # Short: a cache that does not answer quickly is skipped, so a slow Redis cannot make questions slow
    socket_timeout: float = 2.0
    socket_connect_timeout: float = 2.0

    ttl_hours: int = 6  # saved answers expire, so newly indexed papers are used eventually



class LangSmithSettings(BaseConfigSettings):
    # Single underscore on purpose: the LangSmith SDK reads LANGSMITH_* itself.
    model_config = SettingsConfigDict(env_prefix="LANGSMITH_")

    tracing: bool = False  # off by default: free tier is capped at 5k traces/month
    api_key: SecretStr = SecretStr("")
    project: str = "arxiv-paper-curator"
    endpoint: str = "https://api.smith.langchain.com"


class GroqSettings(BaseConfigSettings):
    # Single underscore on purpose: GROQ_API_KEY is the name the Groq SDK uses.
    model_config = SettingsConfigDict(env_prefix="GROQ_")

    api_key: SecretStr = SecretStr("")  # without a key, /ask and /stream are unavailable
    default_model: str = "openai/gpt-oss-120b"
    temperature: float = 0.2  # low: stay close to the retrieved chunks
    max_tokens: int = 2048  # limit for one answer, including the model's reasoning tokens
    timeout_seconds: float = 30.0


class AgentSettings(BaseConfigSettings):
    model_config = SettingsConfigDict(env_prefix="AGENT__")

    # Searches per question, including the first. Without a limit, rewriting and searching again could go on forever
    max_retrieval_attempts: int = Field(2, ge=1)
    # For the small steps (grade the chunks, rewrite the question). The answer uses the model from the request
    fast_model: str = "openai/gpt-oss-20b"


class ArxivSettings(BaseConfigSettings):
    model_config = SettingsConfigDict(env_prefix="ARXIV__")

    base_url: str = "https://export.arxiv.org/api/query"
    pdf_cache_dir: str = "./data/arxiv_pdfs"
    rate_limit_delay: float = 3.0
    timeout_seconds: int = 30
    max_results: int = 15
    search_category: str = "cs.AI"
    download_max_retries: int = 3
    download_retry_delay_base: float = 5.0
    max_concurrent_downloads: int = 5
    max_concurrent_parsing: int = 1

    namespaces: dict = {
        "atom": "http://www.w3.org/2005/Atom",
        "opensearch": "http://a9.com/-/spec/opensearch/1.1/",
        "arxiv": "http://arxiv.org/schemas/atom",
    }

    @field_validator("pdf_cache_dir")

    @classmethod
    def validate_cache_dir(cls,v: str) -> str:
        os.makedirs(v, exist_ok=True)
        return v



class Settings(BaseConfigSettings):
    app_version: str = "0.1.0"
    debug: bool = False
    environment: Literal["development", "staging", "production"] = "development"
    service_name: str = "rag-api"

    postgres_database_url: str = "postgresql+psycopg2://rag_user:dev_password_123@localhost:5432/rag_db"  # required: no default, so a missing value fails at startup
    postgres_echo_sql: bool = False
    postgres_pool_size: int = 20
    postgres_max_overflow: int = 0
    

    jina_api_key: SecretStr = SecretStr("")  # without a key, search works with keywords only

    chunking: ChunkingSettings = Field(default_factory=ChunkingSettings)
    opensearch: OpenSearchSettings = Field(default_factory=OpenSearchSettings)
    redis: RedisSettings = Field(default_factory=RedisSettings)
    langsmith: LangSmithSettings = Field(default_factory=LangSmithSettings)
    groq: GroqSettings = Field(default_factory=GroqSettings)
    agent: AgentSettings = Field(default_factory=AgentSettings)
    arxiv: ArxivSettings = Field(default_factory=ArxivSettings)
    pdf_parser: PDFParserSettings = Field(default_factory=PDFParserSettings)

    @field_validator("postgres_database_url")
    @classmethod
    def validate_database_url(cls, v: str) -> str:
        if not v.startswith(("postgresql://", "postgresql+psycopg2://")):
            raise ValueError("Database URL must start with 'postgresql://' or 'postgresql+psycopg2://'")
        return v





@lru_cache
def get_settings() -> Settings:
    return Settings()