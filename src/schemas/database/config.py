from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class PostgreSQLSettings(BaseSettings):
    """PostgreSQL connection settings, filled in by make_database() from the main Settings."""

    model_config = SettingsConfigDict(env_prefix="POSTGRES_")

    database_url: str = Field(..., description="PostgreSQL database URL")
    echo_sql: bool = Field(default=False, description="Enable SQL query logging")
    pool_size: int = Field(default=20, description="Database connection pool size")
    max_overflow: int = Field(default=0, description="Maximum pool overflow")
