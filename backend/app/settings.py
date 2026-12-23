import json
from pathlib import Path
from typing import Annotated
from urllib.parse import quote_plus

from pydantic import Field, field_validator
from pydantic_settings import BaseSettings, NoDecode, SettingsConfigDict

_ROOT_ENV = Path(__file__).resolve().parents[2] / ".env"


class Settings(BaseSettings):
    cors_origins: Annotated[list[str], NoDecode] = ["http://localhost:5173"]

    # Database connection settings (credentials must be supplied via environment/.env)
    database_url: str | None = None
    postgres_host: str = "localhost"
    postgres_port: int = Field(default=5432, ge=1, le=65535)
    postgres_db: str | None = None
    postgres_user: str | None = None
    postgres_password: str | None = None

    # SQLAlchemy pool configuration
    db_pool_size: int = Field(default=5, ge=1, le=100)
    db_max_overflow: int = Field(default=10, ge=0, le=100)
    db_pool_timeout: int = Field(default=30, ge=1, le=300)
    db_connect_timeout: int = Field(default=5, ge=1, le=60)
    db_pool_recycle: int = Field(default=1800, ge=60)
    db_echo: bool = False

    # pgvector / HNSW configuration (512-D default for InsightFace ArcFace buffalo_l)
    embedding_dimension: int = Field(default=512, ge=1, le=4096)
    hnsw_m: int = Field(default=16, ge=4, le=128)
    hnsw_ef_construction: int = Field(default=64, ge=8, le=512)
    hnsw_ef_search: int = Field(default=40, ge=1, le=512)

    model_config = SettingsConfigDict(
        env_file=(".env", str(_ROOT_ENV)),
        extra="ignore",
    )

    @field_validator("cors_origins", mode="before")
    @classmethod
    def parse_cors_origins(cls, value: str | list[str]) -> list[str]:
        """Accept either a JSON list or comma-separated origins in CORS_ORIGINS."""
        if isinstance(value, str):
            stripped = value.strip()
            if stripped.startswith("["):
                return json.loads(stripped)
            return [origin.strip() for origin in stripped.split(",") if origin.strip()]
        return value

    def get_database_url(self) -> str:
        """Return configured SQLAlchemy PostgreSQL URL without embedding hardcoded secrets."""
        if self.database_url:
            return self.database_url
        if self.postgres_user and self.postgres_password and self.postgres_db:
            user = quote_plus(self.postgres_user)
            password = quote_plus(self.postgres_password)
            return (
                f"postgresql+psycopg://{user}:{password}"
                f"@{self.postgres_host}:{self.postgres_port}/{self.postgres_db}"
            )
        raise RuntimeError(
            "Database credentials are not configured. Set DATABASE_URL or "
            "POSTGRES_USER, POSTGRES_PASSWORD, and POSTGRES_DB in your environment/.env."
        )


settings = Settings()
