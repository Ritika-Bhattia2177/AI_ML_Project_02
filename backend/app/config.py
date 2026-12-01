"""Environment-backed API settings with paths anchored to the backend tree."""

from __future__ import annotations

from dataclasses import dataclass, field
import os
from pathlib import Path


BACKEND_DIR = Path(__file__).resolve().parents[1]
PROJECT_ROOT = BACKEND_DIR.parent


def _optional_path(variable: str) -> Path | None:
    value = os.getenv(variable)
    if not value:
        return None
    path = Path(value).expanduser()
    return path if path.is_absolute() else (BACKEND_DIR / path).resolve()


def _database_url() -> str:
    value = os.getenv("FINGUARD_DATABASE_URL")
    if not value:
        db_path = (BACKEND_DIR / "data" / "finguard.sqlite3").resolve()
        return f"sqlite:///{db_path.as_posix()}"
    if value.startswith("sqlite:///") and value != "sqlite:///:memory:":
        path = Path(value.removeprefix("sqlite:///")).expanduser()
        if not path.is_absolute():
            path = (BACKEND_DIR / path).resolve()
        return f"sqlite:///{path.as_posix()}"
    return value


@dataclass(frozen=True)
class Settings:
    backend_dir: Path = BACKEND_DIR
    project_root: Path = PROJECT_ROOT
    database_url: str = field(default_factory=_database_url)
    model_run_dir: Path | None = field(default_factory=lambda: _optional_path("FINGUARD_MODEL_RUN_DIR"))
    risk_config_path: Path | None = field(default_factory=lambda: _optional_path("FINGUARD_RISK_CONFIG"))
    cors_origins: tuple[str, ...] = field(
        default_factory=lambda: tuple(
            origin.strip()
            for origin in os.getenv("FINGUARD_CORS_ORIGINS", "http://localhost:5173").split(",")
            if origin.strip()
        )
    )
    max_upload_bytes: int = field(
        default_factory=lambda: int(os.getenv("FINGUARD_MAX_UPLOAD_BYTES", str(5 * 1024 * 1024)))
    )
    max_batch_records: int = field(
        default_factory=lambda: int(os.getenv("FINGUARD_MAX_BATCH_RECORDS", "250"))
    )

    @classmethod
    def from_env(cls) -> "Settings":
        return cls()
