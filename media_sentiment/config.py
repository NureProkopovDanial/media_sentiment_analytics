"""Centralised configuration (environment variables with safe defaults). No secrets are stored here."""
from __future__ import annotations

import logging
import os
from dataclasses import dataclass, field
from pathlib import Path


def _env_int(name: str, default: int) -> int:
    try:
        return int(os.environ.get(name, default))
    except ValueError:
        return default


@dataclass(frozen=True)
class Settings:
    data_dir: Path = field(default_factory=lambda: Path(os.environ.get("MSA_DATA_DIR", "./data_store")).resolve())
    random_state: int = field(default_factory=lambda: _env_int("MSA_RANDOM_STATE", 42))
    max_upload_mb: int = field(default_factory=lambda: _env_int("MSA_MAX_UPLOAD_MB", 50))
    max_rows: int = field(default_factory=lambda: _env_int("MSA_MAX_ROWS", 200_000))
    max_text_chars: int = field(default_factory=lambda: _env_int("MSA_MAX_TEXT_CHARS", 5_000))
    # Steam key is read from env / Streamlit secrets only; never persisted.
    steam_api_key_env: str = "STEAM_API_KEY"
    http_timeout_s: int = field(default_factory=lambda: _env_int("MSA_HTTP_TIMEOUT", 15))
    http_max_retries: int = field(default_factory=lambda: _env_int("MSA_HTTP_RETRIES", 3))

    # read-only bundle produced by scripts/run_experiments.py (committed to the repository for the public demo)
    demo_models_dir: Path = field(default_factory=lambda: Path(os.environ.get(
        "MSA_DEMO_MODELS_DIR", Path(__file__).resolve().parents[1] / "demo_models")).resolve())
    results_dir: Path = field(default_factory=lambda: Path(os.environ.get(
        "MSA_RESULTS_DIR", Path(__file__).resolve().parents[1] / "results")).resolve())
    deployment: str = field(default_factory=lambda: os.environ.get("MSA_DEPLOYMENT", "local"))
    max_steam_reviews: int = field(default_factory=lambda: _env_int("MSA_MAX_STEAM_REVIEWS", 2000))

    @property
    def is_cloud(self) -> bool:
        return self.deployment.lower() == "cloud"

    @property
    def db_path(self) -> Path:
        return self.data_dir / "msa.sqlite3"

    @property
    def models_dir(self) -> Path:
        return self.data_dir / "models"

    @property
    def backups_dir(self) -> Path:
        return self.data_dir / "backups"

    def ensure_dirs(self) -> None:
        for d in (self.data_dir, self.models_dir, self.backups_dir):
            d.mkdir(parents=True, exist_ok=True)


def get_settings() -> Settings:
    return Settings()


def get_logger(name: str) -> logging.Logger:
    """Structured-ish logger. Review text is never logged by this package."""
    logger = logging.getLogger(f"msa.{name}")
    if not logging.getLogger("msa").handlers:
        h = logging.StreamHandler()
        h.setFormatter(logging.Formatter("%(asctime)s %(levelname)s %(name)s | %(message)s"))
        root = logging.getLogger("msa")
        root.addHandler(h)
        root.setLevel(os.environ.get("MSA_LOG_LEVEL", "INFO"))
    return logger
