"""Environment and runtime settings for ai-analytics."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

PACKAGE_DIR = Path(__file__).resolve().parent.parent
REPO_ROOT = PACKAGE_DIR.parent
DATA_DIR = PACKAGE_DIR / "data"
WEB_DIR = PACKAGE_DIR / "web"
TEMPLATES_DIR = WEB_DIR / "templates"
STATIC_DIR = WEB_DIR / "static"


def load_dotenv(env_path: Path | None = None) -> None:
    """Load key=value pairs from .env without overriding existing env vars."""
    target = env_path or (REPO_ROOT / ".env")
    if not target.is_file():
        return
    for raw_line in target.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        key = key.strip()
        value = value.strip().strip('"').strip("'")
        if key and key not in os.environ:
            os.environ[key] = value


@dataclass(frozen=True)
class Settings:
    host: str
    port: int
    db_path: Path
    auth_user: str
    auth_hash: str
    session_secret: str
    session_ttl_seconds: int
    cookie_secure: str
    sync_interval_minutes: int
    vram_safety_factor: float
    rasch_min_benchmarks: int
    rasch_anchor_slug: str
    openrouter_url: str
    epoch_zip_url: str

    @property
    def auth_enabled(self) -> bool:
        return bool(self.auth_user and self.auth_hash and self.session_secret)


def get_settings(env_path: Path | None = None) -> Settings:
    load_dotenv(env_path)
    raw_db = os.environ.get("AI_ANALYTICS_DB_PATH", "data/ai_analytics.db")
    db_path = Path(raw_db)
    if not db_path.is_absolute():
        db_path = REPO_ROOT / db_path
    return Settings(
        host=os.environ.get("AI_ANALYTICS_HOST", "127.0.0.1"),
        port=int(os.environ.get("AI_ANALYTICS_PORT", "8020")),
        db_path=db_path,
        auth_user=os.environ.get("AI_ANALYTICS_AUTH_USER", ""),
        auth_hash=os.environ.get("AI_ANALYTICS_AUTH_HASH", ""),
        session_secret=os.environ.get("AI_ANALYTICS_SESSION_SECRET", ""),
        session_ttl_seconds=int(os.environ.get("AI_ANALYTICS_SESSION_TTL", str(14 * 86400))),
        cookie_secure=os.environ.get("AI_ANALYTICS_COOKIE_SECURE", "auto"),
        sync_interval_minutes=int(os.environ.get("AI_ANALYTICS_SYNC_INTERVAL_MINUTES", "30")),
        vram_safety_factor=float(os.environ.get("AI_ANALYTICS_VRAM_SAFETY", "1.2")),
        rasch_min_benchmarks=int(os.environ.get("AI_ANALYTICS_RASCH_MIN_BENCH", "3")),
        rasch_anchor_slug=os.environ.get("AI_ANALYTICS_ANCHOR_SLUG", "claude-sonnet-4-6"),
        openrouter_url=os.environ.get(
            "AI_ANALYTICS_OPENROUTER_URL", "https://openrouter.ai/api/v1/models"
        ),
        epoch_zip_url=os.environ.get(
            "AI_ANALYTICS_EPOCH_ZIP_URL", "https://epoch.ai/data/benchmark_data.zip"
        ),
    )
