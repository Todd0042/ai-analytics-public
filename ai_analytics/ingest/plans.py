""" curating/loading curated plans YAML."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import yaml

from ai_analytics.core.config import DATA_DIR


def load_plans(plans_path: Path | None = None) -> list[dict[str, Any]]:
    target = plans_path or (DATA_DIR / "plans.yaml")
    if not target.is_file():
        return []
    payload = yaml.safe_load(target.read_text(encoding="utf-8")) or {}
    plans = payload.get("plans", [])
    return list(plans) if isinstance(plans, list) else []
