"""SQLite database initialization, WAL management, and typed query helpers."""

from __future__ import annotations

import json
import sqlite3
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Iterator

SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS models (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    slug TEXT UNIQUE NOT NULL,
    openrouter_id TEXT UNIQUE,
    developer TEXT NOT NULL,
    name TEXT NOT NULL,
    canonical_slug TEXT,
    character_id TEXT NOT NULL,
    description TEXT DEFAULT '',
    architecture_json TEXT DEFAULT '{}',
    modalities_json TEXT DEFAULT '[]',
    supported_params_json TEXT DEFAULT '[]',
    context_length INTEGER DEFAULT 0,
    max_output_tokens INTEGER DEFAULT 0,
    input_price_per_m REAL,
    output_price_per_m REAL,
    blended_price_per_m REAL,
    cache_read_price_per_m REAL,
    is_open_weights INTEGER NOT NULL DEFAULT 0,
    is_reasoning INTEGER NOT NULL DEFAULT 0,
    is_free INTEGER NOT NULL DEFAULT 0,
    has_free_variant INTEGER NOT NULL DEFAULT 0,
    params_b REAL,
    active_params_b REAL,
    hf_id TEXT DEFAULT '',
    release_date TEXT,
    created_ts INTEGER,
    eci_score REAL,
    eci_ci_low REAL,
    eci_ci_high REAL,
    overall_score REAL,
    overall_ci_low REAL,
    overall_ci_high REAL,
    overall_se REAL,
    benchmark_count INTEGER NOT NULL DEFAULT 0,
    is_thin INTEGER NOT NULL DEFAULT 1,
    is_reference INTEGER NOT NULL DEFAULT 0,
    efficiency_ratio REAL,
    is_pareto_frontier INTEGER NOT NULL DEFAULT 0,
    epoch_org TEXT DEFAULT '',
    country TEXT DEFAULT '',
    training_compute_flop REAL,
    updated_at TEXT NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_models_dev ON models(developer);
CREATE INDEX IF NOT EXISTS idx_models_score ON models(overall_score DESC);
CREATE INDEX IF NOT EXISTS idx_models_release ON models(release_date DESC);

CREATE TABLE IF NOT EXISTS benchmarks (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    slug TEXT UNIQUE NOT NULL,
    name TEXT NOT NULL,
    category TEXT NOT NULL,
    source_file TEXT DEFAULT '',
    in_eci INTEGER NOT NULL DEFAULT 0,
    scale REAL NOT NULL DEFAULT 1.0,
    random_baseline REAL NOT NULL DEFAULT 0.0,
    score_ceiling REAL NOT NULL DEFAULT 1.0,
    release_date TEXT,
    superseded_by TEXT DEFAULT '',
    difficulty REAL NOT NULL DEFAULT 0.0,
    result_count INTEGER NOT NULL DEFAULT 0,
    weight REAL NOT NULL DEFAULT 1.0
);

CREATE TABLE IF NOT EXISTS benchmark_results (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    model_slug TEXT NOT NULL,
    benchmark_slug TEXT NOT NULL,
    model_version TEXT DEFAULT '',
    raw_score REAL NOT NULL,
    normalized_score REAL NOT NULL,
    stderr REAL,
    source TEXT NOT NULL DEFAULT 'epoch',
    recorded_date TEXT,
    log_url TEXT DEFAULT '',
    UNIQUE(model_slug, benchmark_slug)
);

CREATE INDEX IF NOT EXISTS idx_br_model ON benchmark_results(model_slug);
CREATE INDEX IF NOT EXISTS idx_br_bench ON benchmark_results(benchmark_slug);

CREATE TABLE IF NOT EXISTS category_scores (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    model_slug TEXT NOT NULL,
    category TEXT NOT NULL,
    score REAL NOT NULL,
    ci_low REAL,
    ci_high REAL,
    se REAL,
    rank INTEGER,
    benchmark_count INTEGER NOT NULL DEFAULT 0,
    is_thin INTEGER NOT NULL DEFAULT 1,
    UNIQUE(model_slug, category)
);

CREATE INDEX IF NOT EXISTS idx_cat_scores ON category_scores(category, score DESC);

CREATE TABLE IF NOT EXISTS price_events (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    model_slug TEXT NOT NULL,
    input_price_per_m REAL NOT NULL,
    output_price_per_m REAL NOT NULL,
    recorded_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS news_events (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    external_id TEXT UNIQUE NOT NULL,
    developer TEXT NOT NULL,
    character_id TEXT NOT NULL,
    title TEXT NOT NULL,
    summary TEXT DEFAULT '',
    url TEXT DEFAULT '',
    source TEXT NOT NULL,
    published_at TEXT NOT NULL,
    model_slug TEXT
);

CREATE INDEX IF NOT EXISTS idx_news_published ON news_events(published_at DESC);

CREATE TABLE IF NOT EXISTS sync_runs (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    started_at TEXT NOT NULL,
    finished_at TEXT,
    status TEXT NOT NULL,
    models_ingested INTEGER NOT NULL DEFAULT 0,
    benchmarks_ingested INTEGER NOT NULL DEFAULT 0,
    results_ingested INTEGER NOT NULL DEFAULT 0,
    news_ingested INTEGER NOT NULL DEFAULT 0,
    error_message TEXT DEFAULT ''
);
"""


def get_connection(db_path: Path) -> sqlite3.Connection:
    db_path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(db_path), timeout=30.0, check_same_thread=False)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA journal_mode=WAL;")
    conn.execute("PRAGMA synchronous=NORMAL;")
    conn.execute("PRAGMA foreign_keys=ON;")
    return conn


@contextmanager
def connect(db_path: Path) -> Iterator[sqlite3.Connection]:
    conn = get_connection(db_path)
    try:
        yield conn
        conn.commit()
    except Exception:
        conn.rollback()
        raise
    finally:
        conn.close()


def init_db(db_path: Path) -> None:
    with connect(db_path) as conn:
        conn.executescript(SCHEMA_SQL)


def row_to_model_dict(row: sqlite3.Row | dict[str, Any]) -> dict[str, Any]:
    d = dict(row)
    for key in ("architecture_json", "modalities_json", "supported_params_json"):
        raw = d.get(key)
        target = key[:-5]
        if isinstance(raw, str):
            try:
                d[target] = json.loads(raw)
            except ValueError:
                d[target] = [] if key != "architecture_json" else {}
        else:
            d[target] = raw or ([] if key != "architecture_json" else {})
    d["is_open_weights"] = bool(d.get("is_open_weights"))
    d["is_reasoning"] = bool(d.get("is_reasoning"))
    d["is_free"] = bool(d.get("is_free"))
    d["has_free_variant"] = bool(d.get("has_free_variant"))
    d["is_thin"] = bool(d.get("is_thin"))
    d["is_reference"] = bool(d.get("is_reference"))
    d["is_pareto_frontier"] = bool(d.get("is_pareto_frontier"))
    return d
