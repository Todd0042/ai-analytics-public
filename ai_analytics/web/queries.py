"""Shared read queries powering FastAPI endpoints, HTML views, and CLI commands."""

from __future__ import annotations

import sqlite3
from pathlib import Path
from typing import Any

from ai_analytics.core.guild import GUILD_CHARACTERS, character_for_developer, developer_display_name
from ai_analytics.scoring.analytics import compute_analytics_summary
from ai_analytics.scoring.rasch import CATEGORY_LIST
from ai_analytics.storage.db import connect, init_db, row_to_model_dict


def query_leaderboard(
    db_path: Path,
    category: str = "all",
    developer: str = "all",
    open_only: bool = False,
    reasoning_only: bool = False,
    free_only: bool = False,
    include_thin: bool = False,
    search: str = "",
    max_price: float | None = None,
    min_ctx: int | None = None,
    sort_by: str = "score",
    limit: int = 200,
) -> list[dict[str, Any]]:
    init_db(db_path)
    cat = category if category in CATEGORY_LIST else "all"
    with connect(db_path) as conn:
        rows = conn.execute(
            """
            SELECT m.*,
                   cs.score AS cat_score,
                   cs.ci_low AS cat_ci_low,
                   cs.ci_high AS cat_ci_high,
                   cs.se AS cat_se,
                   cs.rank AS cat_rank,
                   cs.benchmark_count AS cat_benchmark_count,
                   cs.is_thin AS cat_is_thin
            FROM models m
            LEFT JOIN category_scores cs
                   ON cs.model_slug = m.slug AND cs.category = ?
            """,
            (cat,),
        ).fetchall()
        domain_rows = conn.execute(
            "SELECT model_slug, category, score, benchmark_count, is_thin FROM category_scores WHERE category != 'all'"
        ).fetchall()

    domain_map: dict[str, dict[str, dict[str, Any]]] = {}
    for dr in domain_rows:
        domain_map.setdefault(dr["model_slug"], {})[dr["category"]] = {
            "score": round(float(dr["score"]), 0),
            "count": int(dr["benchmark_count"]),
            "is_thin": bool(dr["is_thin"]),
        }

    items: list[dict[str, Any]] = []
    q = (search or "").strip().lower()
    for r in rows:
        d = row_to_model_dict(r)
        score = d.get("cat_score") if cat != "all" else (d.get("cat_score") or d.get("overall_score"))
        if score is None:
            continue
        is_thin = bool(d.get("cat_is_thin")) if d.get("cat_score") is not None else bool(d.get("is_thin"))
        if not include_thin and is_thin:
            continue
        if developer not in ("", "all") and d["developer"] != developer:
            continue
        if open_only and not d["is_open_weights"]:
            continue
        if reasoning_only and not d["is_reasoning"]:
            continue
        if free_only and not (d["is_free"] or d["has_free_variant"]):
            continue
        if max_price is not None and (d.get("blended_price_per_m") is None or d["blended_price_per_m"] > max_price):
            continue
        if min_ctx is not None and (d.get("context_length") or 0) < min_ctx:
            continue
        if q and q not in d["name"].lower() and q not in d["developer"].lower() and q not in d["slug"].lower():
            continue

        char = character_for_developer(d["developer"])
        d["active_score"] = round(float(score), 2)
        d["active_ci_low"] = d.get("cat_ci_low") if d.get("cat_ci_low") is not None else d.get("overall_ci_low")
        d["active_ci_high"] = d.get("cat_ci_high") if d.get("cat_ci_high") is not None else d.get("overall_ci_high")
        d["active_benchmark_count"] = d.get("cat_benchmark_count") or d.get("benchmark_count") or 0
        d["active_is_thin"] = is_thin
        d["character"] = {
            "id": char.id,
            "name": char.name,
            "role": char.role,
            "accent": char.accent,
            "emblem": char.emblem,
            "avatar_sm_url": char.avatar_sm_url,
            "avatar_url": char.avatar_url,
        }
        d["developer_label"] = developer_display_name(d["developer"])
        d["domain_scores"] = domain_map.get(d["slug"], {})
        items.append(d)

    if sort_by == "price_asc":
        items.sort(key=lambda x: (x["blended_price_per_m"] if x["blended_price_per_m"] is not None else 9999.0, -x["active_score"]))
    elif sort_by == "efficiency":
        items.sort(key=lambda x: (-(x.get("efficiency_ratio") or 0.0), -x["active_score"]))
    elif sort_by == "context":
        items.sort(key=lambda x: (-(x.get("context_length") or 0), -x["active_score"]))
    elif sort_by == "newest":
        items.sort(key=lambda x: (str(x.get("release_date") or ""), x["active_score"]), reverse=True)
    else:
        items.sort(key=lambda x: (x["active_is_thin"], -x["active_score"], -x["active_benchmark_count"], x["slug"]))

    for idx, item in enumerate(items, start=1):
        item["display_rank"] = idx
    return items[:limit]


def query_all_models(
    db_path: Path,
    developer: str = "all",
    search: str = "",
    open_only: bool = False,
    free_only: bool = False,
    reasoning_only: bool = False,
    limit: int = 500,
) -> list[dict[str, Any]]:
    init_db(db_path)
    with connect(db_path) as conn:
        rows = conn.execute(
            "SELECT * FROM models ORDER BY COALESCE(overall_score, 0) DESC, COALESCE(context_length, 0) DESC, name ASC"
        ).fetchall()

    q = (search or "").strip().lower()
    out: list[dict[str, Any]] = []
    for r in rows:
        d = row_to_model_dict(r)
        if developer not in ("", "all") and d["developer"] != developer:
            continue
        if open_only and not d["is_open_weights"]:
            continue
        if free_only and not (d["is_free"] or d["has_free_variant"]):
            continue
        if reasoning_only and not d["is_reasoning"]:
            continue
        if q and q not in d["name"].lower() and q not in d["developer"].lower() and q not in d["slug"].lower():
            continue
        char = character_for_developer(d["developer"])
        d["character"] = {
            "id": char.id,
            "name": char.name,
            "role": char.role,
            "accent": char.accent,
            "emblem": char.emblem,
            "avatar_sm_url": char.avatar_sm_url,
            "avatar_url": char.avatar_url,
        }
        d["developer_label"] = developer_display_name(d["developer"])
        out.append(d)
    return out[:limit]


def query_model_detail(db_path: Path, slug: str) -> dict[str, Any] | None:
    init_db(db_path)
    with connect(db_path) as conn:
        row = conn.execute("SELECT * FROM models WHERE slug = ?", (slug,)).fetchone()
        if not row:
            return None
        model = row_to_model_dict(row)
        char = character_for_developer(model["developer"])
        model["character"] = {
            "id": char.id,
            "name": char.name,
            "role": char.role,
            "guild_faction": char.guild_faction,
            "tagline": char.tagline,
            "accent": char.accent,
            "emblem": char.emblem,
            "avatar_url": char.avatar_url,
            "avatar_sm_url": char.avatar_sm_url,
        }
        model["developer_label"] = developer_display_name(model["developer"])

        cat_rows = conn.execute(
            "SELECT * FROM category_scores WHERE model_slug = ? ORDER BY score DESC",
            (slug,),
        ).fetchall()
        model["categories"] = {r["category"]: dict(r) for r in cat_rows}
        model["top_skills"] = [
            dict(r) for r in cat_rows if r["category"] != "all"
        ][:3]
        all_cat = model["categories"].get("all")
        total_ranked = conn.execute(
            "SELECT COUNT(*) FROM category_scores WHERE category = 'all' AND is_thin = 0"
        ).fetchone()[0]
        model["standing_rank"] = all_cat["rank"] if all_cat else None
        model["standing_total"] = total_ranked or 1

        bench_rows = conn.execute(
            """
            SELECT br.*, b.name AS benchmark_name, b.category, b.difficulty, b.in_eci
            FROM benchmark_results br
            JOIN benchmarks b ON b.slug = br.benchmark_slug
            WHERE br.model_slug = ?
            ORDER BY b.in_eci DESC, br.normalized_score DESC
            """,
            (slug,),
        ).fetchall()
        model["benchmarks"] = [dict(r) for r in bench_rows]

        price_rows = conn.execute(
            "SELECT * FROM price_events WHERE model_slug = ? ORDER BY recorded_at ASC LIMIT 30",
            (slug,),
        ).fetchall()
        model["price_history"] = [dict(r) for r in price_rows]

        siblings = conn.execute(
            """
            SELECT slug, name, overall_score, blended_price_per_m, context_length, release_date
            FROM models
            WHERE developer = ? AND slug != ?
            ORDER BY COALESCE(overall_score, 0) DESC, name ASC
            LIMIT 8
            """,
            (model["developer"], slug),
        ).fetchall()
        model["siblings"] = [dict(r) for r in siblings]
        return model


def query_overview_snapshot(db_path: Path) -> dict[str, Any]:
    init_db(db_path)
    all_models = query_all_models(db_path, limit=800)
    top_board = query_leaderboard(db_path, category="all", include_thin=False, limit=12)
    if not top_board:
        top_board = query_leaderboard(db_path, category="all", include_thin=True, limit=12)

    with connect(db_path) as conn:
        bench_count = conn.execute("SELECT COUNT(*) FROM benchmarks").fetchone()[0]
        result_count = conn.execute("SELECT COUNT(*) FROM benchmark_results").fetchone()[0]
        last_sync = conn.execute(
            "SELECT * FROM sync_runs ORDER BY id DESC LIMIT 1"
        ).fetchone()
        recent_news = conn.execute(
            "SELECT * FROM news_events ORDER BY published_at DESC, id DESC LIMIT 8"
        ).fetchall()

    dev_groups: dict[str, dict[str, Any]] = {}
    for c in GUILD_CHARACTERS:
        dev_groups[c.id] = {
            "character_id": c.id,
            "name": c.name,
            "role": c.role,
            "faction": c.guild_faction,
            "primary_dev": c.primary_dev,
            "accent": c.accent,
            "emblem": c.emblem,
            "tagline": c.tagline,
            "avatar_url": c.avatar_url,
            "avatar_sm_url": c.avatar_sm_url,
            "model_count": 0,
            "top_score": 0.0,
            "top_model": None,
        }

    for m in all_models:
        cid = m["character_id"]
        grp = dev_groups.get(cid)
        if not grp:
            continue
        grp["model_count"] += 1
        sc = float(m.get("overall_score") or 0.0)
        if sc > grp["top_score"]:
            grp["top_score"] = round(sc, 1)
            grp["top_model"] = {"name": m["name"], "slug": m["slug"], "developer": m["developer"]}

    analytics = compute_analytics_summary(all_models)
    priced = sorted(
        float(m["blended_price_per_m"])
        for m in all_models
        if m.get("blended_price_per_m") is not None and m["blended_price_per_m"] > 0
    )
    median_price = round(priced[len(priced) // 2], 2) if priced else 0.0
    from datetime import datetime, timedelta, timezone
    cutoff_30 = (datetime.now(timezone.utc) - timedelta(days=30)).strftime("%Y-%m-%d")
    new_30d = sum(1 for m in all_models if (m.get("release_date") or "") >= cutoff_30)

    return {
        "counts": {
            "models": len(all_models),
            "scored_models": analytics["total_scored"],
            "benchmarks": bench_count,
            "results": result_count,
            "open_weights": sum(1 for m in all_models if m["is_open_weights"]),
            "free_models": sum(1 for m in all_models if m["is_free"] or m["has_free_variant"]),
            "pareto_frontier": sum(1 for m in all_models if m["is_pareto_frontier"]),
            "new_30d": new_30d,
            "median_price": median_price,
        },
        "leader": top_board[0] if top_board else None,
        "runner_up": top_board[1] if len(top_board) > 1 else None,
        "top_board": top_board,
        "guild_roster": list(dev_groups.values()),
        "recent_news": [dict(r) for r in recent_news],
        "last_sync": dict(last_sync) if last_sync else None,
        "analytics": analytics,
    }


def query_news(db_path: Path, developer: str = "all", source: str = "all", limit: int = 80) -> list[dict[str, Any]]:
    init_db(db_path)
    with connect(db_path) as conn:
        rows = conn.execute(
            "SELECT * FROM news_events ORDER BY published_at DESC, id DESC LIMIT ?",
            (limit * 2,),
        ).fetchall()
    out: list[dict[str, Any]] = []
    for r in rows:
        d = dict(r)
        if developer not in ("", "all") and d["developer"] != developer:
            continue
        if source not in ("", "all") and d["source"] != source:
            continue
        char = character_for_developer(d["developer"])
        d["character"] = {
            "id": char.id,
            "name": char.name,
            "role": char.role,
            "accent": char.accent,
            "avatar_sm_url": char.avatar_sm_url,
        }
        d["developer_label"] = developer_display_name(d["developer"])
        out.append(d)
    return out[:limit]


def query_matrix(db_path: Path, limit_models: int = 18, limit_benchmarks: int = 18) -> dict[str, Any]:
    init_db(db_path)
    top_models = query_leaderboard(db_path, category="all", include_thin=False, limit=limit_models)
    if not top_models:
        top_models = query_leaderboard(db_path, category="all", include_thin=True, limit=limit_models)
    model_slugs = [m["slug"] for m in top_models]
    if not model_slugs:
        return {"models": [], "benchmarks": [], "cells": {}}

    with connect(db_path) as conn:
        benches = conn.execute(
            """
            SELECT * FROM benchmarks
            WHERE result_count > 0
            ORDER BY in_eci DESC, result_count DESC, name ASC
            LIMIT ?
            """,
            (limit_benchmarks,),
        ).fetchall()
        bench_list = [dict(b) for b in benches]
        bench_slugs = [b["slug"] for b in bench_list]

        placeholders_m = ",".join("?" for _ in model_slugs)
        placeholders_b = ",".join("?" for _ in bench_slugs)
        cells: dict[str, dict[str, float]] = {}
        if bench_slugs:
            res_rows = conn.execute(
                f"""
                SELECT model_slug, benchmark_slug, normalized_score
                FROM benchmark_results
                WHERE model_slug IN ({placeholders_m})
                  AND benchmark_slug IN ({placeholders_b})
                """,
                [*model_slugs, *bench_slugs],
            ).fetchall()
            for r in res_rows:
                cells.setdefault(r["model_slug"], {})[r["benchmark_slug"]] = round(r["normalized_score"] * 100.0, 1)

    return {"models": top_models, "benchmarks": bench_list, "cells": cells}
