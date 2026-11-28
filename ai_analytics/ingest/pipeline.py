"""End-to-end sync + Rasch scoring orchestration pipeline."""

from __future__ import annotations

import json
import sqlite3
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from ai_analytics.core.config import Settings
from ai_analytics.ingest.epoch import EpochDataset, fetch_epoch_dataset
from ai_analytics.ingest.news import derive_catalog_news, fetch_rss_news
from ai_analytics.ingest.openrouter import canonical_match_key, fetch_openrouter_models, loose_match_key
from ai_analytics.scoring.efficiency import EfficiencyPoint, compute_pareto_and_efficiency
from ai_analytics.scoring.rasch import Observation, fit_rasch_1pl
from ai_analytics.storage.db import connect, init_db, row_to_model_dict


def _utc_now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _build_model_lookup(models: list[dict[str, Any]]) -> dict[str, str]:
    """Build normalized match_key -> canonical model_slug lookup."""
    lookup: dict[str, str] = {}
    for m in models:
        for key_field in ("match_key", "tail_match_key", "slug", "name"):
            val = m.get(key_field)
            if val:
                k = canonical_match_key(val) if key_field in ("slug", "name") else val
                lookup.setdefault(k, m["slug"])
                lookup.setdefault(loose_match_key(val), m["slug"])
    return lookup


def recompute_scores(conn: sqlite3.Connection, settings: Settings) -> dict[str, int]:
    """Fit 1PL Rasch capabilities, Pareto efficiency frontier, and reference flags."""
    rows = conn.execute(
        """
        SELECT br.model_slug, br.benchmark_slug, br.normalized_score, b.category, b.weight
        FROM benchmark_results br
        JOIN benchmarks b ON b.slug = br.benchmark_slug
        """
    ).fetchall()

    observations = [
        Observation(
            model_slug=r["model_slug"],
            benchmark_slug=r["benchmark_slug"],
            category=r["category"],
            normalized_score=r["normalized_score"],
            weight=r["weight"],
        )
        for r in rows
    ]
    bench_fits, cat_fits = fit_rasch_1pl(
        observations,
        min_benchmarks=settings.rasch_min_benchmarks,
    )

    for b_slug, bf in bench_fits.items():
        conn.execute(
            "UPDATE benchmarks SET difficulty = ?, result_count = ? WHERE slug = ?",
            (bf.difficulty, bf.result_count, b_slug),
        )

    conn.execute("DELETE FROM category_scores")
    conn.executemany(
        """
        INSERT INTO category_scores
            (model_slug, category, score, ci_low, ci_high, se, rank, benchmark_count, is_thin)
        VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
        """,
        [
            (
                c.model_slug,
                c.category,
                c.score,
                c.ci_low,
                c.ci_high,
                c.se,
                c.rank,
                c.benchmark_count,
                1 if c.is_thin else 0,
            )
            for c in cat_fits
        ],
    )

    # Reset computed scores before updating active models
    conn.execute(
        """
        UPDATE models
        SET overall_score = NULL,
            overall_ci_low = NULL,
            overall_ci_high = NULL,
            overall_se = NULL,
            benchmark_count = 0,
            is_thin = 1,
            is_reference = 0,
            efficiency_ratio = NULL,
            is_pareto_frontier = 0
        """
    )

    all_fits = {c.model_slug: c for c in cat_fits if c.category == "all"}
    for slug, c in all_fits.items():
        is_ref = 1 if (c.slug if hasattr(c, "slug") else slug) == settings.rasch_anchor_slug or (c.benchmark_count >= 12 and not c.is_thin) else 0
        conn.execute(
            """
            UPDATE models
            SET overall_score = ?,
                overall_ci_low = ?,
                overall_ci_high = ?,
                overall_se = ?,
                benchmark_count = ?,
                is_thin = ?,
                is_reference = ?
            WHERE slug = ?
            """,
            (c.score, c.ci_low, c.ci_high, c.se, c.benchmark_count, 1 if c.is_thin else 0, is_ref, slug),
        )

    # Fallback ECI estimate only for catalog models linked in Epoch ECI with 0 extracted cell rows
    model_rows = conn.execute("SELECT * FROM models").fetchall()
    eff_points: list[EfficiencyPoint] = []
    for mr in model_rows:
        score = mr["overall_score"]
        if score is None and mr["eci_score"] is not None:
            # Linear ECI -> 0..100 proxy when cell benchmarks aren't mapped yet
            score = round(min(97.0, max(10.0, 20.0 + (mr["eci_score"] - 100.0) * 0.95)), 2)
            conn.execute(
                "UPDATE models SET overall_score = ?, is_thin = 1 WHERE slug = ?",
                (score, mr["slug"]),
            )
        if score is not None and mr["blended_price_per_m"] is not None:
            eff_points.append(
                EfficiencyPoint(
                    slug=mr["slug"],
                    score=float(score),
                    blended_price_per_m=float(mr["blended_price_per_m"]),
                    is_thin=bool(mr["is_thin"]) if mr["overall_score"] is not None else True,
                )
            )

    frontier_slugs, eff_ratios = compute_pareto_and_efficiency(eff_points)
    for slug, ratio in eff_ratios.items():
        conn.execute(
            "UPDATE models SET efficiency_ratio = ?, is_pareto_frontier = ? WHERE slug = ?",
            (ratio, 1 if slug in frontier_slugs else 0, slug),
        )

    return {
        "benchmarks_fitted": len(bench_fits),
        "category_scores": len(cat_fits),
        "scored_models": len(all_fits),
        "pareto_frontier": len(frontier_slugs),
    }


def ingest_into_db(
    settings: Settings,
    or_models: list[dict[str, Any]],
    epoch_data: EpochDataset,
    rss_news: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    init_db(settings.db_path)
    now = _utc_now()
    price_drops: list[dict[str, Any]] = []

    with connect(settings.db_path) as conn:
        run_cur = conn.execute(
            "INSERT INTO sync_runs (started_at, status) VALUES (?, ?)", (now, "running")
        )
        run_id = int(run_cur.lastrowid)

        existing_prices = {
            r["slug"]: (r["input_price_per_m"], r["output_price_per_m"])
            for r in conn.execute("SELECT slug, input_price_per_m, output_price_per_m FROM models").fetchall()
        }

        for m in or_models:
            old_p = existing_prices.get(m["slug"])
            if (
                old_p
                and old_p[0] is not None
                and m["input_price_per_m"] is not None
                and abs(old_p[0] - m["input_price_per_m"]) > 1e-4
            ):
                price_drops.append(
                    {
                        "slug": m["slug"],
                        "name": m["name"],
                        "developer": m["developer"],
                        "old_price": old_p[0],
                        "new_price": m["input_price_per_m"],
                        "recorded_at": now,
                    }
                )
                conn.execute(
                    "INSERT INTO price_events (model_slug, input_price_per_m, output_price_per_m, recorded_at) VALUES (?, ?, ?, ?)",
                    (m["slug"], m["input_price_per_m"], m["output_price_per_m"] or 0.0, now),
                )
            elif m["slug"] not in existing_prices and m["input_price_per_m"] is not None:
                conn.execute(
                    "INSERT INTO price_events (model_slug, input_price_per_m, output_price_per_m, recorded_at) VALUES (?, ?, ?, ?)",
                    (m["slug"], m["input_price_per_m"], m["output_price_per_m"] or 0.0, now),
                )

            conn.execute(
                """
                INSERT INTO models (
                    slug, openrouter_id, developer, name, canonical_slug, character_id,
                    description, architecture_json, modalities_json, supported_params_json,
                    context_length, max_output_tokens, input_price_per_m, output_price_per_m,
                    blended_price_per_m, cache_read_price_per_m, is_open_weights, is_reasoning,
                    is_free, has_free_variant, params_b, active_params_b, hf_id, release_date,
                    created_ts, updated_at
                ) VALUES (
                    ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?
                )
                ON CONFLICT(slug) DO UPDATE SET
                    openrouter_id = COALESCE(excluded.openrouter_id, models.openrouter_id),
                    developer = excluded.developer,
                    name = excluded.name,
                    canonical_slug = excluded.canonical_slug,
                    character_id = excluded.character_id,
                    description = excluded.description,
                    architecture_json = excluded.architecture_json,
                    modalities_json = excluded.modalities_json,
                    supported_params_json = excluded.supported_params_json,
                    context_length = excluded.context_length,
                    max_output_tokens = excluded.max_output_tokens,
                    input_price_per_m = excluded.input_price_per_m,
                    output_price_per_m = excluded.output_price_per_m,
                    blended_price_per_m = excluded.blended_price_per_m,
                    cache_read_price_per_m = excluded.cache_read_price_per_m,
                    is_open_weights = excluded.is_open_weights,
                    is_reasoning = excluded.is_reasoning,
                    is_free = excluded.is_free,
                    has_free_variant = excluded.has_free_variant,
                    params_b = COALESCE(excluded.params_b, models.params_b),
                    active_params_b = COALESCE(excluded.active_params_b, models.active_params_b),
                    hf_id = excluded.hf_id,
                    release_date = COALESCE(excluded.release_date, models.release_date),
                    created_ts = COALESCE(excluded.created_ts, models.created_ts),
                    updated_at = excluded.updated_at
                """,
                (
                    m["slug"],
                    m["openrouter_id"],
                    m["developer"],
                    m["name"],
                    m["canonical_slug"],
                    m["character_id"],
                    m["description"],
                    m["architecture_json"],
                    m["modalities_json"],
                    m["supported_params_json"],
                    m["context_length"],
                    m["max_output_tokens"],
                    m["input_price_per_m"],
                    m["output_price_per_m"],
                    m["blended_price_per_m"],
                    m["cache_read_price_per_m"],
                    m["is_open_weights"],
                    m["is_reasoning"],
                    m["is_free"],
                    m["has_free_variant"],
                    m["params_b"],
                    m["active_params_b"],
                    m["hf_id"],
                    m["release_date"],
                    m["created_ts"],
                    now,
                ),
            )

        lookup = _build_model_lookup(or_models)
        # Also include already stored models in lookup
        for existing in conn.execute("SELECT slug, name FROM models").fetchall():
            lookup.setdefault(canonical_match_key(existing["name"]), existing["slug"])
            lookup.setdefault(loose_match_key(existing["name"]), existing["slug"])
            lookup.setdefault(canonical_match_key(existing["slug"]), existing["slug"])

        # Upsert Epoch ECI models (enriches matched OpenRouter models OR inserts research-only Epoch entries)
        for em in epoch_data.eci_models:
            matched_slug = (
                lookup.get(em["model_key"])
                or lookup.get(loose_match_key(em["name"]))
                or lookup.get(canonical_match_key(em["slug"]))
            )
            target_slug = matched_slug or em["slug"]
            lookup.setdefault(em["model_key"], target_slug)
            lookup.setdefault(loose_match_key(em["name"]), target_slug)
            if matched_slug:
                conn.execute(
                    """
                    UPDATE models
                    SET eci_score = ?,
                        eci_ci_low = ?,
                        eci_ci_high = ?,
                        epoch_org = ?,
                        country = ?,
                        release_date = COALESCE(?, models.release_date),
                        training_compute_flop = COALESCE(?, models.training_compute_flop),
                        is_open_weights = CASE WHEN ? = 1 THEN 1 ELSE models.is_open_weights END
                    WHERE slug = ?
                    """,
                    (
                        em["eci_score"],
                        em["eci_ci_low"],
                        em["eci_ci_high"],
                        em["epoch_org"],
                        em["country"],
                        em["release_date"],
                        em["training_compute_flop"],
                        em["is_open_weights"],
                        target_slug,
                    ),
                )
            else:
                conn.execute(
                    """
                    INSERT INTO models (
                        slug, openrouter_id, developer, name, canonical_slug, character_id,
                        description, is_open_weights, release_date, eci_score, eci_ci_low,
                        eci_ci_high, epoch_org, country, training_compute_flop, updated_at
                    ) VALUES (?, NULL, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    ON CONFLICT(slug) DO UPDATE SET
                        eci_score = excluded.eci_score,
                        eci_ci_low = excluded.eci_ci_low,
                        eci_ci_high = excluded.eci_ci_high,
                        epoch_org = excluded.epoch_org,
                        country = excluded.country,
                        release_date = COALESCE(excluded.release_date, models.release_date),
                        training_compute_flop = COALESCE(excluded.training_compute_flop, models.training_compute_flop),
                        updated_at = excluded.updated_at
                    """,
                    (
                        target_slug,
                        em["developer"],
                        em["name"],
                        target_slug,
                        em["character_id"],
                        f"Epoch AI evaluated model ({em['epoch_org']}).",
                        em["is_open_weights"],
                        em["release_date"],
                        em["eci_score"],
                        em["eci_ci_low"],
                        em["eci_ci_high"],
                        em["epoch_org"],
                        em["country"],
                        em["training_compute_flop"],
                        now,
                    ),
                )

        # Upsert Benchmarks
        for b in epoch_data.benchmarks:
            conn.execute(
                """
                INSERT INTO benchmarks (
                    slug, name, category, source_file, in_eci, scale,
                    random_baseline, score_ceiling, release_date, superseded_by, weight
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(slug) DO UPDATE SET
                    name = excluded.name,
                    category = excluded.category,
                    source_file = excluded.source_file,
                    in_eci = excluded.in_eci,
                    scale = excluded.scale,
                    random_baseline = excluded.random_baseline,
                    score_ceiling = excluded.score_ceiling,
                    release_date = excluded.release_date,
                    superseded_by = excluded.superseded_by,
                    weight = excluded.weight
                """,
                (
                    b["slug"],
                    b["name"],
                    b["category"],
                    b["source_file"],
                    b["in_eci"],
                    b["scale"],
                    b["random_baseline"],
                    b["score_ceiling"],
                    b["release_date"],
                    b["superseded_by"],
                    b["weight"],
                ),
            )

        # Upsert Benchmark Results matched to known models
        results_written = 0
        for res in epoch_data.results:
            target_slug = lookup.get(res["model_key"]) or lookup.get(loose_match_key(res["model_name"]))
            if not target_slug:
                continue
            conn.execute(
                """
                INSERT INTO benchmark_results (
                    model_slug, benchmark_slug, model_version, raw_score,
                    normalized_score, stderr, source, recorded_date, log_url
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(model_slug, benchmark_slug) DO UPDATE SET
                    model_version = excluded.model_version,
                    raw_score = excluded.raw_score,
                    normalized_score = excluded.normalized_score,
                    stderr = excluded.stderr,
                    source = excluded.source,
                    recorded_date = excluded.recorded_date,
                    log_url = excluded.log_url
                """,
                (
                    target_slug,
                    res["benchmark_slug"],
                    res["model_version"],
                    res["raw_score"],
                    res["normalized_score"],
                    res["stderr"],
                    res["source"],
                    res["recorded_date"],
                    res["log_url"],
                ),
            )
            results_written += 1

        score_summary = recompute_scores(conn, settings)

        # Build & insert news events
        all_models = [row_to_model_dict(r) for r in conn.execute("SELECT * FROM models").fetchall()]
        news_items = derive_catalog_news(all_models, price_drops=price_drops)
        if rss_news:
            news_items.extend(rss_news)
        for ev in news_items:
            conn.execute(
                """
                INSERT INTO news_events (
                    external_id, developer, character_id, title, summary,
                    url, source, published_at, model_slug
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(external_id) DO UPDATE SET
                    title = excluded.title,
                    summary = excluded.summary,
                    url = excluded.url,
                    published_at = excluded.published_at
                """,
                (
                    ev["external_id"],
                    ev["developer"],
                    ev["character_id"],
                    ev["title"],
                    ev["summary"],
                    ev["url"],
                    ev["source"],
                    ev["published_at"],
                    ev["model_slug"],
                ),
            )

        total_models = conn.execute("SELECT COUNT(*) FROM models").fetchone()[0]
        total_bms = conn.execute("SELECT COUNT(*) FROM benchmarks").fetchone()[0]
        total_news = conn.execute("SELECT COUNT(*) FROM news_events").fetchone()[0]
        conn.execute(
            """
            UPDATE sync_runs
            SET finished_at = ?, status = 'ok', models_ingested = ?,
                benchmarks_ingested = ?, results_ingested = ?, news_ingested = ?
            WHERE id = ?
            """,
            (_utc_now(), total_models, total_bms, results_written, len(news_items), run_id),
        )

    return {
        "models_total": total_models,
        "benchmarks_total": total_bms,
        "results_ingested": results_written,
        "news_total": total_news,
        **score_summary,
    }


def run_full_sync(settings: Settings, include_rss: bool = True) -> dict[str, Any]:
    or_models = fetch_openrouter_models(settings.openrouter_url)
    epoch_data = fetch_epoch_dataset(settings.epoch_zip_url)
    rss = fetch_rss_news() if include_rss else []
    return ingest_into_db(settings, or_models=or_models, epoch_data=epoch_data, rss_news=rss)
