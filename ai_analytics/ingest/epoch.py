"""Epoch AI benchmark & ECI dataset ingestor."""

from __future__ import annotations

import csv
import io
import zipfile
from dataclasses import dataclass
from typing import Any

import httpx

from ai_analytics.core.guild import character_for_developer, normalize_developer
from ai_analytics.ingest.openrouter import canonical_match_key, slugify
from ai_analytics.scoring.rasch import normalize_raw_score


@dataclass
class EpochDataset:
    benchmarks: list[dict[str, Any]]
    eci_models: list[dict[str, Any]]
    results: list[dict[str, Any]]
    compute_by_model_key: dict[str, float]


def categorize_benchmark(name: str) -> str:
    low = (name or "").lower()
    if any(k in low for k in ("swe", "aider", "code", "terminal", "cybench", "posttrain", "cursor", "webdev", "algotune", "ale-bench", "cadeval", "gso")):
        return "coding"
    if any(k in low for k in ("math", "aime", "gsm8k", "proofbench", "erdos", "otis")):
        return "math"
    if any(k in low for k in ("gpqa", "science", "critpt", "healthbench", "surface evolver")):
        return "science"
    if any(k in low for k in ("arc-agi", "geobench", "videomme", "mindcube", "spatial", "vpct", "gdp.pdf", "osworld", "blueprint")):
        return "vision"
    if any(k in low for k in ("fiction", "graphwalks", "cl-bench", "remote labor", "rli", "deepresearch")):
        return "long_context"
    if any(k in low for k in ("simplebench", "simpleqa", "triviaqa", "hellaswag", "winogrande", "mmlu", "superglue", "openbookqa", "piqa", "lambada", "writing", "boolq", "csqa")):
        return "chat"
    return "reasoning"


def _float_or_none(val: Any) -> float | None:
    if val is None or val == "":
        return None
    try:
        return float(val)
    except (TypeError, ValueError):
        return None


def parse_epoch_zip(raw_bytes: bytes) -> EpochDataset:
    zf = zipfile.ZipFile(io.BytesIO(raw_bytes))
    names = set(zf.namelist())

    bm_meta: dict[str, dict[str, Any]] = {}
    benchmarks: list[dict[str, Any]] = []
    if "benchmark_metadata.csv" in names:
        with zf.open("benchmark_metadata.csv") as f:
            for row in csv.DictReader(io.TextIOWrapper(f, "utf-8")):
                b_name = (row.get("benchmark") or "").strip()
                if not b_name:
                    continue
                b_slug = slugify(b_name)
                scale = _float_or_none(row.get("scale")) or 1.0
                rand_b = _float_or_none(row.get("random_baseline")) or 0.0
                ceil = _float_or_none(row.get("score_ceiling")) or 1.0
                meta = {
                    "slug": b_slug,
                    "name": b_name,
                    "category": categorize_benchmark(b_name),
                    "source_file": (row.get("source_file") or "").strip(),
                    "in_eci": 1 if str(row.get("in_eci", "")).lower() == "true" else 0,
                    "scale": scale,
                    "random_baseline": rand_b,
                    "score_ceiling": ceil,
                    "release_date": (row.get("release_date") or "").strip() or None,
                    "superseded_by": (row.get("superseded_by") or "").strip(),
                    "weight": 1.2 if str(row.get("in_eci", "")).lower() == "true" else 0.85,
                }
                benchmarks.append(meta)
                bm_meta[b_name] = meta
                bm_meta[b_slug] = meta

    compute_by_key: dict[str, float] = {}
    if "model_metadata.csv" in names:
        with zf.open("model_metadata.csv") as f:
            for row in csv.DictReader(io.TextIOWrapper(f, "utf-8")):
                disp = (row.get("display_name") or row.get("model_group") or row.get("model_version") or "").strip()
                flop = _float_or_none(row.get("training_compute_flop"))
                if disp and flop and flop > 0:
                    compute_by_key[canonical_match_key(disp)] = flop
                mv = (row.get("model_version") or "").strip()
                if mv and flop and flop > 0:
                    compute_by_key[canonical_match_key(mv)] = flop

    eci_models: list[dict[str, Any]] = []
    if "epoch_capabilities_index/eci_scores.csv" in names:
        with zf.open("epoch_capabilities_index/eci_scores.csv") as f:
            for row in csv.DictReader(io.TextIOWrapper(f, "utf-8")):
                model_name = (row.get("Display name") or row.get("Model") or "").strip()
                eci_val = _float_or_none(row.get("eci"))
                if not model_name or eci_val is None:
                    continue
                org = (row.get("Organization") or "").strip()
                dev = normalize_developer(org)
                char = character_for_developer(dev)
                acc_group = (row.get("Accessibility group") or "").lower()
                is_open = 1 if "open" in acc_group else 0
                eci_models.append(
                    {
                        "name": model_name,
                        "model_key": canonical_match_key(model_name),
                        "slug": slugify(model_name),
                        "developer": dev,
                        "character_id": char.id,
                        "epoch_org": org,
                        "country": (row.get("Country (of organization)") or "").strip(),
                        "release_date": (row.get("date") or "").strip() or None,
                        "eci_score": round(eci_val, 3),
                        "eci_ci_low": _float_or_none(row.get("eci_ci_low")),
                        "eci_ci_high": _float_or_none(row.get("eci_ci_high")),
                        "is_open_weights": is_open,
                        "training_compute_flop": compute_by_key.get(canonical_match_key(model_name)),
                    }
                )

    results: list[dict[str, Any]] = []
    seen_pairs: set[tuple[str, str]] = set()
    if "epoch_capabilities_index/processed_data_for_eci.csv" in names:
        with zf.open("epoch_capabilities_index/processed_data_for_eci.csv") as f:
            for row in csv.DictReader(io.TextIOWrapper(f, "utf-8")):
                b_name = (row.get("benchmark") or "").strip()
                m_name = (row.get("Model") or row.get("model") or "").strip()
                perf = _float_or_none(row.get("performance"))
                if not b_name or not m_name or perf is None:
                    continue
                b_slug = slugify(b_name)
                if b_slug not in bm_meta:
                    meta = {
                        "slug": b_slug,
                        "name": b_name,
                        "category": categorize_benchmark(b_name),
                        "source_file": "",
                        "in_eci": 1,
                        "scale": 1.0,
                        "random_baseline": 0.0,
                        "score_ceiling": 1.0,
                        "release_date": (row.get("benchmark_release_date") or "").strip() or None,
                        "superseded_by": "",
                        "weight": 1.0,
                    }
                    benchmarks.append(meta)
                    bm_meta[b_slug] = meta

                m_key = canonical_match_key(m_name)
                pair = (m_key, b_slug)
                if pair in seen_pairs:
                    continue
                seen_pairs.add(pair)
                # processed_data_for_eci performance is already scaled/chance-adjusted in [0, 1]
                norm = min(0.995, max(0.005, float(perf)))
                results.append(
                    {
                        "model_name": m_name,
                        "model_key": m_key,
                        "model_version": (row.get("model_version") or "").strip(),
                        "benchmark_slug": b_slug,
                        "raw_score": round(float(perf), 5),
                        "normalized_score": round(norm, 5),
                        "stderr": None,
                        "source": (row.get("source") or "Epoch AI").strip(),
                        "recorded_date": (row.get("date") or "").strip() or None,
                        "log_url": "",
                    }
                )

    # Also scan individual CSVs for supplementary non-ECI benchmarks where source_file is known
    for meta in benchmarks:
        src = meta.get("source_file") or ""
        if not src or src not in names:
            continue
        b_slug = meta["slug"]
        score_col = ""
        with zf.open("benchmark_metadata.csv") as mf:
            for mrow in csv.DictReader(io.TextIOWrapper(mf, "utf-8")):
                if slugify(mrow.get("benchmark") or "") == b_slug:
                    score_col = (mrow.get("score_column") or "").strip()
                    break
        with zf.open(src) as bf:
            reader = csv.DictReader(io.TextIOWrapper(bf, "utf-8"))
            for row in reader:
                m_ver = (row.get("Model version") or row.get("Model") or "").strip()
                if not m_ver:
                    continue
                # Strip revision/date suffixes like -20250514 or -high when generating key
                m_key = canonical_match_key(m_ver)
                if (m_key, b_slug) in seen_pairs:
                    continue
                raw_val = _float_or_none(row.get(score_col)) if score_col else None
                if raw_val is None:
                    raw_val = _float_or_none(
                        row.get("Best score (across scorers)")
                        or row.get("mean_score")
                        or row.get("Score")
                    )
                if raw_val is None:
                    continue
                seen_pairs.add((m_key, b_slug))
                norm = normalize_raw_score(
                    raw_val,
                    scale=float(meta.get("scale") or 1.0),
                    random_baseline=float(meta.get("random_baseline") or 0.0),
                    score_ceiling=float(meta.get("score_ceiling") or 1.0),
                )
                results.append(
                    {
                        "model_name": m_ver,
                        "model_key": m_key,
                        "model_version": m_ver,
                        "benchmark_slug": b_slug,
                        "raw_score": round(float(raw_val), 5),
                        "normalized_score": round(norm, 5),
                        "stderr": _float_or_none(row.get("stderr")),
                        "source": f"Epoch CSV ({src})",
                        "recorded_date": (row.get("Release date") or "").strip() or None,
                        "log_url": (row.get("Log viewer") or "").strip(),
                    }
                )

    return EpochDataset(
        benchmarks=benchmarks,
        eci_models=eci_models,
        results=results,
        compute_by_model_key=compute_by_key,
    )


def fetch_epoch_dataset(
    url: str = "https://epoch.ai/data/benchmark_data.zip",
    timeout: float = 60.0,
) -> EpochDataset:
    resp = httpx.get(url, timeout=timeout, follow_redirects=True)
    resp.raise_for_status()
    return parse_epoch_zip(resp.content)
