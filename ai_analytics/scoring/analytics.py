"""Historical trend regressions, price-drop halving rate, and developer dominance analytics."""

from __future__ import annotations

import math
from datetime import datetime
from typing import Any


def _parse_date(raw: str | None) -> float | None:
    if not raw:
        return None
    for fmt in ("%Y-%m-%d", "%Y-%m-%dT%H:%M:%S", "%Y-%m-%d %H:%M:%S"):
        try:
            dt = datetime.strptime(raw[:19], fmt)
            return dt.timestamp() / 86400.0
        except ValueError:
            continue
    return None


def compute_analytics_summary(models: list[dict[str, Any]]) -> dict[str, Any]:
    """
    Compute longitudinal capability-vs-date curves, developer dominance aggregates,
    open-weights vs proprietary convergence series, and inference price decay metrics.
    """
    scored = [m for m in models if (m.get("overall_score") or 0) > 0]
    frontier_points: list[dict[str, Any]] = []
    open_points: list[dict[str, Any]] = []
    closed_points: list[dict[str, Any]] = []

    for m in scored:
        day = _parse_date(m.get("release_date"))
        if day is None:
            continue
        entry = {
            "slug": m["slug"],
            "name": m["name"],
            "developer": m["developer"],
            "character_id": m["character_id"],
            "release_date": m["release_date"],
            "score": round(float(m["overall_score"]), 2),
            "eci_score": m.get("eci_score"),
            "blended_price": m.get("blended_price_per_m"),
            "is_open_weights": bool(m.get("is_open_weights")),
            "training_compute_flop": m.get("training_compute_flop"),
            "_day": day,
        }
        frontier_points.append(entry)
        if m.get("is_open_weights"):
            open_points.append(entry)
        else:
            closed_points.append(entry)

    frontier_points.sort(key=lambda x: x["_day"])

    # Cumulative running SOTA frontier steps
    sota_steps: list[dict[str, Any]] = []
    best_all = -1.0
    for pt in frontier_points:
        if pt["score"] > best_all:
            best_all = pt["score"]
            sota_steps.append(
                {
                    "date": pt["release_date"],
                    "score": pt["score"],
                    "name": pt["name"],
                    "developer": pt["developer"],
                    "character_id": pt["character_id"],
                    "slug": pt["slug"],
                }
            )

    # Open vs Closed frontier step series by quarter/month
    open_steps: list[dict[str, Any]] = []
    best_open = -1.0
    for pt in sorted(open_points, key=lambda x: x["_day"]):
        if pt["score"] > best_open:
            best_open = pt["score"]
            open_steps.append({"date": pt["release_date"], "score": pt["score"], "name": pt["name"]})

    # Developer leadership breakdown (verified non-thin models lead dominance; thin-only labs fallback cleanly)
    dev_stats: dict[str, dict[str, Any]] = {}
    for m in scored:
        dev = m["developer"]
        st = dev_stats.setdefault(
            dev,
            {
                "developer": dev,
                "character_id": m["character_id"],
                "model_count": 0,
                "verified_count": 0,
                "top_score": 0.0,
                "top_model": "",
                "avg_score": 0.0,
                "frontier_count": 0,
                "_verified_top": 0.0,
                "_verified_model": "",
                "_sum": 0.0,
            },
        )
        sc = float(m["overall_score"])
        st["model_count"] += 1
        st["_sum"] += sc
        if sc > st["top_score"]:
            st["top_score"] = round(sc, 2)
            st["top_model"] = m["name"]
        if not m.get("is_thin"):
            st["verified_count"] += 1
            if sc > st["_verified_top"]:
                st["_verified_top"] = round(sc, 2)
                st["_verified_model"] = m["name"]
        if m.get("is_pareto_frontier"):
            st["frontier_count"] += 1

    dev_leaderboard = []
    for st in dev_stats.values():
        if st["verified_count"] > 0:
            st["top_score"] = st["_verified_top"]
            st["top_model"] = st["_verified_model"]
        st["avg_score"] = round(st["_sum"] / max(st["model_count"], 1), 2)
        del st["_sum"], st["_verified_top"], st["_verified_model"]
        dev_leaderboard.append(st)
    dev_leaderboard.sort(key=lambda d: (-(1 if d["verified_count"] > 0 else 0), -d["top_score"], -d["model_count"]))

    # Cost collapse metric for models above score threshold (>= 65)
    priced_capable = [
        p
        for p in frontier_points
        if p["score"] >= 65.0 and p["blended_price"] is not None and p["blended_price"] > 0
    ]
    price_decay_slope_pct_yr = None
    halving_months = None
    if len(priced_capable) >= 4:
        xs = [p["_day"] / 365.25 for p in priced_capable]
        ys = [math.log10(p["blended_price"]) for p in priced_capable]
        mx = sum(xs) / len(xs)
        my = sum(ys) / len(ys)
        num = sum((x - mx) * (y - my) for x, y in zip(xs, ys))
        den = sum((x - mx) ** 2 for x in xs)
        if den > 1e-6:
            slope = num / den  # log10 change per year
            factor_per_year = 10 ** slope
            price_decay_slope_pct_yr = round((factor_per_year - 1.0) * 100.0, 1)
            if slope < -0.02:
                years_to_half = math.log10(0.5) / slope
                halving_months = round(years_to_half * 12.0, 1)

    for p in frontier_points:
        p.pop("_day", None)

    gap = None
    if closed_points and open_points:
        top_c = max(p["score"] for p in closed_points)
        top_o = max(p["score"] for p in open_points)
        gap = round(top_c - top_o, 2)

    return {
        "total_scored": len(scored),
        "total_catalog": len(models),
        "frontier_points": frontier_points,
        "sota_steps": sota_steps,
        "open_steps": open_steps,
        "developer_leaderboard": dev_leaderboard,
        "open_closed_gap": gap,
        "top_closed_score": round(max((p["score"] for p in closed_points), default=0.0), 2),
        "top_open_score": round(max((p["score"] for p in open_points), default=0.0), 2),
        "price_decay_pct_per_year": price_decay_slope_pct_yr,
        "price_halving_months": halving_months,
    }
