"""Subscription vs API vs Local GPU cost-optimization engine."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any


USAGE_PRESETS: dict[str, dict[str, Any]] = {
    "light_chat": {
        "label": "Light Chat & Q&A",
        "messages_per_day": 15,
        "input_tokens_per_msg": 1200,
        "output_tokens_per_msg": 600,
        "cache_hit_ratio": 0.25,
        "category": "chat",
    },
    "daily_coding": {
        "label": "Daily Coding Assistant",
        "messages_per_day": 45,
        "input_tokens_per_msg": 8000,
        "output_tokens_per_msg": 1600,
        "cache_hit_ratio": 0.55,
        "category": "coding",
    },
    "heavy_agentic": {
        "label": "Heavy Agentic Workflows",
        "messages_per_day": 140,
        "input_tokens_per_msg": 24000,
        "output_tokens_per_msg": 3200,
        "cache_hit_ratio": 0.70,
        "category": "coding",
    },
    "research_deep": {
        "label": "Deep Research & Long Context",
        "messages_per_day": 30,
        "input_tokens_per_msg": 45000,
        "output_tokens_per_msg": 4000,
        "cache_hit_ratio": 0.60,
        "category": "reasoning",
    },
}


@dataclass(frozen=True)
class WorkloadProfile:
    messages_per_day: float
    input_tokens_per_msg: float
    output_tokens_per_msg: float
    cache_hit_ratio: float = 0.5
    days_per_month: int = 30
    category: str = "coding"

    @property
    def monthly_input_m(self) -> float:
        return (self.messages_per_day * self.days_per_month * self.input_tokens_per_msg) / 1_000_000.0

    @property
    def monthly_output_m(self) -> float:
        return (self.messages_per_day * self.days_per_month * self.output_tokens_per_msg) / 1_000_000.0


def evaluate_plans(
    workload: WorkloadProfile,
    plans: list[dict[str, Any]],
    models_by_slug: dict[str, dict[str, Any]],
    models_list: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """
    Score all fixed-fee subscriptions, API pay-as-you-go tiers, and Local GPU ($0)
    against the user's monthly token footprint.
    """
    in_m = workload.monthly_input_m
    out_m = workload.monthly_output_m
    cached_frac = min(0.90, max(0.0, workload.cache_hit_ratio))
    uncached_frac = 1.0 - cached_frac

    plan_results: list[dict[str, Any]] = []
    for p in plans:
        monthly_price = float(p.get("monthly_price_usd") or 0.0)
        cap_m = float(p.get("included_weighted_m_limit") or 0.0)
        weighted_used = in_m * (uncached_frac + 0.15 * cached_frac) + out_m * 3.0
        fits_cap = cap_m <= 0 or weighted_used <= cap_m
        overage = 0.0
        if cap_m > 0 and weighted_used > cap_m:
            # Estimate overage overflow billed at standard frontier blend if exceeded
            overflow_factor = (weighted_used - cap_m) / max(cap_m, 1.0)
            overage = round(overflow_factor * max(monthly_price, 20.0), 2)

        effective_cost = round(monthly_price + overage, 2)
        linked_slug = p.get("primary_model_slug") or ""
        linked_model = models_by_slug.get(linked_slug)
        cap_score = linked_model.get("overall_score") if linked_model else p.get("estimated_capability", 72.0)

        plan_results.append(
            {
                "id": p["id"],
                "provider": p["provider"],
                "plan_name": p["plan_name"],
                "tier": p.get("tier", "subscription"),
                "monthly_price_usd": monthly_price,
                "effective_monthly_cost": effective_cost,
                "fits_within_cap": fits_cap,
                "utilization_pct": round(min(999.0, (weighted_used / cap_m) * 100.0), 1)
                if cap_m > 0
                else 0.0,
                "best_for": p.get("best_for", ""),
                "rate_limit_note": p.get("rate_limit_note", ""),
                "character_id": p.get("character_id", "todd"),
                "capability_score": round(float(cap_score or 70.0), 1),
                "highlights": p.get("highlights", []),
                "url": p.get("url", ""),
            }
        )

    plan_results.sort(key=lambda r: (not r["fits_within_cap"], r["effective_monthly_cost"], -r["capability_score"]))

    api_candidates: list[dict[str, Any]] = []
    pool = models_list if models_list is not None else list(models_by_slug.values())
    for m in pool:
        in_p = m.get("input_price_per_m")
        out_p = m.get("output_price_per_m")
        if in_p is None or out_p is None:
            continue
        cache_p = m.get("cache_read_price_per_m")
        eff_in_p = in_p * uncached_frac + (cache_p if cache_p is not None else in_p * 0.25) * cached_frac
        api_cost = in_m * eff_in_p + out_m * out_p
        score = m.get("overall_score") or 0.0
        if score <= 0 and not m.get("is_free"):
            continue
        api_candidates.append(
            {
                "slug": m["slug"],
                "name": m["name"],
                "developer": m["developer"],
                "character_id": m["character_id"],
                "overall_score": round(float(score), 1),
                "monthly_api_cost": round(api_cost, 2),
                "input_price_per_m": round(float(in_p), 3),
                "output_price_per_m": round(float(out_p), 3),
                "is_free": bool(m.get("is_free")),
                "is_open_weights": bool(m.get("is_open_weights")),
            }
        )

    api_candidates.sort(key=lambda r: (-r["overall_score"], r["monthly_api_cost"]))
    top_value_api = sorted(
        [a for a in api_candidates if a["overall_score"] >= 50.0],
        key=lambda r: (r["monthly_api_cost"], -r["overall_score"]),
    )[:12]

    best_sub = plan_results[0] if plan_results else None
    cheapest_frontier_api = top_value_api[0] if top_value_api else (api_candidates[0] if api_candidates else None)

    recommendation = "Pay-As-You-Go API"
    savings_note = ""
    if best_sub and cheapest_frontier_api:
        if cheapest_frontier_api["monthly_api_cost"] < best_sub["effective_monthly_cost"]:
            recommendation = f"API ({cheapest_frontier_api['name']})"
            diff = round(best_sub["effective_monthly_cost"] - cheapest_frontier_api["monthly_api_cost"], 2)
            savings_note = f"Saves ~${diff}/mo vs {best_sub['provider']} {best_sub['plan_name']}"
        else:
            recommendation = f"{best_sub['provider']} — {best_sub['plan_name']}"
            diff = round(cheapest_frontier_api["monthly_api_cost"] - best_sub["effective_monthly_cost"], 2)
            savings_note = f"Saves ~${diff}/mo vs pay-as-you-go API for this volume"

    return {
        "workload": {
            "messages_per_day": workload.messages_per_day,
            "input_tokens_per_msg": workload.input_tokens_per_msg,
            "output_tokens_per_msg": workload.output_tokens_per_msg,
            "cache_hit_ratio": cached_frac,
            "monthly_input_m": round(in_m, 2),
            "monthly_output_m": round(out_m, 2),
        },
        "recommendation": recommendation,
        "savings_note": savings_note,
        "plans": plan_results,
        "top_value_api": top_value_api,
        "frontier_api": api_candidates[:12],
    }
