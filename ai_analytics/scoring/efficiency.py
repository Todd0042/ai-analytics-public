"""Pareto value-frontier & cost-efficiency metrics."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Iterable


@dataclass(frozen=True)
class EfficiencyPoint:
    slug: str
    score: float
    blended_price_per_m: float
    is_thin: bool


def compute_pareto_and_efficiency(
    points: Iterable[EfficiencyPoint],
) -> tuple[set[str], dict[str, float]]:
    """
    Identify the strict cost-capability Pareto frontier (highest capability for a given
    or lower blended $/1M token price among non-thin models) and assign an intuitive
    0..100 efficiency index.
    """
    valid = [
        p
        for p in points
        if p.score is not None and p.score > 0 and p.blended_price_per_m is not None
    ]
    if not valid:
        return set(), {}

    ratios: dict[str, float] = {}
    for p in valid:
        # Smooth cost denominator so $0 free open-weights rank highest without division by zero
        cost_term = math.log10(max(p.blended_price_per_m, 0.01) * 100.0 + 1.0)
        raw_eff = p.score / max(cost_term, 0.25)
        ratios[p.slug] = round(raw_eff, 2)

    candidates = [p for p in valid if not p.is_thin]
    candidates.sort(key=lambda p: (p.blended_price_per_m, -p.score))

    frontier: set[str] = set()
    best_score_so_far = -1.0
    for p in candidates:
        if p.score > best_score_so_far + 1e-6:
            frontier.add(p.slug)
            best_score_so_far = p.score

    return frontier, ratios
