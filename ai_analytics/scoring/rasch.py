"""1PL Rasch item-response capability estimator and category scorer."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Iterable


CATEGORY_LIST: tuple[str, ...] = (
    "all",
    "coding",
    "reasoning",
    "math",
    "science",
    "chat",
    "vision",
    "long_context",
)


@dataclass(frozen=True)
class Observation:
    model_slug: str
    benchmark_slug: str
    category: str
    normalized_score: float  # in [0, 1] or [0, 100], auto-normalized below
    weight: float = 1.0


@dataclass(frozen=True)
class BenchmarkFit:
    slug: str
    difficulty: float
    result_count: int


@dataclass(frozen=True)
class CategoryScoreFit:
    model_slug: str
    category: str
    score: float
    ci_low: float
    ci_high: float
    se: float
    rank: int
    benchmark_count: int
    is_thin: bool


def _sigmoid(x: float) -> float:
    if x >= 30.0:
        return 1.0 - 1e-13
    if x <= -30.0:
        return 1e-13
    return 1.0 / (1.0 + math.exp(-x))


def _clamp01(score: float) -> float:
    if score > 1.0 + 1e-9:
        score = score / 100.0
    return min(0.995, max(0.005, score))


def normalize_raw_score(
    raw: float,
    scale: float = 1.0,
    random_baseline: float = 0.0,
    score_ceiling: float = 1.0,
) -> float:
    """Convert a raw benchmark score into [0.005, 0.995] adjusted for scale/chance/ceiling."""
    scaled = raw * (scale if scale and scale > 0 else 1.0)
    if scaled > 1.05 and score_ceiling <= 1.05:
        scaled = scaled / 100.0
    denom = max(score_ceiling - random_baseline, 1e-6)
    adjusted = (scaled - random_baseline) / denom
    return min(0.995, max(0.005, adjusted))


def theta_to_score(theta: float) -> float:
    """Affine map from latent Rasch theta to intuitive 0..100 scale with frontier headroom."""
    return round(min(99.5, max(1.0, 48.0 + 10.5 * theta)), 2)


def fit_rasch_1pl(
    observations: Iterable[Observation],
    min_benchmarks: int = 3,
    iterations: int = 45,
    prior_lambda: float = 0.02,
) -> tuple[dict[str, BenchmarkFit], list[CategoryScoreFit]]:
    """
    Joint maximum likelihood (regularized 1PL Rasch) across all observed
    (model, benchmark) pairs, producing anchored benchmark difficulties b_j
    plus overall and category-level model scores + 95% confidence intervals.
    """
    obs_list = [
        Observation(
            model_slug=o.model_slug,
            benchmark_slug=o.benchmark_slug,
            category=o.category or "general",
            normalized_score=_clamp01(o.normalized_score),
            weight=max(0.1, float(o.weight or 1.0)),
        )
        for o in observations
    ]
    if not obs_list:
        return {}, []

    by_model: dict[str, list[Observation]] = {}
    by_bench: dict[str, list[Observation]] = {}
    for o in obs_list:
        by_model.setdefault(o.model_slug, []).append(o)
        by_bench.setdefault(o.benchmark_slug, []).append(o)

    theta: dict[str, float] = {m: 0.0 for m in by_model}
    difficulty: dict[str, float] = {b: 0.0 for b in by_bench}

    for _ in range(iterations):
        max_delta = 0.0
        for m, items in by_model.items():
            grad = -prior_lambda * theta[m]
            hess = prior_lambda
            t_m = theta[m]
            for o in items:
                p = _sigmoid(t_m - difficulty[o.benchmark_slug])
                grad += o.weight * (o.normalized_score - p)
                hess += o.weight * p * (1.0 - p)
            step = max(-0.8, min(0.8, grad / max(hess, 1e-6)))
            theta[m] = max(-6.0, min(6.0, t_m + step))
            max_delta = max(max_delta, abs(step))

        for b, items in by_bench.items():
            grad = -prior_lambda * difficulty[b]
            hess = prior_lambda
            b_j = difficulty[b]
            for o in items:
                p = _sigmoid(theta[o.model_slug] - b_j)
                grad += o.weight * (p - o.normalized_score)
                hess += o.weight * p * (1.0 - p)
            step = max(-0.8, min(0.8, grad / max(hess, 1e-6)))
            difficulty[b] = max(-6.0, min(6.0, b_j + step))
            max_delta = max(max_delta, abs(step))

        # Re-center so anchor benchmarks retain mean difficulty 0
        core_b = [b for b, items in by_bench.items() if len(items) >= 3] or list(by_bench)
        shift = sum(difficulty[b] for b in core_b) / max(len(core_b), 1)
        if abs(shift) > 1e-9:
            for b in difficulty:
                difficulty[b] -= shift
            for m in theta:
                theta[m] -= shift

        if max_delta < 1e-4:
            break

    bench_fits = {
        b: BenchmarkFit(slug=b, difficulty=round(difficulty[b], 4), result_count=len(items))
        for b, items in by_bench.items()
    }

    category_results: list[CategoryScoreFit] = []
    # Fit each category holding global item difficulties b_j fixed for cross-category comparability
    for cat in CATEGORY_LIST:
        cat_by_model: dict[str, list[Observation]] = {}
        for m, items in by_model.items():
            subset = items if cat == "all" else [o for o in items if o.category == cat]
            if subset:
                cat_by_model[m] = subset

        cat_fits: list[CategoryScoreFit] = []
        for m, items in cat_by_model.items():
            t = theta[m] if cat == "all" else 0.0
            if cat != "all":
                # Newton solve for category-specific theta with fixed difficulties b_j
                for _ in range(25):
                    grad = -prior_lambda * t
                    hess = prior_lambda
                    for o in items:
                        p = _sigmoid(t - difficulty[o.benchmark_slug])
                        grad += o.weight * (o.normalized_score - p)
                        hess += o.weight * p * (1.0 - p)
                    step = max(-0.8, min(0.8, grad / max(hess, 1e-6)))
                    t = max(-6.0, min(6.0, t + step))
                    if abs(step) < 1e-4:
                        break

            info = prior_lambda
            for o in items:
                p = _sigmoid(t - difficulty[o.benchmark_slug])
                info += o.weight * p * (1.0 - p)
            se_theta = 1.0 / math.sqrt(max(info, 1e-6))
            score = theta_to_score(t)
            se_score = round(se_theta * 10.5, 2)
            ci_low = round(max(0.5, score - 1.96 * se_score), 2)
            ci_high = round(min(99.9, score + 1.96 * se_score), 2)
            req = min_benchmarks if cat == "all" else min(2, min_benchmarks)
            is_thin = len(items) < req
            cat_fits.append(
                CategoryScoreFit(
                    model_slug=m,
                    category=cat,
                    score=score,
                    ci_low=ci_low,
                    ci_high=ci_high,
                    se=se_score,
                    rank=0,
                    benchmark_count=len(items),
                    is_thin=is_thin,
                )
            )

        # Rank non-thin first, then descending score, then higher benchmark count
        cat_fits.sort(key=lambda r: (r.is_thin, -r.score, -r.benchmark_count, r.model_slug))
        for idx, fit in enumerate(cat_fits, start=1):
            category_results.append(
                CategoryScoreFit(
                    model_slug=fit.model_slug,
                    category=fit.category,
                    score=fit.score,
                    ci_low=fit.ci_low,
                    ci_high=fit.ci_high,
                    se=fit.se,
                    rank=idx,
                    benchmark_count=fit.benchmark_count,
                    is_thin=fit.is_thin,
                )
            )

    return bench_fits, category_results
