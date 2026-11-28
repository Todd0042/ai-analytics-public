"""Tests for 1PL Rasch capability IRT, Pareto frontier, VRAM calculator, and analytics."""

from __future__ import annotations

from ai_analytics.scoring.efficiency import EfficiencyPoint, compute_pareto_and_efficiency
from ai_analytics.scoring.rasch import Observation, fit_rasch_1pl, normalize_raw_score
from ai_analytics.scoring.vram import estimate_vram


def test_rasch_ranks_harder_benchmark_solvers_higher_and_flags_thin() -> None:
    obs = [
        # Model A solves easy benchmarks at 0.85, hard benchmark at 0.30
        Observation("strong-model", "easy-1", "chat", 0.92),
        Observation("strong-model", "easy-2", "chat", 0.90),
        Observation("strong-model", "hard-1", "coding", 0.72),
        Observation("strong-model", "hard-2", "math", 0.68),
        # Model B solves easy benchmarks well, fails hard benchmarks
        Observation("mid-model", "easy-1", "chat", 0.85),
        Observation("mid-model", "easy-2", "chat", 0.84),
        Observation("mid-model", "hard-1", "coding", 0.25),
        Observation("mid-model", "hard-2", "math", 0.20),
        # Anchor weak model so difficulties differentiate cleanly
        Observation("base-model", "easy-1", "chat", 0.50),
        Observation("base-model", "easy-2", "chat", 0.55),
        Observation("base-model", "hard-1", "coding", 0.05),
        Observation("base-model", "hard-2", "math", 0.05),
        # Thin model with only 1 high score on an easy benchmark
        Observation("thin-model", "easy-1", "chat", 0.94),
    ]
    bench_fits, cat_fits = fit_rasch_1pl(obs, min_benchmarks=3)

    assert bench_fits["hard-2"].difficulty > bench_fits["easy-1"].difficulty

    all_scores = {c.model_slug: c for c in cat_fits if c.category == "all"}
    assert all_scores["strong-model"].score > all_scores["mid-model"].score > all_scores["base-model"].score
    assert not all_scores["strong-model"].is_thin
    assert all_scores["thin-model"].is_thin
    # Non-thin rank before thin regardless of score
    assert all_scores["strong-model"].rank == 1
    assert all_scores["thin-model"].rank > all_scores["base-model"].rank


def test_normalize_chance_and_ceiling() -> None:
    # Multiple-choice 4-way: raw 0.25 is random baseline -> near 0
    low = normalize_raw_score(0.25, scale=1.0, random_baseline=0.25, score_ceiling=1.0)
    high = normalize_raw_score(0.95, scale=1.0, random_baseline=0.25, score_ceiling=1.0)
    assert low == 0.005
    assert 0.90 < high <= 0.995


def test_pareto_frontier_and_vram() -> None:
    pts = [
        EfficiencyPoint("cheap-good", 76.0, 0.30, is_thin=False),
        EfficiencyPoint("pricey-worse", 74.0, 4.00, is_thin=False),
        EfficiencyPoint("frontier-king", 90.0, 5.00, is_thin=False),
        EfficiencyPoint("thin-outlier", 95.0, 0.10, is_thin=True),
    ]
    frontier, ratios = compute_pareto_and_efficiency(pts)
    assert "cheap-good" in frontier
    assert "frontier-king" in frontier
    assert "pricey-worse" not in frontier
    assert "thin-outlier" not in frontier
    assert ratios["cheap-good"] > ratios["pricey-worse"]

    v = estimate_vram(70.0, quant_label="Q4_K_M (4-bit)", context_tokens=16384, safety_factor=1.2)
    assert 45.0 < v.total_gb < 60.0
    assert v.weights_gb > v.kv_cache_gb
