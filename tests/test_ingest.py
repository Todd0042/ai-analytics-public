"""Tests for OpenRouter parsing, Epoch ZIP parsing, DB ingest pipeline, and 5F/5M JRPG roster."""

from __future__ import annotations

import io
import zipfile

from ai_analytics.core.auth import hash_password
from ai_analytics.core.config import Settings
from ai_analytics.core.guild import GUILD_CHARACTERS, character_for_developer
from ai_analytics.ingest.epoch import parse_epoch_zip
from ai_analytics.ingest.openrouter import parse_openrouter_models
from ai_analytics.ingest.pipeline import ingest_into_db
from ai_analytics.web.queries import query_leaderboard


def test_guild_cast_is_balanced_5_female_5_male() -> None:
    assert len(GUILD_CHARACTERS) == 10
    females = [c for c in GUILD_CHARACTERS if c.gender == "female"]
    males = [c for c in GUILD_CHARACTERS if c.gender == "male"]
    assert len(females) == 5
    assert len(males) == 5
    assert character_for_developer("anthropic").id == "adriana"
    assert character_for_developer("deepseek").id == "todd"
    assert character_for_developer("openai").id == "marcus"
    assert character_for_developer("meta").id == "david"


def test_openrouter_parser_dedups_batch_and_folds_free() -> None:
    raw = [
        {
            "id": "deepseek/deepseek-r1-0528",
            "name": "DeepSeek: DeepSeek R1 0528",
            "context_length": 163840,
            "created": 1750000000,
            "hugging_face_id": "deepseek-ai/DeepSeek-R1-0528",
            "architecture": {"input_modalities": ["text"], "output_modalities": ["text"]},
            "supported_parameters": ["reasoning"],
            "pricing": {"prompt": "0.0000005", "completion": "0.000002"},
        },
        {
            "id": "deepseek/deepseek-r1-0528:free",
            "name": "DeepSeek: DeepSeek R1 0528 (free)",
            "context_length": 163840,
            "pricing": {"prompt": "0", "completion": "0"},
        },
        {
            "id": "deepseek/deepseek-r1-0528:batch",
            "name": "DeepSeek R1 Batch",
            "context_length": 163840,
            "pricing": {"prompt": "0.00000025", "completion": "0.000001"},
        },
        {
            "id": "qwen/qwen3-235b-a22b",
            "name": "Qwen: Qwen3 235B A22B",
            "context_length": 131072,
            "hugging_face_id": "Qwen/Qwen3-235B-A22B",
            "pricing": {"prompt": "0.0000002", "completion": "0.0000008"},
        },
    ]
    parsed = parse_openrouter_models(raw)
    assert len(parsed) == 2
    by_slug = {m["slug"]: m for m in parsed}
    r1 = by_slug["deepseek-r1-0528"]
    assert r1["character_id"] == "todd"
    assert r1["has_free_variant"] == 1
    assert r1["is_reasoning"] == 1
    assert r1["is_open_weights"] == 1
    assert r1["input_price_per_m"] == 0.5
    assert r1["output_price_per_m"] == 2.0

    qwen = by_slug["qwen3-235b-a22b"]
    assert qwen["params_b"] == 235.0
    assert qwen["active_params_b"] == 22.0
    assert qwen["character_id"] == "eli"


def test_epoch_zip_ingest_pipeline(tmp_path) -> None:
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as zf:
        zf.writestr(
            "benchmark_metadata.csv",
            "benchmark,in_eci,source_file,score_column,scale,random_baseline,score_ceiling,release_date,superseded_by\n"
            "GPQA diamond,True,,Best score,1.0,0.25,1.0,2023-11-20,\n"
            "FrontierCode,True,,Main score,1.0,0.0,1.0,2026-06-08,\n"
            "ProofBench,True,,Accuracy,1.0,0.0,1.0,2026-01-30,\n",
        )
        zf.writestr(
            "epoch_capabilities_index/eci_scores.csv",
            "Model,Display name,eci,eci_ci_low,eci_ci_high,date,Organization,Country (of organization),Model accessibility,Accessibility group,model_versions\n"
            "Claude Fable 5.2,Claude Fable 5.2,173.4,170.0,177.0,2026-11-09,Anthropic,United States of America,API access,Closed weights,\n"
            "DeepSeek R1 0528,DeepSeek R1 0528,152.1,149.0,155.0,2026-05-28,DeepSeek,China,Open weights,Open weights,\n",
        )
        zf.writestr(
            "epoch_capabilities_index/processed_data_for_eci.csv",
            "model_id,benchmark_id,performance,benchmark,benchmark_release_date,model,model_version,Model,date,source\n"
            "m1,b1,0.88,GPQA diamond,2023-11-20,Claude Fable 5.2,cf52,Claude Fable 5.2,2026-11-09,Epoch AI\n"
            "m1,b2,0.84,FrontierCode,2026-06-08,Claude Fable 5.2,cf52,Claude Fable 5.2,2026-11-09,Epoch AI\n"
            "m1,b3,0.79,ProofBench,2026-01-30,Claude Fable 5.2,cf52,Claude Fable 5.2,2026-11-09,Epoch AI\n"
            "m2,b1,0.71,GPQA diamond,2023-11-20,DeepSeek R1 0528,r1,DeepSeek R1 0528,2026-05-28,Epoch AI\n"
            "m2,b2,0.72,FrontierCode,2026-06-08,DeepSeek R1 0528,r1,DeepSeek R1 0528,2026-05-28,Epoch AI\n"
            "m2,b3,0.68,ProofBench,2026-01-30,DeepSeek R1 0528,r1,DeepSeek R1 0528,2026-05-28,Epoch AI\n",
        )

    epoch_data = parse_epoch_zip(buf.getvalue())
    or_models = parse_openrouter_models(
        [
            {
                "id": "anthropic/claude-fable-5.2",
                "name": "Anthropic: Claude Fable 5.2",
                "context_length": 1000000,
                "created": 1794591958,
                "pricing": {"prompt": "0.000008", "completion": "0.00004"},
            },
            {
                "id": "deepseek/deepseek-r1-0528",
                "name": "DeepSeek R1 0528",
                "context_length": 163840,
                "created": 1780000000,
                "hugging_face_id": "deepseek-ai/DeepSeek-R1-0528",
                "pricing": {"prompt": "0.0000005", "completion": "0.000002"},
            },
        ]
    )

    cfg = Settings(
        host="127.0.0.1",
        port=8020,
        db_path=tmp_path / "pipe.db",
        auth_user="Todd",
        auth_hash=hash_password("pw"),
        session_secret="sec",
        session_ttl_seconds=3600,
        cookie_secure="false",
        sync_interval_minutes=30,
        vram_safety_factor=1.2,
        rasch_min_benchmarks=3,
        rasch_anchor_slug="claude-fable-5-2",
        openrouter_url="",
        epoch_zip_url="",
    )
    summary = ingest_into_db(cfg, or_models=or_models, epoch_data=epoch_data)
    assert summary["models_total"] == 2
    assert summary["results_ingested"] == 6

    rows = query_leaderboard(cfg.db_path, category="all", include_thin=False)
    assert len(rows) == 2
    assert rows[0]["slug"] == "claude-fable-5-2"
    assert rows[1]["slug"] == "deepseek-r1-0528"
    assert rows[0]["active_score"] > rows[1]["active_score"]
