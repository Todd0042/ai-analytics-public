"""End-to-end authenticated route & API integration tests."""

from __future__ import annotations

import io
import zipfile

from fastapi.testclient import TestClient

from ai_analytics.core.auth import hash_password
from ai_analytics.core.config import Settings
from ai_analytics.ingest.epoch import parse_epoch_zip
from ai_analytics.ingest.openrouter import parse_openrouter_models
from ai_analytics.ingest.pipeline import ingest_into_db
from ai_analytics.web.server import create_app


def _seed_test_db(tmp_path) -> Settings:
    cfg = Settings(
        host="127.0.0.1",
        port=8020,
        db_path=tmp_path / "web.db",
        auth_user="ToddMcFinnighan",
        auth_hash=hash_password("GuildPass!42", salt=b"1234567890abcdef"),
        session_secret="test-secret-098765",
        session_ttl_seconds=3600,
        cookie_secure="false",
        sync_interval_minutes=30,
        vram_safety_factor=1.2,
        rasch_min_benchmarks=3,
        rasch_anchor_slug="claude-fable-5-2",
        openrouter_url="",
        epoch_zip_url="",
    )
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
            "epoch_capabilities_index/processed_data_for_eci.csv",
            "model_id,benchmark_id,performance,benchmark,benchmark_release_date,model,model_version,Model,date,source\n"
            "m1,b1,0.88,GPQA diamond,2023-11-20,Claude Fable 5.2,cf52,Claude Fable 5.2,2026-11-09,Epoch AI\n"
            "m1,b2,0.84,FrontierCode,2026-06-08,Claude Fable 5.2,cf52,Claude Fable 5.2,2026-11-09,Epoch AI\n"
            "m1,b3,0.81,ProofBench,2026-01-30,Claude Fable 5.2,cf52,Claude Fable 5.2,2026-11-09,Epoch AI\n"
            "m2,b1,0.74,GPQA diamond,2023-11-20,DeepSeek R1 0528,r1,DeepSeek R1 0528,2026-05-28,Epoch AI\n"
            "m2,b2,0.76,FrontierCode,2026-06-08,DeepSeek R1 0528,r1,DeepSeek R1 0528,2026-05-28,Epoch AI\n"
            "m2,b3,0.70,ProofBench,2026-01-30,DeepSeek R1 0528,r1,DeepSeek R1 0528,2026-05-28,Epoch AI\n",
        )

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
    ingest_into_db(cfg, or_models=or_models, epoch_data=parse_epoch_zip(buf.getvalue()))
    return cfg


def test_all_pages_and_apis_authenticated(tmp_path) -> None:
    cfg = _seed_test_db(tmp_path)
    app = create_app(settings=cfg, enable_background_worker=False)
    with TestClient(app) as client:
        login = client.post(
            "/login",
            data={"username": "ToddMcFinnighan", "password": "GuildPass!42", "next_path": "/"},
        )
        assert login.status_code == 200

        for path in (
            "/",
            "/leaderboards",
            "/models",
            "/models/anthropic/claude-fable-5-2",
            "/compare?models=claude-fable-5-2,deepseek-r1-0528",
            "/releases",
            "/analytics",
            "/subscriptions",
            "/optimizer",
            "/settings",
        ):
            r = client.get(path)
            assert r.status_code == 200, f"Route failed: {path}"

        badge = client.get("/badge/anthropic/claude-fable-5-2.svg")
        assert badge.status_code == 200
        assert "<svg" in badge.text

        vram = client.get("/api/vram?params_b=70&context_tokens=16384")
        assert vram.status_code == 200
        assert vram.json()["total_gb"] > 40.0

        opt = client.get("/api/optimizer?messages_per_day=50&input_tokens=8000&output_tokens=1500")
        assert opt.status_code == 200
        assert len(opt.json()["plans"]) >= 20

        rescore = client.post("/api/rescore")
        assert rescore.status_code == 200
        assert rescore.json()["ok"] is True
