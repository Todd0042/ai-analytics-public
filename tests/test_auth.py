"""Tests for salted scrypt auth, session HMAC cookies, rate limiting, and middleware gate."""

from __future__ import annotations

from fastapi.testclient import TestClient

from ai_analytics.core.auth import (
    LoginRateLimiter,
    create_session_token,
    hash_password,
    safe_next_path,
    verify_credentials,
    verify_password,
    verify_session_token,
)
from ai_analytics.core.config import Settings
from ai_analytics.web.server import create_app


def _make_settings(tmp_path) -> Settings:
    pw_hash = hash_password("SecretGuildPass!99", salt=b"0123456789abcdef")
    return Settings(
        host="127.0.0.1",
        port=8020,
        db_path=tmp_path / "test.db",
        auth_user="ToddMcFinnighan",
        auth_hash=pw_hash,
        session_secret="super-secret-hmac-key-for-tests",
        session_ttl_seconds=3600,
        cookie_secure="false",
        sync_interval_minutes=30,
        vram_safety_factor=1.2,
        rasch_min_benchmarks=3,
        rasch_anchor_slug="claude-fable-5-2",
        openrouter_url="https://openrouter.ai/api/v1/models",
        epoch_zip_url="https://epoch.ai/data/benchmark_data.zip",
    )


def test_password_hashing_and_session_tokens() -> None:
    digest = hash_password("QczfM3ow!@#")
    assert digest.startswith("scrypt$")
    assert verify_password("QczfM3ow!@#", digest)
    assert not verify_password("wrong", digest)
    assert verify_credentials("ToddMcFinnighan", "QczfM3ow!@#", "ToddMcFinnighan", digest)
    assert not verify_credentials("OtherUser", "QczfM3ow!@#", "ToddMcFinnighan", digest)

    tok = create_session_token("ToddMcFinnighan", "secret-key", ttl_seconds=60, now=1000)
    assert verify_session_token(tok, "secret-key", "ToddMcFinnighan", now=1020) == "ToddMcFinnighan"
    assert verify_session_token(tok, "secret-key", "ToddMcFinnighan", now=1061) is None
    assert verify_session_token(tok + "x", "secret-key", "ToddMcFinnighan", now=1020) is None
    assert safe_next_path("//evil.example") == "/"
    assert safe_next_path("https://evil.example") == "/"
    assert safe_next_path("/leaderboards?open=true") == "/leaderboards?open=true"


def test_rate_limiter_blocks_after_threshold() -> None:
    rl = LoginRateLimiter(max_failures=3, window_seconds=60)
    assert not rl.is_blocked("1.2.3.4", now=100)
    rl.record_failure("1.2.3.4", now=101)
    rl.record_failure("1.2.3.4", now=102)
    rl.record_failure("1.2.3.4", now=103)
    assert rl.is_blocked("1.2.3.4", now=104)
    assert not rl.is_blocked("1.2.3.4", now=200)


def test_auth_gate_blocks_unauthenticated_and_allows_signed_in(tmp_path) -> None:
    app = create_app(settings=_make_settings(tmp_path), enable_background_worker=False)
    with TestClient(app) as client:
        # Public robots & health stay open with noindex header
        robots = client.get("/robots.txt")
        assert robots.status_code == 200
        assert "Disallow: /" in robots.text
        assert robots.headers["X-Robots-Tag"] == "noindex, nofollow"

        health = client.get("/api/health")
        assert health.status_code == 200
        assert health.json()["ok"] is True

        # Protected HTML redirects to /login without following
        root = client.get("/", follow_redirects=False)
        assert root.status_code == 303
        assert root.headers["location"].startswith("/login")

        # Protected static avatars are also gated behind auth
        av = client.get("/static/avatars/todd.webp", follow_redirects=False)
        assert av.status_code == 303

        # Protected API returns 401
        api = client.get("/api/leaderboards")
        assert api.status_code == 401

        # Wrong password returns 401
        bad = client.post(
            "/login",
            data={"username": "ToddMcFinnighan", "password": "wrong", "next_path": "/"},
            follow_redirects=False,
        )
        assert bad.status_code == 401

        # Correct login grants cookie and accesses protected routes
        ok = client.post(
            "/login",
            data={"username": "ToddMcFinnighan", "password": "SecretGuildPass!99", "next_path": "/leaderboards"},
            follow_redirects=False,
        )
        assert ok.status_code == 303
        assert ok.headers["location"] == "/leaderboards"

        dash = client.get("/")
        assert dash.status_code == 200
        assert dash.headers["Cache-Control"] == "no-store, private"
        assert "THE GUILD ROSTER" in dash.text

        # Logout clears cookie
        out = client.get("/logout", follow_redirects=False)
        assert out.status_code == 303
        after = client.get("/api/leaderboards")
        assert after.status_code == 401
