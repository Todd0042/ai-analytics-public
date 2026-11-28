"""FastAPI application factory, security login gate middleware, API & HTML routes."""

from __future__ import annotations

from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any
from urllib.parse import quote

from fastapi import FastAPI, Form, Query, Request
from fastapi.responses import HTMLResponse, JSONResponse, PlainTextResponse, RedirectResponse, Response
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates

from ai_analytics.core.auth import (
    SESSION_COOKIE_NAME,
    LoginRateLimiter,
    create_session_token,
    is_public_path,
    safe_next_path,
    verify_credentials,
    verify_session_token,
)
from ai_analytics.core.config import STATIC_DIR, TEMPLATES_DIR, Settings, get_settings
from ai_analytics.core.guild import GUILD_CHARACTERS, character_by_id, developer_display_name
from ai_analytics.ingest.pipeline import recompute_scores, run_full_sync
from ai_analytics.ingest.plans import load_plans
from ai_analytics.scoring.analytics import compute_analytics_summary
from ai_analytics.scoring.optimizer import USAGE_PRESETS, WorkloadProfile, evaluate_plans
from ai_analytics.scoring.rasch import CATEGORY_LIST
from ai_analytics.scoring.vram import QUANT_BYTES_PER_PARAM, estimate_vram
from ai_analytics.storage.db import connect, init_db
from ai_analytics.web.queries import (
    query_all_models,
    query_leaderboard,
    query_matrix,
    query_model_detail,
    query_news,
    query_overview_snapshot,
)
from ai_analytics.web.worker_daemon import BackgroundSyncWorker

NAV_ITEMS: tuple[tuple[str, str, str], ...] = (
    ("/", "Overview", "overview"),
    ("/leaderboards", "Rankings", "leaderboards"),
    ("/models", "Explorer", "models"),
    ("/compare", "Compare", "compare"),
    ("/releases", "Releases", "releases"),
    ("/analytics", "Analytics", "analytics"),
    ("/subscriptions", "Plans", "subscriptions"),
    ("/optimizer", "Optimizer", "optimizer"),
    ("/settings", "System", "settings"),
)

CATEGORY_LABELS: dict[str, str] = {
    "all": "All Benchmarks",
    "coding": "Coding & SWE",
    "reasoning": "Reasoning & Agents",
    "math": "Math & Proofs",
    "science": "Science & Bio",
    "chat": "General & Knowledge",
    "vision": "Vision & Spatial",
    "long_context": "Long Context",
}


def _client_ip(request: Request) -> str:
    cf_ip = request.headers.get("cf-connecting-ip")
    if cf_ip:
        return cf_ip.strip()
    xff = request.headers.get("x-forwarded-for")
    if xff:
        return xff.split(",")[0].strip()
    return request.client.host if request.client else "unknown"


def _is_https_request(request: Request, settings: Settings) -> bool:
    if settings.cookie_secure == "true":
        return True
    if settings.cookie_secure == "false":
        return False
    proto = (request.headers.get("x-forwarded-proto") or request.url.scheme or "").lower()
    return proto == "https"


def _apply_security_headers(response: Response, private: bool = True) -> Response:
    response.headers["X-Robots-Tag"] = "noindex, nofollow"
    response.headers["X-Content-Type-Options"] = "nosniff"
    response.headers["X-Frame-Options"] = "DENY"
    response.headers["Referrer-Policy"] = "same-origin"
    if private:
        response.headers["Cache-Control"] = "no-store, private"
    return response


def _format_ctx(ctx_tokens: int | None) -> str:
    if not ctx_tokens:
        return "—"
    if ctx_tokens >= 1_000_000:
        val = ctx_tokens / 1_000_000.0
        return f"{val:.1f}M".replace(".0M", "M")
    if ctx_tokens >= 1000:
        return f"{ctx_tokens // 1000}K"
    return str(ctx_tokens)


def _format_price(val: float | None) -> str:
    if val is None:
        return "—"
    if val == 0:
        return "Free"
    if val < 0.1:
        return f"${val:.3f}"
    return f"${val:.2f}"


def create_app(
    settings: Settings | None = None,
    enable_background_worker: bool = True,
) -> FastAPI:
    cfg = settings or get_settings()
    init_db(cfg.db_path)
    worker = BackgroundSyncWorker(cfg)
    rate_limiter = LoginRateLimiter(max_failures=10, window_seconds=900)

    @asynccontextmanager
    async def lifespan(_app: FastAPI):
        if enable_background_worker:
            worker.start()
        try:
            yield
        finally:
            if enable_background_worker:
                worker.stop()

    app = FastAPI(title="AI Analytics — Guild Observatory", lifespan=lifespan)
    app.state.settings = cfg
    app.state.worker = worker

    templates = Jinja2Templates(directory=str(TEMPLATES_DIR))
    templates.env.filters["fmt_ctx"] = _format_ctx
    templates.env.filters["fmt_price"] = _format_price
    templates.env.filters["dev_label"] = developer_display_name

    app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")

    @app.middleware("http")
    async def auth_gate_middleware(request: Request, call_next):
        path = request.url.path
        if is_public_path(path):
            resp = await call_next(request)
            return _apply_security_headers(resp, private=(path in {"/login", "/logout"}))

        if cfg.auth_enabled:
            token = request.cookies.get(SESSION_COOKIE_NAME)
            user = verify_session_token(
                token,
                secret=cfg.session_secret,
                expected_username=cfg.auth_user,
            )
            if not user:
                wants_json = path.startswith("/api/") or "application/json" in (
                    request.headers.get("accept") or ""
                )
                if wants_json:
                    return _apply_security_headers(
                        JSONResponse({"detail": "Authentication required"}, status_code=401),
                        private=True,
                    )
                next_q = request.url.path
                if request.url.query:
                    next_q = f"{next_q}?{request.url.query}"
                return _apply_security_headers(
                    RedirectResponse(f"/login?next={quote(next_q)}", status_code=303),
                    private=True,
                )
            request.state.user = user
        else:
            request.state.user = "local"

        resp = await call_next(request)
        if path.startswith("/static/css/") or path.startswith("/static/js/"):
            resp.headers["Cache-Control"] = "no-cache, must-revalidate"
            return _apply_security_headers(resp, private=False)
        return _apply_security_headers(resp, private=not path.startswith("/static/"))

    def _ctx(request: Request, active_nav: str, page_title: str, **extra: Any) -> dict[str, Any]:
        return {
            "request": request,
            "active_nav": active_nav,
            "page_title": page_title,
            "nav_items": NAV_ITEMS,
            "guild_characters": GUILD_CHARACTERS,
            "categories": CATEGORY_LIST,
            "category_labels": CATEGORY_LABELS,
            "auth_user": getattr(request.state, "user", cfg.auth_user),
            **extra,
        }

    # --- Public Gate Routes ---

    @app.get("/robots.txt", response_class=PlainTextResponse)
    def robots_txt() -> str:
        return "User-agent: *\nDisallow: /\n"

    @app.get("/api/health")
    def api_health() -> dict[str, Any]:
        return {"ok": True, "service": "ai-analytics"}

    @app.get("/login", response_class=HTMLResponse)
    def login_page(request: Request, next: str = "/", error: str = "") -> Response:
        if cfg.auth_enabled:
            existing = verify_session_token(
                request.cookies.get(SESSION_COOKIE_NAME),
                secret=cfg.session_secret,
                expected_username=cfg.auth_user,
            )
            if existing:
                return RedirectResponse(safe_next_path(next), status_code=303)
        return templates.TemplateResponse(
            request,
            "login.html",
            {
                "next_path": safe_next_path(next),
                "error": error,
                "page_title": "Guild Vault Access",
            },
        )

    @app.post("/login")
    def login_submit(
        request: Request,
        username: str = Form(""),
        password: str = Form(""),
        next_path: str = Form("/"),
    ) -> Response:
        ip = _client_ip(request)
        if rate_limiter.is_blocked(ip):
            return templates.TemplateResponse(
                request,
                "login.html",
                {
                    "next_path": safe_next_path(next_path),
                    "error": "Too many failed attempts. Wait 15 minutes before retrying.",
                    "page_title": "Guild Vault Access",
                },
                status_code=429,
            )

        if not cfg.auth_enabled or verify_credentials(
            username, password, cfg.auth_user, cfg.auth_hash
        ):
            rate_limiter.reset(ip)
            token = create_session_token(
                cfg.auth_user or username,
                secret=cfg.session_secret or "dev-fallback",
                ttl_seconds=cfg.session_ttl_seconds,
            )
            resp = RedirectResponse(safe_next_path(next_path), status_code=303)
            resp.set_cookie(
                key=SESSION_COOKIE_NAME,
                value=token,
                max_age=cfg.session_ttl_seconds,
                httponly=True,
                samesite="lax",
                secure=_is_https_request(request, cfg),
                path="/",
            )
            return resp

        rate_limiter.record_failure(ip)
        return templates.TemplateResponse(
            request,
            "login.html",
            {
                "next_path": safe_next_path(next_path),
                "error": "Invalid guild credentials.",
                "page_title": "Guild Vault Access",
            },
            status_code=401,
        )

    @app.get("/logout")
    @app.post("/logout")
    def logout_route() -> Response:
        resp = RedirectResponse("/login", status_code=303)
        resp.delete_cookie(SESSION_COOKIE_NAME, path="/")
        return resp

    # --- Authenticated Web Pages ---

    @app.get("/", response_class=HTMLResponse)
    def overview_page(request: Request) -> Response:
        snap = query_overview_snapshot(cfg.db_path)
        return templates.TemplateResponse(
            request,
            "overview.html",
            _ctx(request, "overview", "Overview HUD", snapshot=snap),
        )

    @app.get("/leaderboards", response_class=HTMLResponse)
    def leaderboards_page(
        request: Request,
        category: str = "all",
        developer: str = "all",
        open: bool = False,
        reasoning: bool = False,
        free: bool = False,
        thin: bool = False,
        q: str = "",
        sort: str = "score",
    ) -> Response:
        rows = query_leaderboard(
            cfg.db_path,
            category=category,
            developer=developer,
            open_only=open,
            reasoning_only=reasoning,
            free_only=free,
            include_thin=thin,
            search=q,
            sort_by=sort,
            limit=250,
        )
        matrix = query_matrix(cfg.db_path, limit_models=16, limit_benchmarks=16)
        devs = sorted({r["developer"] for r in query_all_models(cfg.db_path, limit=800)})
        return templates.TemplateResponse(
            request,
            "leaderboards.html",
            _ctx(
                request,
                "leaderboards",
                "Live Rasch Rankings",
                rows=rows,
                matrix=matrix,
                developers=devs,
                filters={
                    "category": category if category in CATEGORY_LIST else "all",
                    "developer": developer,
                    "open": open,
                    "reasoning": reasoning,
                    "free": free,
                    "thin": thin,
                    "q": q,
                    "sort": sort,
                },
            ),
        )

    @app.get("/models", response_class=HTMLResponse)
    def models_explorer_page(
        request: Request,
        developer: str = "all",
        open: bool = False,
        free: bool = False,
        reasoning: bool = False,
        q: str = "",
    ) -> Response:
        models = query_all_models(
            cfg.db_path,
            developer=developer,
            search=q,
            open_only=open,
            free_only=free,
            reasoning_only=reasoning,
            limit=450,
        )
        devs = sorted({m["developer"] for m in query_all_models(cfg.db_path, limit=800)})
        default_vram = estimate_vram(70.0, "Q4_K_M (4-bit)", 16384, cfg.vram_safety_factor)
        return templates.TemplateResponse(
            request,
            "models.html",
            _ctx(
                request,
                "models",
                "Model Explorer & Hardware Lab",
                models=models,
                developers=devs,
                quants=list(QUANT_BYTES_PER_PARAM.keys()),
                default_vram=default_vram,
                filters={
                    "developer": developer,
                    "open": open,
                    "free": free,
                    "reasoning": reasoning,
                    "q": q,
                },
            ),
        )

    @app.get("/models/{dev}/{slug}", response_class=HTMLResponse)
    def model_detail_page(request: Request, dev: str, slug: str) -> Response:
        detail = query_model_detail(cfg.db_path, slug)
        if not detail:
            return HTMLResponse("Model not found", status_code=404)
        vram_info = (
            estimate_vram(detail["params_b"], "Q4_K_M (4-bit)", 16384, cfg.vram_safety_factor)
            if detail.get("params_b")
            else None
        )
        return templates.TemplateResponse(
            request,
            "model_detail.html",
            _ctx(
                request,
                "models",
                detail["name"],
                model=detail,
                vram_info=vram_info,
            ),
        )

    @app.get("/compare", response_class=HTMLResponse)
    def compare_page(request: Request, models: str = "") -> Response:
        board = query_leaderboard(cfg.db_path, category="all", include_thin=False, limit=120)
        catalog = board + [m for m in query_all_models(cfg.db_path, limit=300) if not any(b["slug"] == m["slug"] for b in board)]
        slugs = [s.strip() for s in models.split(",") if s.strip()][:3]
        if not slugs:
            slugs = [m["slug"] for m in (board or catalog)[:3]]
        selected = [d for d in (query_model_detail(cfg.db_path, s) for s in slugs) if d]
        radar_cats = ["coding", "reasoning", "math", "science", "chat", "vision", "long_context"]
        return templates.TemplateResponse(
            request,
            "compare.html",
            _ctx(
                request,
                "compare",
                "Compare Models",
                catalog=catalog[:250],
                selected=selected,
                radar_cats=radar_cats,
            ),
        )

    @app.get("/releases", response_class=HTMLResponse)
    def releases_page(request: Request, developer: str = "all", source: str = "all") -> Response:
        events = query_news(cfg.db_path, developer=developer, source=source, limit=120)
        devs = sorted({e["developer"] for e in query_news(cfg.db_path, limit=250)})
        return templates.TemplateResponse(
            request,
            "releases.html",
            _ctx(
                request,
                "releases",
                "Releases & Intelligence Feed",
                events=events,
                developers=devs,
                filters={"developer": developer, "source": source},
            ),
        )

    @app.get("/analytics", response_class=HTMLResponse)
    def analytics_page(request: Request) -> Response:
        all_models = query_all_models(cfg.db_path, limit=800)
        analytics = compute_analytics_summary(all_models)
        board = query_leaderboard(cfg.db_path, category="all", include_thin=False, limit=30)
        top_c = float(analytics.get("top_closed_score") or 1.0)
        top_o = float(analytics.get("top_open_score") or 0.0)
        open_parity_pct = round(min(100.0, (top_o / max(top_c, 1.0)) * 100.0), 1)
        return templates.TemplateResponse(
            request,
            "analytics.html",
            _ctx(
                request,
                "analytics",
                "3D Terrain & Trends",
                analytics=analytics,
                board=board,
                open_parity_pct=open_parity_pct,
                hex_domains=["coding", "reasoning", "math", "science", "chat", "vision", "long_context"],
            ),
        )

    @app.get("/subscriptions", response_class=HTMLResponse)
    def subscriptions_page(request: Request, tier: str = "all") -> Response:
        plans = load_plans()
        enriched = []
        for p in plans:
            if tier != "all" and p.get("tier") != tier:
                continue
            char = character_by_id(p.get("character_id", "todd"))
            enriched.append({**p, "character": char})
        return templates.TemplateResponse(
            request,
            "subscriptions.html",
            _ctx(request, "subscriptions", "Plans & Subscriptions", plans=enriched, tier=tier),
        )

    @app.get("/optimizer", response_class=HTMLResponse)
    def optimizer_page(
        request: Request,
        preset: str = "daily_coding",
        messages_per_day: float | None = None,
        input_tokens: float | None = None,
        output_tokens: float | None = None,
        cache_hit: float | None = None,
    ) -> Response:
        base = USAGE_PRESETS.get(preset, USAGE_PRESETS["daily_coding"])
        workload = WorkloadProfile(
            messages_per_day=messages_per_day if messages_per_day is not None else base["messages_per_day"],
            input_tokens_per_msg=input_tokens if input_tokens is not None else base["input_tokens_per_msg"],
            output_tokens_per_msg=output_tokens if output_tokens is not None else base["output_tokens_per_msg"],
            cache_hit_ratio=cache_hit if cache_hit is not None else base["cache_hit_ratio"],
        )
        models = query_all_models(cfg.db_path, limit=600)
        by_slug = {m["slug"]: m for m in models}
        result = evaluate_plans(workload, load_plans(), by_slug, models_list=models)
        plans = result["plans"]
        fitting = [p for p in plans if p["fits_within_cap"]] or plans
        paid_fitting = [p for p in fitting if p["effective_monthly_cost"] > 0] or fitting
        best_overall = max(
            paid_fitting,
            key=lambda p: p["capability_score"] - p["effective_monthly_cost"] * 0.08,
        ) if paid_fitting else None
        perf_pool = [
            p
            for p in plans
            if not best_overall or (p["provider"], p["plan_name"]) != (best_overall["provider"], best_overall["plan_name"])
        ] or plans
        best_perf = max(
            perf_pool,
            key=lambda p: (
                p["capability_score"],
                1 if p["fits_within_cap"] else 0,
                1 if p.get("tier") == "power" else 0,
                -p["utilization_pct"],
            ),
        ) if perf_pool else None
        best_value = min(fitting, key=lambda p: (p["effective_monthly_cost"], -p["capability_score"])) if fitting else best_overall
        return templates.TemplateResponse(
            request,
            "optimizer.html",
            _ctx(
                request,
                "optimizer",
                "Plan Cost Optimizer",
                presets=USAGE_PRESETS,
                active_preset=preset,
                result=result,
                shootout={
                    "overall": best_overall,
                    "performance": best_perf,
                    "value": best_value,
                },
            ),
        )

    @app.get("/settings", response_class=HTMLResponse)
    def settings_page(request: Request) -> Response:
        with connect(cfg.db_path) as conn:
            runs = [
                dict(r)
                for r in conn.execute("SELECT * FROM sync_runs ORDER BY id DESC LIMIT 15").fetchall()
            ]
        snap = query_overview_snapshot(cfg.db_path)
        return templates.TemplateResponse(
            request,
            "settings.html",
            _ctx(
                request,
                "settings",
                "System & Telemetry",
                sync_runs=runs,
                snapshot=snap,
                worker_status=worker.last_status,
                worker_error=worker.last_error,
                config_info={
                    "port": cfg.port,
                    "db_path": str(cfg.db_path),
                    "sync_interval_minutes": cfg.sync_interval_minutes,
                    "rasch_min_benchmarks": cfg.rasch_min_benchmarks,
                    "vram_safety_factor": cfg.vram_safety_factor,
                    "auth_user": cfg.auth_user,
                },
            ),
        )

    # --- Badge SVG ---

    @app.get("/badge/{dev}/{slug}.svg")
    def model_badge_svg(dev: str, slug: str) -> Response:
        detail = query_model_detail(cfg.db_path, slug)
        if not detail:
            return PlainTextResponse("Not Found", status_code=404)
        label = detail["name"][:28]
        score = f"{detail['overall_score']:.1f}" if detail.get("overall_score") else "unscored"
        accent = detail["character"]["accent"]
        left_w = max(80, len(label) * 7 + 18)
        right_w = 72
        total_w = left_w + right_w
        svg = (
            f'<svg xmlns="http://www.w3.org/2000/svg" width="{total_w}" height="24" role="img" aria-label="{label}: {score}">'
            f'<rect width="{left_w}" height="24" rx="4" fill="#18181b"/>'
            f'<rect x="{left_w}" width="{right_w}" height="24" rx="4" fill="{accent}"/>'
            f'<text x="10" y="16" fill="#f4f4f5" font-family="Inter,sans-serif" font-size="11" font-weight="600">{label}</text>'
            f'<text x="{left_w + right_w/2}" y="16" text-anchor="middle" fill="#09090b" font-family="JetBrains Mono,monospace" font-size="11" font-weight="700">{score}</text>'
            f"</svg>"
        )
        return Response(content=svg, media_type="image/svg+xml")

    # --- JSON APIs ---

    @app.get("/api/overview")
    def api_overview() -> dict[str, Any]:
        return query_overview_snapshot(cfg.db_path)

    @app.get("/api/leaderboards")
    def api_leaderboards(
        category: str = "all",
        developer: str = "all",
        open: bool = False,
        reasoning: bool = False,
        free: bool = False,
        thin: bool = False,
        q: str = "",
        max_price: float | None = None,
        min_ctx: int | None = None,
        sort: str = "score",
        limit: int = Query(200, ge=1, le=500),
    ) -> dict[str, Any]:
        rows = query_leaderboard(
            cfg.db_path,
            category=category,
            developer=developer,
            open_only=open,
            reasoning_only=reasoning,
            free_only=free,
            include_thin=thin,
            search=q,
            max_price=max_price,
            min_ctx=min_ctx,
            sort_by=sort,
            limit=limit,
        )
        return {"category": category, "count": len(rows), "items": rows}

    @app.get("/api/models")
    def api_models(
        developer: str = "all",
        q: str = "",
        open: bool = False,
        free: bool = False,
        reasoning: bool = False,
        limit: int = Query(450, ge=1, le=800),
    ) -> dict[str, Any]:
        rows = query_all_models(
            cfg.db_path,
            developer=developer,
            search=q,
            open_only=open,
            free_only=free,
            reasoning_only=reasoning,
            limit=limit,
        )
        return {"count": len(rows), "items": rows}

    @app.get("/api/models/{slug}")
    def api_model_detail(slug: str) -> Response:
        detail = query_model_detail(cfg.db_path, slug)
        if not detail:
            return JSONResponse({"detail": "Model not found"}, status_code=404)
        return JSONResponse(detail)

    @app.get("/api/compare")
    def api_compare(models: str = "") -> dict[str, Any]:
        slugs = [s.strip() for s in models.split(",") if s.strip()][:3]
        details = [d for d in (query_model_detail(cfg.db_path, s) for s in slugs) if d]
        return {"count": len(details), "items": details}

    @app.get("/api/matrix")
    def api_matrix(limit_models: int = 18, limit_benchmarks: int = 18) -> dict[str, Any]:
        return query_matrix(cfg.db_path, limit_models=limit_models, limit_benchmarks=limit_benchmarks)

    @app.get("/api/news")
    def api_news(developer: str = "all", source: str = "all", limit: int = 80) -> dict[str, Any]:
        items = query_news(cfg.db_path, developer=developer, source=source, limit=limit)
        return {"count": len(items), "items": items}

    @app.get("/api/analytics")
    def api_analytics() -> dict[str, Any]:
        all_models = query_all_models(cfg.db_path, limit=800)
        return compute_analytics_summary(all_models)

    @app.get("/api/vram")
    def api_vram(
        params_b: float = Query(70.0, ge=0.5, le=2000.0),
        quant: str = "Q4_K_M (4-bit)",
        context_tokens: int = Query(16384, ge=512, le=2_000_000),
    ) -> dict[str, Any]:
        res = estimate_vram(
            params_b=params_b,
            quant_label=quant,
            context_tokens=context_tokens,
            safety_factor=cfg.vram_safety_factor,
        )
        return res.__dict__

    @app.get("/api/plans")
    def api_plans() -> dict[str, Any]:
        plans = load_plans()
        return {"count": len(plans), "plans": plans}

    @app.get("/api/optimizer")
    def api_optimizer(
        messages_per_day: float = 45,
        input_tokens: float = 8000,
        output_tokens: float = 1600,
        cache_hit: float = 0.55,
    ) -> dict[str, Any]:
        workload = WorkloadProfile(
            messages_per_day=messages_per_day,
            input_tokens_per_msg=input_tokens,
            output_tokens_per_msg=output_tokens,
            cache_hit_ratio=cache_hit,
        )
        models = query_all_models(cfg.db_path, limit=600)
        by_slug = {m["slug"]: m for m in models}
        return evaluate_plans(workload, load_plans(), by_slug, models_list=models)

    @app.post("/api/sync")
    def api_sync() -> dict[str, Any]:
        summary = run_full_sync(cfg, include_rss=False)
        return {"ok": True, "summary": summary}

    @app.post("/api/rescore")
    def api_rescore() -> dict[str, Any]:
        init_db(cfg.db_path)
        with connect(cfg.db_path) as conn:
            summary = recompute_scores(conn, cfg)
        return {"ok": True, "summary": summary}

    return app
