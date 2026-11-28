"""Typer CLI for AI Analytics — Guild Observatory."""

from __future__ import annotations

from typing import Optional

import typer
from rich.console import Console
from rich.table import Table

from ai_analytics.core.auth import hash_password
from ai_analytics.core.config import get_settings
from ai_analytics.ingest.pipeline import recompute_scores, run_full_sync
from ai_analytics.ingest.plans import load_plans
from ai_analytics.scoring.optimizer import USAGE_PRESETS, WorkloadProfile, evaluate_plans
from ai_analytics.scoring.rasch import CATEGORY_LIST
from ai_analytics.storage.db import connect, init_db
from ai_analytics.web.queries import query_all_models, query_leaderboard, query_model_detail

app = typer.Typer(
    name="ai-analytics",
    help="AI Analytics — Guild Observatory CLI & Web Launcher",
    no_args_is_help=True,
)
console = Console()


@app.command()
def sync(include_rss: bool = typer.Option(True, help="Also pull optional lab RSS changelogs")) -> None:
    """Ingest live OpenRouter catalog, Epoch AI benchmarks, and news into SQLite."""
    settings = get_settings()
    console.print("[cyan]Syncing OpenRouter & Epoch AI datasets...[/cyan]")
    summary = run_full_sync(settings, include_rss=include_rss)
    table = Table(title="Sync Complete")
    table.add_column("Metric", style="bold")
    table.add_column("Value", style="green")
    for k, v in summary.items():
        table.add_row(str(k), str(v))
    console.print(table)


@app.command()
def score() -> None:
    """Recompute 1PL Rasch capability scores, category ranks, and Pareto frontier."""
    settings = get_settings()
    init_db(settings.db_path)
    with connect(settings.db_path) as conn:
        summary = recompute_scores(conn, settings)
    console.print(f"[green]Scored:[/green] {summary}")


@app.command()
def leaderboard(
    category: str = typer.Option("all", help=f"One of: {', '.join(CATEGORY_LIST)}"),
    open_only: bool = typer.Option(False, "--open", help="Only open-weights models"),
    free_only: bool = typer.Option(False, "--free", help="Only models with free route"),
    include_thin: bool = typer.Option(False, "--thin", help="Include <3 benchmark models"),
    limit: int = typer.Option(20, help="Rows to display"),
) -> None:
    """Print ranked Rasch capability leaderboard in the terminal."""
    settings = get_settings()
    rows = query_leaderboard(
        settings.db_path,
        category=category,
        open_only=open_only,
        free_only=free_only,
        include_thin=include_thin,
        limit=limit,
    )
    table = Table(title=f"Guild Leaderboard — {category.upper()}")
    table.add_column("#", style="dim", width=4)
    table.add_column("Model", style="bold")
    table.add_column("Guardian", style="cyan")
    table.add_column("Score", justify="right", style="green")
    table.add_column("95% CI", justify="right")
    table.add_column("In/Out $/1M", justify="right")
    table.add_column("Benchmarks", justify="right")
    for r in rows:
        in_p = f"${r['input_price_per_m']:.2f}" if r.get("input_price_per_m") is not None else "—"
        out_p = f"${r['output_price_per_m']:.2f}" if r.get("output_price_per_m") is not None else "—"
        ci = (
            f"{r['active_ci_low']:.1f}–{r['active_ci_high']:.1f}"
            if r.get("active_ci_low") is not None
            else "—"
        )
        star = " ★" if r.get("is_pareto_frontier") else ""
        table.add_row(
            str(r["display_rank"]),
            f"{r['name']}{star}",
            f"{r['character']['name']} ({r['developer_label']})",
            f"{r['active_score']:.1f}",
            ci,
            f"{in_p} / {out_p}",
            str(r["active_benchmark_count"]),
        )
    console.print(table)


@app.command()
def compare(slugs: list[str] = typer.Argument(..., help="2-3 model slugs to compare")) -> None:
    """Compare models side-by-side by slug."""
    settings = get_settings()
    details = [query_model_detail(settings.db_path, s) for s in slugs[:3]]
    found = [d for d in details if d]
    if not found:
        console.print("[red]No matching model slugs found in local DB.[/red]")
        raise typer.Exit(1)

    table = Table(title="Model Comparison")
    table.add_column("Metric", style="bold")
    for d in found:
        table.add_column(f"{d['name']}\n({d['character']['name']})")
    metrics = [
        ("Developer", lambda d: d["developer_label"]),
        ("Rasch Score", lambda d: f"{d['overall_score']:.1f}" if d.get("overall_score") else "—"),
        ("Epoch ECI", lambda d: f"{d['eci_score']:.1f}" if d.get("eci_score") else "—"),
        ("Context", lambda d: f"{(d.get('context_length') or 0):,}"),
        ("Blended $/1M", lambda d: f"${d['blended_price_per_m']:.2f}" if d.get("blended_price_per_m") is not None else "—"),
        ("Open Weights", lambda d: "Yes" if d["is_open_weights"] else "No"),
        ("Benchmarks", lambda d: str(d.get("benchmark_count") or 0)),
    ]
    for label, fn in metrics:
        table.add_row(label, *[fn(d) for d in found])
    console.print(table)


@app.command()
def optimize(
    preset: str = typer.Option("daily_coding", help=f"Preset: {', '.join(USAGE_PRESETS)}"),
    messages_per_day: Optional[float] = typer.Option(None),
) -> None:
    """Evaluate Subscriptions vs Pay-as-you-go API vs Local GPU ($0)."""
    settings = get_settings()
    cfg = USAGE_PRESETS.get(preset, USAGE_PRESETS["daily_coding"])
    workload = WorkloadProfile(
        messages_per_day=messages_per_day if messages_per_day is not None else cfg["messages_per_day"],
        input_tokens_per_msg=cfg["input_tokens_per_msg"],
        output_tokens_per_msg=cfg["output_tokens_per_msg"],
        cache_hit_ratio=cfg["cache_hit_ratio"],
    )
    models = query_all_models(settings.db_path, limit=500)
    by_slug = {m["slug"]: m for m in models}
    res = evaluate_plans(workload, load_plans(), by_slug, models_list=models)
    console.print(f"[bold green]Best Recommendation:[/bold green] {res['recommendation']}")
    if res["savings_note"]:
        console.print(f"[cyan]{res['savings_note']}[/cyan]")

    table = Table(title="Top Ranked Plans")
    table.add_column("Provider / Plan")
    table.add_column("Effective $/mo", justify="right")
    table.add_column("Cap Fit")
    table.add_column("Est. Cap Score", justify="right")
    for p in res["plans"][:10]:
        table.add_row(
            f"{p['provider']} — {p['plan_name']}",
            f"${p['effective_monthly_cost']:.2f}",
            "Fits" if p["fits_within_cap"] else f"Over ({p['utilization_pct']}%)",
            f"{p['capability_score']:.1f}",
        )
    console.print(table)


@app.command("hash-password")
def hash_pw_cmd(password: str = typer.Option(..., prompt=True, hide_input=True)) -> None:
    """Print a salted scrypt hash suitable for AI_ANALYTICS_AUTH_HASH."""
    console.print(hash_password(password))


@app.command()
def web(
    host: str = typer.Option("127.0.0.1"),
    port: int = typer.Option(8020),
    reload: bool = typer.Option(False),
) -> None:
    """Start the FastAPI Guild Observatory web server."""
    import uvicorn

    uvicorn.run(
        "ai_analytics.web.server:create_app",
        factory=True,
        host=host,
        port=port,
        reload=reload,
    )


if __name__ == "__main__":
    app()
