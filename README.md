# AI Analytics — Guild Observatory

A live AI model intelligence observatory, leaderboard, value-frontier tracker, VRAM calculator, subscription optimizer, and CLI — modeled after LetsVibe's layered Python/FastAPI/SQLite architecture and themed around a 10-character JRPG Guild cast.

## Quick Start

```bash
# Sync OpenRouter catalog, Epoch AI benchmarks, and news feeds
.venv/bin/ai-analytics sync

# Compute 1PL Rasch capability ratings, efficiency, and release timelines
.venv/bin/ai-analytics score

# Launch the web observatory on 127.0.0.1:8020
.venv/bin/ai-analytics web
```

## CLI Commands

- `ai-analytics sync` — ingest live OpenRouter models/pricing, Epoch AI benchmark ZIP, and lab changelogs
- `ai-analytics score` — recompute 1PL Rasch difficulty/theta ratings, confidence intervals, efficiency frontier, and trend slopes
- `ai-analytics leaderboard [--category all|coding|reasoning|math|science|chat|vision|long_context]` — inspect top models in the terminal
- `ai-analytics compare <slug1> <slug2> [<slug3>]` — side-by-side capability and price comparison
- `ai-analytics optimize --preset ...` — evaluate subscriptions vs pay-as-you-go API vs Local GPU ($0)
- `ai-analytics web` — start FastAPI UI + background sync daemon (locked behind login gate)

## License

Copyright (c) 2026 [Todd0042](https://github.com/Todd0042). Source-available under the **[PolyForm Noncommercial License 1.0.0](LICENSE)**: free for personal, hobby, educational, research and nonprofit use. Commercial use (inside a company, in a paid product or service, or for profit) requires a separate license from [Todd0042](https://github.com/Todd0042). Third-party components keep their own licenses.
