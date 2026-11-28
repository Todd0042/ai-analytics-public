"""Releases & news event builder (derived from live releases, price shifts, and optional RSS)."""

from __future__ import annotations

import hashlib
import xml.etree.ElementTree as ET
from datetime import datetime, timezone
from typing import Any

import httpx

from ai_analytics.core.guild import character_for_developer, developer_display_name

LAB_RSS_FEEDS: tuple[tuple[str, str, str], ...] = (
    ("openai", "OpenAI Blog", "https://openai.com/news/rss.xml"),
    ("google", "Google DeepMind Blog", "https://deepmind.google/blog/rss.xml"),
    ("anthropic", "Anthropic News", "https://www.anthropic.com/news/rss.xml"),
)


def derive_catalog_news(
    models: list[dict[str, Any]],
    price_drops: list[dict[str, Any]] | None = None,
) -> list[dict[str, Any]]:
    """Generate structured release and price-drop timeline events from catalog state."""
    events: list[dict[str, Any]] = []
    # Top 40 newest released models with valid release_date
    dated = [m for m in models if m.get("release_date")]
    dated.sort(key=lambda m: (str(m.get("release_date") or ""), float(m.get("overall_score") or 0.0)), reverse=True)

    for m in dated[:60]:
        dev = m["developer"]
        char = character_for_developer(dev)
        score_txt = f" — Rasch {m['overall_score']:.1f}" if m.get("overall_score") else ""
        price_txt = (
            "Free / Open route"
            if m.get("is_free")
            else (
                f"${m['input_price_per_m']:.2f}/${m['output_price_per_m']:.2f} per 1M"
                if m.get("input_price_per_m") is not None and m.get("output_price_per_m") is not None
                else "Closed / Research weights"
            )
        )
        events.append(
            {
                "external_id": f"release:{m['slug']}",
                "developer": dev,
                "character_id": char.id,
                "title": f"{developer_display_name(dev)} released {m['name']}",
                "summary": f"{price_txt}{score_txt}. Guarded by {char.name} ({char.role}).",
                "url": f"/models/{dev}/{m['slug']}",
                "source": "openrouter_release" if m.get("openrouter_id") else "epoch_update",
                "published_at": str(m["release_date"]),
                "model_slug": m["slug"],
            }
        )

    for drop in price_drops or []:
        dev = drop["developer"]
        char = character_for_developer(dev)
        events.append(
            {
                "external_id": f"price:{drop['slug']}:{drop['recorded_at']}",
                "developer": dev,
                "character_id": char.id,
                "title": f"Price Shift: {drop['name']} ({drop['old_price']:.2f} -> {drop['new_price']:.2f} $/1M)",
                "summary": f"Observed API pricing update recorded during telemetry sync.",
                "url": f"/models/{dev}/{drop['slug']}",
                "source": "price_drop",
                "published_at": str(drop["recorded_at"])[:10],
                "model_slug": drop["slug"],
            }
        )

    return events


def fetch_rss_news(timeout: float = 8.0) -> list[dict[str, Any]]:
    """Best-effort RSS/Atom pull from major lab engineering blogs; never fatal on HTTP block."""
    events: list[dict[str, Any]] = []
    for dev, feed_name, url in LAB_RSS_FEEDS:
        char = character_for_developer(dev)
        try:
            resp = httpx.get(
                url,
                timeout=timeout,
                follow_redirects=True,
                headers={"User-Agent": "ai-analytics-observatory/0.1"},
            )
            if resp.status_code >= 400:
                continue
            root = ET.fromstring(resp.content)
        except Exception:
            continue

        items = root.findall(".//item")[:10]
        for item in items:
            title = (item.findtext("title") or "").strip()
            link = (item.findtext("link") or "").strip()
            pub_raw = (item.findtext("pubDate") or "").strip()
            desc = (item.findtext("description") or "").strip()
            if not title:
                continue
            pub_date = datetime.now(timezone.utc).strftime("%Y-%m-%d")
            if pub_raw:
                for fmt in ("%a, %d %b %Y %H:%M:%S %z", "%a, %d %b %Y %H:%M:%S %Z"):
                    try:
                        pub_date = datetime.strptime(pub_raw, fmt).strftime("%Y-%m-%d")
                        break
                    except ValueError:
                        continue
            digest = hashlib.sha256(f"{dev}:{title}:{link}".encode("utf-8")).hexdigest()[:16]
            events.append(
                {
                    "external_id": f"rss:{dev}:{digest}",
                    "developer": dev,
                    "character_id": char.id,
                    "title": title,
                    "summary": desc[:240],
                    "url": link,
                    "source": "changelog",
                    "published_at": pub_date,
                    "model_slug": None,
                }
            )
    return events
