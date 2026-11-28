"""OpenRouter catalog & pricing ingestor."""

from __future__ import annotations

import json
import re
from datetime import datetime, timezone
from typing import Any

import httpx

from ai_analytics.core.guild import character_for_developer, normalize_developer

_PARAM_RE = re.compile(r"(?:^|[-_/:\s])(\d+(?:\.\d+)?)\s*([bm])(?:[-_/:\s]|$)", re.IGNORECASE)
_MOE_RE = re.compile(r"(\d+(?:\.\d+)?)b[-_ ]*a(\d+(?:\.\d+)?)b", re.IGNORECASE)


def slugify(raw: str) -> str:
    clean = re.sub(r"[^a-z0-9]+", "-", (raw or "").strip().lower()).strip("-")
    return clean or "unknown-model"


def canonical_match_key(raw: str) -> str:
    text = (raw or "").strip().lower()
    if ":" in text and re.match(r"^[a-z0-9 ._-]+:\s", text):
        text = text.split(": ", 1)[1]
    text = re.sub(r":(free|beta|extended|thinking|batch|exacto|nitro|floor)$", "", text)
    text = text.replace("(free)", "").replace("preview", "").strip()
    return re.sub(r"[^a-z0-9]+", "", text)


def loose_match_key(raw: str) -> str:
    text = (raw or "").strip().lower()
    if ":" in text and re.match(r"^[a-z0-9 ._-]+:\s", text):
        text = text.split(": ", 1)[1]
    text = re.sub(r":(free|beta|extended|thinking|batch|exacto|nitro|floor)$", "", text)
    text = re.sub(r"[-_ ](202\d{5}|202\d-\d{2}-\d{2}|high|medium|low|xhigh|minimal|thinking-\d+k?)$", "", text)
    return re.sub(r"[^a-z0-9]+", "", text)


def parse_params_b(text: str) -> tuple[float | None, float | None]:
    moe = _MOE_RE.search(text)
    if moe:
        return float(moe.group(1)), float(moe.group(2))
    m = _PARAM_RE.search(text)
    if not m:
        return None, None
    val = float(m.group(1))
    unit = m.group(2).lower()
    if unit == "m":
        val = round(val / 1000.0, 3)
    return val, None


def _to_per_million(raw_val: Any) -> float | None:
    if raw_val is None or raw_val == "":
        return None
    try:
        val = float(raw_val)
    except (TypeError, ValueError):
        return None
    if val < 0:
        return None
    return round(val * 1_000_000.0, 4)


def parse_openrouter_models(raw_items: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """
    Normalize OpenRouter `/api/v1/models` payload entries.
    Suppresses duplicate `:batch` rows and collapses `:free` siblings into `has_free_variant=True`
    on the canonical paid model when both exist.
    """
    free_base_ids: set[str] = set()
    by_id: dict[str, dict[str, Any]] = {}
    for item in raw_items:
        or_id = str(item.get("id") or "")
        if not or_id:
            continue
        if or_id.endswith(":batch"):
            continue
        if or_id.endswith(":free"):
            free_base_ids.add(or_id[:-5])
        by_id[or_id] = item

    parsed: list[dict[str, Any]] = []
    seen_slugs: dict[str, str] = {}
    for or_id, item in by_id.items():
        is_free_variant = or_id.endswith(":free")
        base_id = or_id[:-5] if is_free_variant else or_id
        # Collapse :free row onto canonical model if paid version exists in catalog
        if is_free_variant and base_id in by_id:
            continue

        raw_dev = or_id.split("/", 1)[0] if "/" in or_id else "openrouter"
        developer = normalize_developer(raw_dev)
        char = character_for_developer(developer)
        tail = base_id.split("/", 1)[1] if "/" in base_id else base_id
        slug = slugify(tail)
        if slug in seen_slugs and seen_slugs[slug] != or_id:
            slug = f"{slugify(developer)}-{slug}"
        seen_slugs[slug] = or_id

        name = str(item.get("name") or tail).strip()
        if ": " in name:
            prefix, rest = name.split(": ", 1)
            if len(prefix) < 28:
                name = rest.strip()

        pricing = item.get("pricing") or {}
        in_p = _to_per_million(pricing.get("prompt"))
        out_p = _to_per_million(pricing.get("completion"))
        cache_p = _to_per_million(pricing.get("input_cache_read"))
        if in_p is not None and out_p is not None:
            blended_p = round((3.0 * in_p + out_p) / 4.0, 4)
        else:
            blended_p = None

        is_free = is_free_variant or (in_p == 0.0 and out_p == 0.0)
        has_free_variant = is_free or (base_id in free_base_ids)

        arch = item.get("architecture") or {}
        input_mods = arch.get("input_modalities") or []
        output_mods = arch.get("output_modalities") or []
        modalities = sorted({*(str(x) for x in input_mods), *(str(x) for x in output_mods)})
        supported_params = list(item.get("supported_parameters") or [])
        is_reasoning = bool(
            "reasoning" in supported_params
            or "include_reasoning" in supported_params
            or pricing.get("internal_reasoning")
            or item.get("reasoning")
            or any(tok in tail.lower() for tok in ("thinking", "reasoner", "-r1", "o1", "o3", "o4"))
        )

        hf_id = str(item.get("hugging_face_id") or "")
        is_open = bool(
            hf_id
            or developer in {"deepseek", "qwen", "meta-llama", "mistralai"}
            and any(k in tail.lower() for k in ("llama", "qwen", "deepseek", "mistral", "mixtral", "gemma", "glm", "kimi", "oss"))
        )
        # Refine open-weights: proprietary flagship prefixes remain closed unless hf_id exists
        if developer in {"anthropic", "openai", "x-ai"} and not hf_id:
            if "gpt-oss" not in tail.lower():
                is_open = False

        params_b, active_params_b = parse_params_b(f"{tail} {name} {hf_id}")
        created_ts = item.get("created")
        release_date = None
        if isinstance(created_ts, (int, float)) and created_ts > 1_000_000_000:
            try:
                release_date = datetime.fromtimestamp(float(created_ts), timezone.utc).strftime("%Y-%m-%d")
            except (OSError, OverflowError, ValueError):
                release_date = None

        top_provider = item.get("top_provider") or {}
        max_out = int(top_provider.get("max_completion_tokens") or 0)
        ctx = int(item.get("context_length") or top_provider.get("context_length") or 0)

        parsed.append(
            {
                "slug": slug,
                "openrouter_id": or_id,
                "developer": developer,
                "name": name,
                "canonical_slug": str(item.get("canonical_slug") or base_id),
                "character_id": char.id,
                "description": str(item.get("description") or "").strip(),
                "architecture_json": json.dumps(arch),
                "modalities_json": json.dumps(modalities),
                "supported_params_json": json.dumps(supported_params),
                "context_length": ctx,
                "max_output_tokens": max_out,
                "input_price_per_m": in_p,
                "output_price_per_m": out_p,
                "blended_price_per_m": blended_p,
                "cache_read_price_per_m": cache_p,
                "is_open_weights": 1 if is_open else 0,
                "is_reasoning": 1 if is_reasoning else 0,
                "is_free": 1 if is_free else 0,
                "has_free_variant": 1 if has_free_variant else 0,
                "params_b": params_b,
                "active_params_b": active_params_b,
                "hf_id": hf_id,
                "release_date": release_date,
                "created_ts": int(created_ts) if isinstance(created_ts, (int, float)) else None,
                "match_key": canonical_match_key(name),
                "tail_match_key": canonical_match_key(tail),
            }
        )

    return parsed


def fetch_openrouter_models(
    url: str = "https://openrouter.ai/api/v1/models",
    timeout: float = 30.0,
) -> list[dict[str, Any]]:
    resp = httpx.get(url, timeout=timeout, follow_redirects=True)
    resp.raise_for_status()
    payload = resp.json()
    raw = payload.get("data") or []
    return parse_openrouter_models(raw)
