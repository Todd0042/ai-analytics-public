"""10-character JRPG Guild roster & developer/lab mapping (5F / 5M)."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class GuildCharacter:
    id: str
    name: str
    gender: str
    role: str
    guild_faction: str
    primary_dev: str
    aliases: tuple[str, ...]
    accent: str
    emblem: str
    tagline: str
    avatar_url: str
    avatar_sm_url: str


GUILD_CHARACTERS: tuple[GuildCharacter, ...] = (
    GuildCharacter(
        id="adriana",
        name="Adriana",
        gender="female",
        role="Astral Seer",
        guild_faction="Anthropic Citadel",
        primary_dev="anthropic",
        aliases=("anthropic", "claude"),
        accent="#d97757",
        emblem="✦",
        tagline="Charts deep-horizon reasoning and deliberate constitutional craft.",
        avatar_url="/static/avatars/adriana.webp",
        avatar_sm_url="/static/avatars/adriana_sm.webp",
    ),
    GuildCharacter(
        id="marcus",
        name="Marcus",
        gender="male",
        role="Arcane Tactician",
        guild_faction="OpenAI Directorate",
        primary_dev="openai",
        aliases=("openai", "oai"),
        accent="#10a37f",
        emblem="◈",
        tagline="Commands high-tempo multimodal and reasoning vanguard models.",
        avatar_url="/static/avatars/marcus.webp",
        avatar_sm_url="/static/avatars/marcus_sm.webp",
    ),
    GuildCharacter(
        id="sarah",
        name="Sarah",
        gender="female",
        role="Starweaver Scholar",
        guild_faction="Google DeepMind Observatory",
        primary_dev="google",
        aliases=("google", "deepmind", "google deepmind", "gemini"),
        accent="#4285f4",
        emblem="✶",
        tagline="Weaves million-token constellations across Gemini & Gemma.",
        avatar_url="/static/avatars/sarah.webp",
        avatar_sm_url="/static/avatars/sarah_sm.webp",
    ),
    GuildCharacter(
        id="todd",
        name="Todd",
        gender="male",
        role="Clockwork Artificer",
        guild_faction="DeepSeek & Open-Weights Forge",
        primary_dev="deepseek",
        aliases=("deepseek", "deepseek-ai", "nousresearch", "openrouter", "thinkingmachines"),
        accent="#38bdf8",
        emblem="⚒",
        tagline="Armed with an enchanted 10mm wrench, tuning frontier open weights for zero-waste performance.",
        avatar_url="/static/avatars/todd.webp",
        avatar_sm_url="/static/avatars/todd_sm.webp",
    ),
    GuildCharacter(
        id="sophia",
        name="Sophia",
        gender="female",
        role="Horizon Ranger",
        guild_faction="xAI Frontier Watch",
        primary_dev="x-ai",
        aliases=("x-ai", "xai", "grok"),
        accent="#a855f7",
        emblem="⟡",
        tagline="Tracks rapid signal shifts across Grok reasoning releases.",
        avatar_url="/static/avatars/sophia.webp",
        avatar_sm_url="/static/avatars/sophia_sm.webp",
    ),
    GuildCharacter(
        id="eli",
        name="Eli",
        gender="male",
        role="Storm Vanguard",
        guild_faction="Alibaba · Qwen Squadron",
        primary_dev="qwen",
        aliases=("qwen", "alibaba", "alibaba cloud", "tongyi"),
        accent="#06b6d4",
        emblem="⚡",
        tagline="Spearheads coding and dense-MoE open-weight strikes.",
        avatar_url="/static/avatars/eli.webp",
        avatar_sm_url="/static/avatars/eli_sm.webp",
    ),
    GuildCharacter(
        id="clara",
        name="Clara",
        gender="female",
        role="Elder Chronomancer",
        guild_faction="Moonshot · Kimi Archive",
        primary_dev="moonshotai",
        aliases=("moonshotai", "moonshot", "kimi", "minimax"),
        accent="#c084fc",
        emblem="⌛",
        tagline="Distills vast memory spans and agentic context windows.",
        avatar_url="/static/avatars/clara.webp",
        avatar_sm_url="/static/avatars/clara_sm.webp",
    ),
    GuildCharacter(
        id="cole",
        name="Cole",
        gender="male",
        role="Master Architect",
        guild_faction="Z.ai · GLM Guildhall",
        primary_dev="z-ai",
        aliases=("z-ai", "zai", "zhipu", "glm", "stepfun", "baidu", "bytedance-seed"),
        accent="#f59e0b",
        emblem="📐",
        tagline="Blueprints structured tool-use, planning, and civic code systems.",
        avatar_url="/static/avatars/cole.webp",
        avatar_sm_url="/static/avatars/cole_sm.webp",
    ),
    GuildCharacter(
        id="sister_clover",
        name="Sister Clover",
        gender="female",
        role="Sanctuary Cleric",
        guild_faction="Mistral Sanctuary",
        primary_dev="mistralai",
        aliases=("mistralai", "mistral", "mistral ai", "cohere", "ai21"),
        accent="#fbbf24",
        emblem="☀",
        tagline="Keeps sovereign compact weights steady, low-latency, and reliable.",
        avatar_url="/static/avatars/sister_clover.webp",
        avatar_sm_url="/static/avatars/sister_clover_sm.webp",
    ),
    GuildCharacter(
        id="david",
        name="David",
        gender="male",
        role="Iron Titan",
        guild_faction="Meta & Allied Labs",
        primary_dev="meta-llama",
        aliases=(
            "meta-llama",
            "meta",
            "meta ai",
            "nvidia",
            "amazon",
            "microsoft",
            "perplexity",
            "allenai",
            "arcee-ai",
            "liquid",
            "xiaomi",
            "inclusionai",
            "nex-agi",
        ),
        accent="#60a5fa",
        emblem="🛡",
        tagline="Guards the heavy open-weights bastion across Llama and allied rigs.",
        avatar_url="/static/avatars/david.webp",
        avatar_sm_url="/static/avatars/david_sm.webp",
    ),
)

_BY_ID: dict[str, GuildCharacter] = {c.id: c for c in GUILD_CHARACTERS}
_BY_ALIAS: dict[str, GuildCharacter] = {}
for _char in GUILD_CHARACTERS:
    _BY_ALIAS[_char.primary_dev] = _char
    for _alias in _char.aliases:
        _BY_ALIAS[_alias.lower()] = _char


DEVELOPER_LABELS: dict[str, str] = {
    "anthropic": "Anthropic",
    "openai": "OpenAI",
    "google": "Google DeepMind",
    "deepseek": "DeepSeek",
    "x-ai": "xAI",
    "qwen": "Qwen",
    "moonshotai": "Moonshot · Kimi",
    "z-ai": "Z.ai · GLM",
    "mistralai": "Mistral",
    "meta-llama": "Meta",
    "cohere": "Cohere",
    "nvidia": "NVIDIA",
    "amazon": "Amazon",
    "microsoft": "Microsoft",
    "perplexity": "Perplexity",
    "minimax": "MiniMax",
    "stepfun": "StepFun",
    "xiaomi": "Xiaomi",
    "bytedance-seed": "ByteDance Seed",
    "arcee-ai": "Arcee AI",
    "allenai": "AllenAI",
    "baidu": "Baidu",
    "liquid": "Liquid AI",
}


def normalize_developer(raw: str) -> str:
    clean = (raw or "").strip().lower()
    if clean in {"zai", "zhipu", "zhipuai"}:
        return "z-ai"
    if clean in {"xai", "x.ai"}:
        return "x-ai"
    if clean in {"meta", "meta ai", "llama"}:
        return "meta-llama"
    if clean in {"mistral", "mistral ai"}:
        return "mistralai"
    if clean in {"moonshot", "moonshot ai"}:
        return "moonshotai"
    if clean in {"alibaba", "alibaba cloud", "tongyi"}:
        return "qwen"
    if clean in {"google deepmind", "deepmind"}:
        return "google"
    return clean or "unknown"


def developer_display_name(dev_slug: str) -> str:
    norm = normalize_developer(dev_slug)
    return DEVELOPER_LABELS.get(norm, norm.replace("-", " ").title())


def character_for_developer(dev_slug: str) -> GuildCharacter:
    norm = normalize_developer(dev_slug)
    if norm in _BY_ALIAS:
        return _BY_ALIAS[norm]
    return _BY_ID["david"]


def character_by_id(char_id: str) -> GuildCharacter | None:
    return _BY_ID.get(char_id)
