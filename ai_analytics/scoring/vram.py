"""VRAM hardware sizing calculator (exact formula with FP16/BF16, Q8, Q4, KV-cache)."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class VramBreakdown:
    params_b: float
    quant_bits: int
    context_tokens: int
    weights_gb: float
    kv_cache_gb: float
    overhead_gb: float
    total_gb: float
    recommended_gpu: str
    fits_tier: str


QUANT_BYTES_PER_PARAM: dict[str, tuple[int, float]] = {
    "FP16 / BF16 (16-bit)": (16, 2.0),
    "Q8_0 (8-bit)": (8, 1.05),
    "Q6_K (6-bit)": (6, 0.80),
    "Q5_K_M (5-bit)": (5, 0.68),
    "Q4_K_M (4-bit)": (4, 0.56),
    "IQ4_XS / AWQ (4-bit)": (4, 0.52),
    "Q3_K_M (3-bit)": (3, 0.43),
    "IQ2_XXS (2-bit)": (2, 0.30),
}

GPU_TIERS: tuple[tuple[int, str], ...] = (
    (8, "8 GB (RTX 4060 / Apple 16 GB Unified)"),
    (12, "12 GB (RTX 3060 / RTX 4070)"),
    (16, "16 GB (RTX 4060 Ti 16G / RTX 4080 / M-Pro 24G)"),
    (24, "24 GB (RTX 3090 / RTX 4090)"),
    (32, "32 GB (RTX 5090 / Apple M-Max 48G)"),
    (48, "48 GB (2x RTX 3090/4090 / L40S 48G / M-Max 64G)"),
    (64, "64–96 GB (M2/M3/M4 Ultra 96G / A100 80G)"),
    (128, "128–192 GB (2x A100 80G / M-Ultra 192G)"),
    (256, "256–512 GB (4x–8x H100 80G Node)"),
    (1024, "8x H200 / Cluster Scale"),
)


def estimate_vram(
    params_b: float,
    quant_label: str = "Q4_K_M (4-bit)",
    context_tokens: int = 16384,
    safety_factor: float = 1.20,
) -> VramBreakdown:
    """
    Estimate GPU memory required for local inference.

    - Weights: params_b * bytes_per_param (billions * 1e9 / 1e9 ~= GB decimal-binary adjusted)
    - KV cache: scales linearly with context length and sublinearly with sqrt(params_b)
      assuming modern GQA (grouped-query attention).
    - Total multiplied by safety_factor (default 1.2x per reference spec) for CUDA/ROCm activations.
    """
    safe_params = max(0.5, float(params_b))
    bits, bpp = QUANT_BYTES_PER_PARAM.get(quant_label, (4, 0.56))
    weights_gb = safe_params * bpp

    # Approximate GQA KV-cache footprint (FP16 KV): ~0.045 GB per 8k tokens at 8B, scaling with sqrt(P/8)
    scale = (safe_params / 8.0) ** 0.55
    kv_cache_gb = (max(512, context_tokens) / 8192.0) * 0.42 * scale
    raw_sum = weights_gb + kv_cache_gb
    total_gb = raw_sum * safety_factor
    overhead_gb = total_gb - raw_sum

    recommended = "Enterprise 8x H200 Cluster"
    tier_label = ">1024 GB"
    for vram_cap, desc in GPU_TIERS:
        if total_gb <= vram_cap:
            recommended = desc
            tier_label = f"<= {vram_cap} GB"
            break

    return VramBreakdown(
        params_b=round(safe_params, 2),
        quant_bits=bits,
        context_tokens=int(context_tokens),
        weights_gb=round(weights_gb, 2),
        kv_cache_gb=round(kv_cache_gb, 2),
        overhead_gb=round(overhead_gb, 2),
        total_gb=round(total_gb, 2),
        recommended_gpu=recommended,
        fits_tier=tier_label,
    )
