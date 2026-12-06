"""Normalized LLM architecture registry parsed from HF config.json."""

from __future__ import annotations

from typing import Any, Literal

from quantlab_core.ir.topology import ArchitectureSpec

_ARCH_RULES: dict[str, tuple[str, Literal["rmsnorm", "layernorm", "unknown"], str]] = {
    "llama": ("llama", "rmsnorm", "llama"),
    "qwen2": ("qwen2", "rmsnorm", "qwen2"),
    "qwen3": ("qwen3", "rmsnorm", "qwen3"),
    "qwen3_moe": ("qwen3_moe", "rmsnorm", "qwen3moe"),
    "mistral": ("mistral", "rmsnorm", "llama"),
    "mixtral": ("mixtral", "rmsnorm", "llama"),
    "gemma": ("gemma", "rmsnorm", "gemma"),
    "gemma2": ("gemma2", "rmsnorm", "gemma2"),
    "phi3": ("phi3", "rmsnorm", "phi3"),
    "deepseek_v2": ("deepseek_v2", "rmsnorm", "deepseek2"),
    "deepseek_v3": ("deepseek_v3", "rmsnorm", "deepseek2"),
    "gpt2": ("gpt2", "layernorm", "gpt2"),
    "opt": ("opt", "layernorm", "opt"),
    "bloom": ("bloom", "layernorm", "bloom"),
}


def resolve_architecture(config: dict[str, Any]) -> ArchitectureSpec:
    """Normalize a Hugging Face config.json dict into ArchitectureSpec."""
    model_type = str(config.get("model_type", "unknown")).lower()
    arch_family, norm_kind, gguf_arch = _ARCH_RULES.get(
        model_type, (model_type, "unknown", model_type)
    )
    hidden_size = int(config.get("hidden_size", 0))
    num_heads = int(config.get("num_attention_heads", 0))
    kv_heads = int(config.get("num_key_value_heads", num_heads))
    head_dim = int(config.get("head_dim") or (hidden_size // max(1, num_heads)))
    num_experts = int(config.get("num_local_experts", config.get("num_experts", 0)) or 0)
    is_moe = num_experts > 1 or "moe" in model_type

    return ArchitectureSpec(
        arch_family=arch_family,
        model_type=model_type,
        norm_kind=norm_kind,
        tie_word_embeddings=bool(config.get("tie_word_embeddings", False)),
        gguf_arch=gguf_arch,
        num_hidden_layers=int(config.get("num_hidden_layers", 0)),
        hidden_size=hidden_size,
        intermediate_size=int(config.get("intermediate_size", 0)),
        vocab_size=int(config.get("vocab_size", 0)),
        num_attention_heads=num_heads,
        num_key_value_heads=kv_heads,
        head_dim=head_dim,
        is_moe=is_moe,
        num_experts=num_experts,
    )
