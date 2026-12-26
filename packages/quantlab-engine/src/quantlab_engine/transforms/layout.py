"""Architecture-aware layer prefix and tensor layout helpers for TransformPass (§3.2)."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any


@dataclass(frozen=True, slots=True)
class LayerTransformLayout:
    """Resolved per-layer norm, input-projection, and residual-output tensor names."""

    prefix: str
    norm_groups: tuple[tuple[str, str, tuple[str, ...]], ...]
    output_projs: tuple[str, ...]
    attn_norm: tuple[str, str] | None
    attn_qkv: tuple[str, ...]
    attn_out: str | None
    mlp_norm: tuple[str, str] | None
    mlp_gate: str | None
    mlp_up: str | None
    mlp_out: str | None


def resolve_layer_prefix(layer_idx: int, layer_tensors: Mapping[str, Any]) -> str:
    """Detect architecture-aware decoder layer prefix (CausalLM, VLM, transformer.h, etc.)."""
    markers = (
        f"layers.{layer_idx}.",
        f".h.{layer_idx}.",
        f"h.{layer_idx}.",
        f"blocks.{layer_idx}.",
    )
    for key in sorted(layer_tensors.keys()):
        for marker in markers:
            pos = key.find(marker)
            if pos >= 0:
                if marker == f"h.{layer_idx}." and pos > 0 and key[pos - 1] != ".":
                    continue
                return key[: pos + len(marker)]
    return f"model.layers.{layer_idx}."


def resolve_layer_transform_layout(
    layer_idx: int, layer_tensors: Mapping[str, Any]
) -> LayerTransformLayout:
    """Resolve norm/projection tensor names for a layer across CausalLM, VLM, and GPT-style layouts."""
    prefix = resolve_layer_prefix(layer_idx, layer_tensors)

    attn_norm_candidates = (
        (f"{prefix}input_layernorm.weight", f"{prefix}input_layernorm.bias"),
        (f"{prefix}ln_1.weight", f"{prefix}ln_1.bias"),
        (f"{prefix}attention_norm.weight", f"{prefix}attention_norm.bias"),
    )
    mlp_norm_candidates = (
        (f"{prefix}pre_feedforward_layernorm.weight", f"{prefix}pre_feedforward_layernorm.bias"),
        (f"{prefix}post_attention_layernorm.weight", f"{prefix}post_attention_layernorm.bias"),
        (f"{prefix}ln_2.weight", f"{prefix}ln_2.bias"),
        (f"{prefix}ffn_norm.weight", f"{prefix}ffn_norm.bias"),
    )

    attn_norm = next(
        (pair for pair in attn_norm_candidates if pair[0] in layer_tensors),
        attn_norm_candidates[0],
    )
    mlp_norm = next(
        (pair for pair in mlp_norm_candidates if pair[0] in layer_tensors),
        (f"{prefix}post_attention_layernorm.weight", f"{prefix}post_attention_layernorm.bias"),
    )

    attn_proj_candidates = (
        f"{prefix}self_attn.q_proj.weight",
        f"{prefix}self_attn.k_proj.weight",
        f"{prefix}self_attn.v_proj.weight",
        f"{prefix}self_attn.qkv_proj.weight",
        f"{prefix}attn.c_attn.weight",
        f"{prefix}self_attention.query_key_value.weight",
    )
    mlp_proj_candidates = (
        f"{prefix}mlp.gate_proj.weight",
        f"{prefix}mlp.up_proj.weight",
        f"{prefix}mlp.gate_up_proj.weight",
        f"{prefix}mlp.c_fc.weight",
        f"{prefix}mlp.dense_h_to_4h.weight",
    )

    attn_qkv = tuple(p for p in attn_proj_candidates if p in layer_tensors) or (
        f"{prefix}self_attn.q_proj.weight",
        f"{prefix}self_attn.k_proj.weight",
        f"{prefix}self_attn.v_proj.weight",
    )
    mlp_in = tuple(p for p in mlp_proj_candidates if p in layer_tensors) or (
        f"{prefix}mlp.gate_proj.weight",
        f"{prefix}mlp.up_proj.weight",
    )

    attn_out = next(
        (
            p
            for p in (
                f"{prefix}self_attn.o_proj.weight",
                f"{prefix}attn.c_proj.weight",
                f"{prefix}self_attention.dense.weight",
            )
            if p in layer_tensors
        ),
        f"{prefix}self_attn.o_proj.weight",
    )
    mlp_out = next(
        (
            p
            for p in (
                f"{prefix}mlp.down_proj.weight",
                f"{prefix}mlp.c_proj.weight",
                f"{prefix}mlp.dense_4h_to_h.weight",
            )
            if p in layer_tensors
        ),
        f"{prefix}mlp.down_proj.weight",
    )

    mlp_gate = (
        f"{prefix}mlp.gate_proj.weight"
        if f"{prefix}mlp.gate_proj.weight" in layer_tensors
        else None
    )
    mlp_up = next(
        (
            p
            for p in (
                f"{prefix}mlp.up_proj.weight",
                f"{prefix}mlp.c_fc.weight",
                f"{prefix}mlp.dense_h_to_4h.weight",
            )
            if p in layer_tensors
        ),
        None,
    )

    norm_groups = (
        (attn_norm[0], attn_norm[1], attn_qkv),
        (mlp_norm[0], mlp_norm[1], mlp_in),
    )
    return LayerTransformLayout(
        prefix=prefix,
        norm_groups=norm_groups,
        output_projs=(attn_out, mlp_out),
        attn_norm=attn_norm,
        attn_qkv=attn_qkv,
        attn_out=attn_out,
        mlp_norm=mlp_norm,
        mlp_gate=mlp_gate,
        mlp_up=mlp_up,
        mlp_out=mlp_out,
    )


def resolve_endpoint_keys(
    weights: Mapping[str, Any],
) -> tuple[str | None, str | None, str | None]:
    """Resolve (embed_key, final_norm_key, lm_head_key) across CausalLM, VLM, and GPT layouts."""
    embed_key = next(
        (
            k
            for k in (
                "model.embed_tokens.weight",
                "language_model.model.embed_tokens.weight",
                "language_model.embed_tokens.weight",
                "transformer.wte.weight",
            )
            if k in weights
        ),
        next(
            (
                k
                for k in sorted(weights.keys())
                if k.endswith(("embed_tokens.weight", ".wte.weight"))
            ),
            None,
        ),
    )
    norm_key = next(
        (
            k
            for k in (
                "model.norm.weight",
                "language_model.model.norm.weight",
                "language_model.norm.weight",
                "transformer.ln_f.weight",
            )
            if k in weights
        ),
        next(
            (
                k
                for k in sorted(weights.keys())
                if k.endswith((".norm.weight", ".ln_f.weight"))
                and "layers." not in k
                and ".h." not in k
            ),
            None,
        ),
    )
    lm_head_key = next(
        (
            k
            for k in (
                "lm_head.weight",
                "language_model.lm_head.weight",
            )
            if k in weights
        ),
        next(
            (k for k in sorted(weights.keys()) if k.endswith("lm_head.weight")),
            None,
        ),
    )
    return embed_key, norm_key, lm_head_key
