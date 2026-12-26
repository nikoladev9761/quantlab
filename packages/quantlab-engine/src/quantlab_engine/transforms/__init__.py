"""Pre-quantization weight-equivalence transforms and logit parity gate (§3.2)."""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np
from quantlab_core.ports.transform import TransformPass

from quantlab_engine.transforms.hadamard_fold import (
    HadamardRotateTransform,
    build_block_hadamard,
    fold_residual_endpoints,
    resolve_hadamard_block_size,
)
from quantlab_engine.transforms.layout import (
    LayerTransformLayout,
    resolve_endpoint_keys,
    resolve_layer_prefix,
    resolve_layer_transform_layout,
)
from quantlab_engine.transforms.smooth_fold import (
    SmoothScaleTransform,
    fold_layer_smooth_scale,
)


class TransformParityError(RuntimeError):
    """Raised when an offline TransformPass fails the unquantized logit parity gate (< 1e-3)."""


def _as_f32(t: Any) -> np.ndarray:
    if hasattr(t, "detach"):
        return np.asarray(t.detach().float().cpu().numpy(), dtype=np.float32)
    return np.asarray(t, dtype=np.float32)


def _apply_norm(
    x: np.ndarray,
    w: np.ndarray,
    b: np.ndarray | None,
    norm_kind: str,
    eps: float,
) -> np.ndarray:
    if norm_kind == "layernorm":
        mean = np.mean(x, axis=-1, keepdims=True)
        var = np.var(x, axis=-1, keepdims=True)
        xn = (x - mean) / np.sqrt(var + eps)
    else:
        rms = np.sqrt(np.mean(x * x, axis=-1, keepdims=True) + eps)
        xn = x / rms
    out = xn * w[None, :]
    if b is not None:
        out = out + b[None, :]
    return out


def _silu(x: np.ndarray) -> np.ndarray:
    # Numerically stable SiLU for float32 activation parity checks
    clipped = np.clip(x, -60.0, 60.0)
    return (x / (1.0 + np.exp(-clipped))).astype(np.float32)


def _linear_with_optional_bias(
    x: np.ndarray,
    tensors: Mapping[str, Any],
    weight_key: str,
) -> np.ndarray:
    w = _as_f32(tensors[weight_key])
    y = x @ w.T
    bias_key = weight_key.removesuffix(".weight") + ".bias"
    if bias_key in tensors:
        y = y + _as_f32(tensors[bias_key])[None, :]
    return y


def build_calib_sample_activations(
    embed_weight: Any | None,
    calib_token_ids: Sequence[Sequence[int]] | None,
    *,
    hidden_size: int,
    layer_idx: int = 0,
    max_tokens: int = 8,
) -> np.ndarray:
    """Build real calibration token activations from embed_weight + calib_token_ids (§3.2)."""
    if embed_weight is not None and calib_token_ids:
        emb = _as_f32(embed_weight)
        vocab_n = int(emb.shape[0])
        if vocab_n > 0 and emb.ndim == 2:
            tok_ids: list[int] = []
            for seq in calib_token_ids:
                for tid in seq:
                    ival = int(tid)
                    if 0 <= ival < vocab_n:
                        tok_ids.append(ival)
                    if len(tok_ids) >= max_tokens:
                        break
                if len(tok_ids) >= max_tokens:
                    break
            if tok_ids:
                return np.asarray(emb[tok_ids], dtype=np.float32)

    rng = np.random.default_rng(20261124 + int(layer_idx))
    return (rng.standard_normal((2, max(1, int(hidden_size)))) * 0.25).astype(np.float32)


def _run_chained_layer_forward(
    x: np.ndarray,
    tensors: Mapping[str, Any],
    layout: LayerTransformLayout,
    *,
    norm_kind: str,
    eps: float,
) -> np.ndarray | None:
    """Run an unquantized residual decoder layer pass (attn -> residual -> mlp -> residual)."""
    h_cur = x
    ran_any = False

    # 1. Attention sub-block
    if layout.attn_norm is not None and layout.attn_norm[0] in tensors:
        nw = _as_f32(tensors[layout.attn_norm[0]])
        nb = _as_f32(tensors[layout.attn_norm[1]]) if layout.attn_norm[1] in tensors else None
        h1 = _apply_norm(h_cur, nw, nb, norm_kind, eps)
        q_key = f"{layout.prefix}self_attn.q_proj.weight"
        k_key = f"{layout.prefix}self_attn.k_proj.weight"
        v_key = f"{layout.prefix}self_attn.v_proj.weight"
        o_key = layout.attn_out
        q = k = v = None
        if q_key in tensors and k_key in tensors and v_key in tensors:
            q = _linear_with_optional_bias(h1, tensors, q_key)
            k = _linear_with_optional_bias(h1, tensors, k_key)
            v = _linear_with_optional_bias(h1, tensors, v_key)
        elif len(layout.attn_qkv) == 1 and layout.attn_qkv[0] in tensors:
            fused = _linear_with_optional_bias(h1, tensors, layout.attn_qkv[0])
            if fused.shape[-1] >= 3 and fused.shape[-1] % 3 == 0:
                q, k, v = np.split(fused, 3, axis=-1)
        if o_key is not None and o_key in tensors and q is not None and k is not None and v is not None:
            o_in = int(_as_f32(tensors[o_key]).shape[1])
            q_dim = int(q.shape[-1])
            kv_dim = int(k.shape[-1])
            v_dim = int(v.shape[-1])
            if q_dim == o_in and kv_dim == v_dim and kv_dim > 0 and q_dim % kv_dim == 0:
                n_tok = int(q.shape[0])
                gqa_group = q_dim // kv_dim
                # Pick a clean head_dim dividing kv_dim so 100% of Q, K, V heads participate
                head_dim = next((hd for hd in (128, 64, 32, 16, 8, 4, 2, 1) if kv_dim % hd == 0), 1)
                n_kv_heads = kv_dim // head_dim
                n_q_heads = n_kv_heads * gqa_group
                qh = q.reshape(n_tok, n_q_heads, head_dim).transpose(1, 0, 2)
                kh = k.reshape(n_tok, n_kv_heads, head_dim).transpose(1, 0, 2)
                vh = v.reshape(n_tok, n_kv_heads, head_dim).transpose(1, 0, 2)
                if gqa_group > 1:
                    kh = np.repeat(kh, gqa_group, axis=0)
                    vh = np.repeat(vh, gqa_group, axis=0)
                scale = 1.0 / np.sqrt(float(max(1, head_dim)))
                scores = np.matmul(qh, kh.transpose(0, 2, 1)) * scale
                causal = np.triu(np.full((n_tok, n_tok), -1e9, dtype=np.float32), k=1)
                scores = scores + causal[None, :, :]
                scores = scores - np.max(scores, axis=-1, keepdims=True)
                probs = np.exp(scores)
                probs = probs / np.maximum(np.sum(probs, axis=-1, keepdims=True), 1e-12)
                attn_ctx = np.matmul(probs, vh).transpose(1, 0, 2).reshape(n_tok, o_in)
                h_cur = h_cur + _linear_with_optional_bias(attn_ctx, tensors, o_key)
                ran_any = True

    # 2. MLP sub-block
    if layout.mlp_norm is not None and layout.mlp_norm[0] in tensors:
        nw2 = _as_f32(tensors[layout.mlp_norm[0]])
        nb2 = _as_f32(tensors[layout.mlp_norm[1]]) if layout.mlp_norm[1] in tensors else None
        h2 = _apply_norm(h_cur, nw2, nb2, norm_kind, eps)
        down_key = layout.mlp_out
        if down_key is not None and down_key in tensors:
            if (
                layout.mlp_gate is not None
                and layout.mlp_gate in tensors
                and layout.mlp_up is not None
                and layout.mlp_up in tensors
            ):
                gate = _linear_with_optional_bias(h2, tensors, layout.mlp_gate)
                up = _linear_with_optional_bias(h2, tensors, layout.mlp_up)
                mid = _silu(gate) * up
                if mid.shape[-1] == int(_as_f32(tensors[down_key]).shape[1]):
                    h_cur = h_cur + _linear_with_optional_bias(mid, tensors, down_key)
                    ran_any = True
            elif layout.mlp_up is not None and layout.mlp_up in tensors:
                up = _linear_with_optional_bias(h2, tensors, layout.mlp_up)
                mid = _silu(up)
                if mid.shape[-1] == int(_as_f32(tensors[down_key]).shape[1]):
                    h_cur = h_cur + _linear_with_optional_bias(mid, tensors, down_key)
                    ran_any = True

    return h_cur if ran_any else None


def verify_transform_logit_parity(
    orig_layer_tensors: Mapping[str, Any],
    folded_layer_tensors: Mapping[str, Any],
    sample_input: Any | None = None,
    *,
    layer_idx: int = 0,
    norm_kind: str = "rmsnorm",
    eps: float = 1e-6,
    max_delta: float = 1e-3,
    rotated_input_block_size: int | None = None,
    embed_weight: Any | None = None,
    calib_token_ids: Sequence[Sequence[int]] | None = None,
    final_norm_weight: Any | None = None,
    folded_final_norm_weight: Any | None = None,
    lm_head_weight: Any | None = None,
    folded_lm_head_weight: Any | None = None,
) -> float:
    """Assert unquantized chained layer/logit parity (max |Δlogits| < 1e-3) after folding (§3.2)."""
    layout = resolve_layer_transform_layout(layer_idx, orig_layer_tensors)

    if sample_input is not None:
        x_orig = _as_f32(sample_input)
    else:
        inferred_dim = 1
        for nw_key, _nb_key, _pkeys in layout.norm_groups:
            if nw_key in orig_layer_tensors:
                inferred_dim = int(_as_f32(orig_layer_tensors[nw_key]).shape[0])
                break
        x_orig = build_calib_sample_activations(
            embed_weight,
            calib_token_ids,
            hidden_size=inferred_dim,
            layer_idx=layer_idx,
        )

    if x_orig.ndim == 1:
        x_orig = x_orig.reshape(1, -1)
    dim = x_orig.shape[-1]

    if rotated_input_block_size is not None and rotated_input_block_size > 1:
        q = build_block_hadamard(dim, rotated_input_block_size)
        x_fold = x_orig @ q.T
    else:
        q = None
        x_fold = x_orig

    worst_delta = 0.0
    checked_any = False

    def _update_worst(delta: float, label: str) -> None:
        nonlocal worst_delta
        if not math.isfinite(delta):
            raise TransformParityError(
                f"Transform logit parity gate produced non-finite delta ({delta}) at {label}"
            )
        worst_delta = max(worst_delta, delta)

    # 1. Per-projection parity checks across resolved architecture-aware groups
    for nw_key, nb_key, proj_keys in layout.norm_groups:
        if nw_key not in orig_layer_tensors or nw_key not in folded_layer_tensors:
            continue
        nw_o = _as_f32(orig_layer_tensors[nw_key])
        nw_f = _as_f32(folded_layer_tensors[nw_key])
        nb_o = _as_f32(orig_layer_tensors[nb_key]) if nb_key in orig_layer_tensors else None
        nb_f = _as_f32(folded_layer_tensors[nb_key]) if nb_key in folded_layer_tensors else None

        h_o = _apply_norm(x_orig, nw_o, nb_o, norm_kind, eps)
        h_f = _apply_norm(x_fold, nw_f, nb_f, norm_kind, eps)

        for pkey in proj_keys:
            if pkey not in orig_layer_tensors or pkey not in folded_layer_tensors:
                continue
            y_o = _linear_with_optional_bias(h_o, orig_layer_tensors, pkey)
            y_f = _linear_with_optional_bias(h_f, folded_layer_tensors, pkey)
            if not (np.all(np.isfinite(y_o)) and np.all(np.isfinite(y_f))):
                raise TransformParityError(f"Non-finite projection output at {pkey}")
            delta = float(np.max(np.abs(y_o - y_f)))
            _update_worst(delta, pkey)
            checked_any = True

    for out_key in layout.output_projs:
        if out_key not in orig_layer_tensors or out_key not in folded_layer_tensors:
            continue
        w_o = _as_f32(orig_layer_tensors[out_key])
        in_w = int(w_o.shape[1])
        if in_w == dim:
            z_in = x_orig
        else:
            reps = (in_w + dim - 1) // dim
            z_in = np.tile(x_orig, (1, reps))[:, :in_w]
        y_o = _linear_with_optional_bias(z_in, orig_layer_tensors, out_key)
        y_f = _linear_with_optional_bias(z_in, folded_layer_tensors, out_key)
        if q is not None and y_f.shape[-1] == q.shape[0]:
            y_f = y_f @ q
        if not (np.all(np.isfinite(y_o)) and np.all(np.isfinite(y_f))):
            raise TransformParityError(f"Non-finite output projection at {out_key}")
        delta = float(np.max(np.abs(y_o - y_f)))
        _update_worst(delta, out_key)
        checked_any = True

    # 2. Chained unquantized decoder layer forward parity (residual stream + optional logits)
    y_layer_o = _run_chained_layer_forward(
        x_orig, orig_layer_tensors, layout, norm_kind=norm_kind, eps=eps
    )
    y_layer_f = _run_chained_layer_forward(
        x_fold, folded_layer_tensors, layout, norm_kind=norm_kind, eps=eps
    )
    if y_layer_o is not None and y_layer_f is not None:
        y_layer_f_cmp = y_layer_f @ q if (q is not None and y_layer_f.shape[-1] == q.shape[0]) else y_layer_f
        if not (np.all(np.isfinite(y_layer_o)) and np.all(np.isfinite(y_layer_f_cmp))):
            raise TransformParityError(f"Non-finite chained layer output at layer {layer_idx}")
        _update_worst(float(np.max(np.abs(y_layer_o - y_layer_f_cmp))), f"layer.{layer_idx}")
        checked_any = True

        if lm_head_weight is not None:
            fn_o = _as_f32(final_norm_weight) if final_norm_weight is not None else None
            fn_f = (
                _as_f32(folded_final_norm_weight)
                if folded_final_norm_weight is not None
                else fn_o
            )
            lm_o = _as_f32(lm_head_weight)
            lm_f = _as_f32(folded_lm_head_weight) if folded_lm_head_weight is not None else lm_o
            h_fin_o = (
                _apply_norm(y_layer_o, fn_o, None, norm_kind, eps)
                if fn_o is not None
                else y_layer_o
            )
            if folded_lm_head_weight is not None:
                h_fin_f = (
                    _apply_norm(y_layer_f, fn_f, None, norm_kind, eps)
                    if fn_f is not None
                    else y_layer_f
                )
            else:
                h_fin_f = (
                    _apply_norm(y_layer_f_cmp, fn_o, None, norm_kind, eps)
                    if fn_o is not None
                    else y_layer_f_cmp
                )
            logits_o = h_fin_o @ lm_o.T
            logits_f = h_fin_f @ lm_f.T
            if not (np.all(np.isfinite(logits_o)) and np.all(np.isfinite(logits_f))):
                raise TransformParityError(f"Non-finite final logits at layer {layer_idx}")
            _update_worst(float(np.max(np.abs(logits_o - logits_f))), f"layer.{layer_idx}.logits")

    if not checked_any and orig_layer_tensors:
        raise TransformParityError(
            f"Transform logit parity gate matched 0 tensors for layer {layer_idx} "
            f"(resolved prefix={layout.prefix!r})"
        )

    if not math.isfinite(worst_delta) or worst_delta >= max_delta:
        raise TransformParityError(
            f"Transform logit parity gate failed: max |Δ|={worst_delta:.6g} >= {max_delta:.6g}"
        )
    return worst_delta


def get_transform_pass(kind: str) -> TransformPass:
    """Resolve TransformPass implementation by kind."""
    if kind == "smooth_scale":
        return SmoothScaleTransform()
    if kind == "hadamard_rotate":
        return HadamardRotateTransform()
    raise KeyError(f"Unknown TransformPass kind '{kind}'")


__all__ = [
    "HadamardRotateTransform",
    "LayerTransformLayout",
    "SmoothScaleTransform",
    "TransformParityError",
    "build_block_hadamard",
    "build_calib_sample_activations",
    "fold_layer_smooth_scale",
    "fold_residual_endpoints",
    "get_transform_pass",
    "resolve_endpoint_keys",
    "resolve_hadamard_block_size",
    "resolve_layer_prefix",
    "resolve_layer_transform_layout",
    "verify_transform_logit_parity",
]
