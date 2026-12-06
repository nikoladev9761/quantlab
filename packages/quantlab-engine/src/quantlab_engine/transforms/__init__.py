"""Pre-quantization weight-equivalence transforms and logit parity gate (§3.2)."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

import numpy as np
from quantlab_core.ports.transform import TransformPass

from quantlab_engine.transforms.hadamard_fold import (
    HadamardRotateTransform,
    build_block_hadamard,
    fold_residual_endpoints,
    resolve_hadamard_block_size,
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


def _apply_norm(x: np.ndarray, w: np.ndarray, b: np.ndarray | None, norm_kind: str, eps: float) -> np.ndarray:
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


def verify_transform_logit_parity(
    orig_layer_tensors: Mapping[str, Any],
    folded_layer_tensors: Mapping[str, Any],
    sample_input: Any,
    *,
    layer_idx: int = 0,
    norm_kind: str = "rmsnorm",
    eps: float = 1e-6,
    max_delta: float = 1e-3,
    rotated_input_block_size: int | None = None,
) -> float:
    """Assert unquantized forward parity (max |Δlogits| < 1e-3) after TransformPass folding (§3.2)."""
    x_orig = _as_f32(sample_input)
    if x_orig.ndim == 1:
        x_orig = x_orig.reshape(1, -1)
    dim = x_orig.shape[-1]

    if rotated_input_block_size is not None and rotated_input_block_size > 1:
        q = build_block_hadamard(dim, rotated_input_block_size)
        x_fold = x_orig @ q.T
    else:
        q = None
        x_fold = x_orig

    prefix = f"model.layers.{layer_idx}."
    blocks = (
        (
            f"{prefix}input_layernorm.weight",
            f"{prefix}input_layernorm.bias",
            (
                f"{prefix}self_attn.q_proj.weight",
                f"{prefix}self_attn.k_proj.weight",
                f"{prefix}self_attn.v_proj.weight",
            ),
        ),
        (
            f"{prefix}post_attention_layernorm.weight",
            f"{prefix}post_attention_layernorm.bias",
            (
                f"{prefix}mlp.gate_proj.weight",
                f"{prefix}mlp.up_proj.weight",
            ),
        ),
    )

    worst_delta = 0.0
    for nw_key, nb_key, proj_keys in blocks:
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
            y_o = h_o @ _as_f32(orig_layer_tensors[pkey]).T
            y_f = h_f @ _as_f32(folded_layer_tensors[pkey]).T
            delta = float(np.max(np.abs(y_o - y_f)))
            worst_delta = max(worst_delta, delta)

    for out_key in (f"{prefix}self_attn.o_proj.weight", f"{prefix}mlp.down_proj.weight"):
        if out_key not in orig_layer_tensors or out_key not in folded_layer_tensors:
            continue
        w_o = _as_f32(orig_layer_tensors[out_key])
        w_f = _as_f32(folded_layer_tensors[out_key])
        in_w = int(w_o.shape[1])
        if in_w == dim:
            z_in = x_orig
        else:
            reps = (in_w + dim - 1) // dim
            z_in = np.tile(x_orig, (1, reps))[:, :in_w]
        y_o = z_in @ w_o.T
        y_f = z_in @ w_f.T
        if q is not None and y_f.shape[-1] == q.shape[0]:
            y_f = y_f @ q
        delta = float(np.max(np.abs(y_o - y_f)))
        worst_delta = max(worst_delta, delta)

    if worst_delta >= max_delta:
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
    "SmoothScaleTransform",
    "TransformParityError",
    "build_block_hadamard",
    "fold_layer_smooth_scale",
    "fold_residual_endpoints",
    "get_transform_pass",
    "resolve_hadamard_block_size",
    "verify_transform_logit_parity",
]
