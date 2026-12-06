"""Algebraically weight-foldable SmoothScale TransformPass (§3.2)."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

import numpy as np
from quantlab_core.ir.recipe import TransformSpec
from quantlab_core.ir.topology import ModelTopology
from quantlab_core.ports.transform import TransformPass


def _to_f32_np(tensor: Any) -> tuple[np.ndarray, bool, Any]:
    if hasattr(tensor, "detach"):
        return np.asarray(tensor.detach().float().cpu().numpy(), dtype=np.float32), True, tensor
    return np.asarray(tensor, dtype=np.float32), False, tensor


def _restore_like(arr_f32: np.ndarray, was_torch: bool, orig: Any) -> Any:
    if was_torch:
        import torch

        return torch.from_numpy(arr_f32.copy()).to(device=orig.device, dtype=orig.dtype)
    return arr_f32.astype(np.asarray(orig).dtype, copy=False)


class SmoothScaleTransform(TransformPass):
    """Absorbs per-channel smoothing scales into RMSNorm/LayerNorm and linear projections.

    Explicitly disabled for codec-awq (§3.2) because AWQ already searches and folds scales.
    """

    kind = "smooth_scale"

    def is_supported(self, topo: ModelTopology, codec_id: str) -> bool:
        if codec_id not in ("gguf", "fp8"):
            return False
        return topo.arch.norm_kind in ("rmsnorm", "layernorm")

    def fold_layer(
        self,
        layer_idx: int,
        layer_tensors: dict[str, Any],
        diag_hessian: dict[str, Any],
        spec: TransformSpec,
    ) -> tuple[dict[str, Any], dict[str, Any]]:
        if spec.kind != "smooth_scale":
            raise ValueError(f"Expected smooth_scale TransformSpec, got '{spec.kind}'")

        alpha = float(spec.params.get("alpha", 0.5))
        min_scale = float(spec.params.get("min_scale", 0.25))
        max_scale = float(spec.params.get("max_scale", 4.0))

        prefix = f"model.layers.{layer_idx}."
        out_tensors = dict(layer_tensors)
        out_hess = dict(diag_hessian)

        groups = (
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

        for norm_w_name, norm_b_name, proj_names in groups:
            if norm_w_name not in out_tensors:
                continue
            present_projs = [p for p in proj_names if p in out_tensors]
            if not present_projs:
                continue

            norm_w_np, norm_is_pt, norm_orig = _to_f32_np(out_tensors[norm_w_name])
            in_features = norm_w_np.shape[0]

            # Aggregate channel-wise max(|W|) and diagonal Hessian across coupled projections
            w_max = np.full((in_features,), 1e-8, dtype=np.float32)
            h_agg = np.zeros((in_features,), dtype=np.float32)
            h_count = 0
            for pname in present_projs:
                w_np, _, _ = _to_f32_np(out_tensors[pname])
                w_max = np.maximum(w_max, np.max(np.abs(w_np), axis=0))
                if pname in out_hess:
                    h_np, _, _ = _to_f32_np(out_hess[pname])
                    h_agg += np.maximum(h_np.reshape(-1)[:in_features], 1e-8)
                    h_count += 1

            if h_count > 0:
                act_scale = np.sqrt(np.maximum(h_agg / float(h_count), 1e-8))
            else:
                act_scale = np.ones((in_features,), dtype=np.float32)

            raw_s = np.power(act_scale, alpha) / np.power(w_max, 1.0 - alpha)
            s = np.clip(raw_s, min_scale, max_scale).astype(np.float32)
            # Normalize scale around geometric mean 1.0 to preserve dynamic range stability
            s = np.clip(s / max(float(np.median(s)), 1e-6), min_scale, max_scale).astype(np.float32)

            out_tensors[norm_w_name] = _restore_like(norm_w_np / s, norm_is_pt, norm_orig)
            if norm_b_name in out_tensors:
                nb_np, nb_is_pt, nb_orig = _to_f32_np(out_tensors[norm_b_name])
                out_tensors[norm_b_name] = _restore_like(nb_np / s, nb_is_pt, nb_orig)

            for pname in present_projs:
                w_np, w_is_pt, w_orig = _to_f32_np(out_tensors[pname])
                out_tensors[pname] = _restore_like(w_np * s[None, :], w_is_pt, w_orig)
                if pname in out_hess:
                    h_np, h_is_pt, h_orig = _to_f32_np(out_hess[pname])
                    out_hess[pname] = _restore_like(h_np / (s * s), h_is_pt, h_orig)

        return out_tensors, out_hess


def fold_layer_smooth_scale(
    layer_idx: int,
    layer_tensors: Mapping[str, Any],
    diag_hessian: Mapping[str, Any],
    spec: TransformSpec,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Convenience functional wrapper around SmoothScaleTransform.fold_layer."""
    return SmoothScaleTransform().fold_layer(
        layer_idx, dict(layer_tensors), dict(diag_hessian), spec
    )
