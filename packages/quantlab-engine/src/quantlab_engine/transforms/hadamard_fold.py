"""Algebraically weight-foldable RMSNorm orthogonal Hadamard rotation TransformPass (§3.2)."""

from __future__ import annotations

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


def _sylvester_hadamard(k: int) -> np.ndarray:
    """Return normalized k x k Walsh-Hadamard orthogonal matrix (k must be power of 2)."""
    if k <= 0 or (k & (k - 1)) != 0:
        raise ValueError(f"Hadamard block size must be a power of 2, got {k}")
    h = np.array([[1.0]], dtype=np.float32)
    while h.shape[0] < k:
        h = np.block([[h, h], [h, -h]])
    return (h / np.sqrt(float(k))).astype(np.float32)


def resolve_hadamard_block_size(dim: int, requested: int = 64) -> int:
    """Largest power-of-2 block size <= requested dividing dim."""
    if dim <= 0:
        return 1
    b = 1
    cap = max(1, int(requested))
    while b * 2 <= cap and dim % (b * 2) == 0:
        b *= 2
    return b


def build_block_hadamard(dim: int, block_size: int = 64) -> np.ndarray:
    """Construct orthogonal dim x dim block-diagonal Hadamard matrix Q (Q^T Q = I)."""
    eff_k = resolve_hadamard_block_size(dim, block_size)
    if eff_k == 1:
        return np.eye(dim, dtype=np.float32)
    block = _sylvester_hadamard(eff_k)
    n_blocks = dim // eff_k
    q = np.zeros((dim, dim), dtype=np.float32)
    for idx in range(n_blocks):
        s = idx * eff_k
        q[s : s + eff_k, s : s + eff_k] = block
    return q


def _block_average_hessian(h_eff: np.ndarray, block_size: int) -> np.ndarray:
    dim = h_eff.shape[0]
    eff_k = resolve_hadamard_block_size(dim, block_size)
    if eff_k == 1:
        return h_eff
    blocks = h_eff.reshape(dim // eff_k, eff_k)
    means = np.mean(blocks, axis=1, keepdims=True)
    return np.repeat(means, eff_k, axis=1).reshape(dim).astype(np.float32)


class HadamardRotateTransform(TransformPass):
    """Offline R_1 residual-stream RMSNorm orthogonal rotation requiring zero runtime kernels."""

    kind = "hadamard_rotate"

    def is_supported(self, topo: ModelTopology, codec_id: str) -> bool:
        if codec_id not in ("gguf", "fp8"):
            return False
        return topo.arch.norm_kind == "rmsnorm"

    def fold_layer(
        self,
        layer_idx: int,
        layer_tensors: dict[str, Any],
        diag_hessian: dict[str, Any],
        spec: TransformSpec,
    ) -> tuple[dict[str, Any], dict[str, Any]]:
        if spec.kind != "hadamard_rotate":
            raise ValueError(f"Expected hadamard_rotate TransformSpec, got '{spec.kind}'")

        req_block = int(spec.params.get("block_size", 64))
        rotate_residual = bool(spec.params.get("rotate_residual", True))

        prefix = f"model.layers.{layer_idx}."
        out_tensors = dict(layer_tensors)
        out_hess = dict(diag_hessian)

        norm_groups = (
            (
                f"{prefix}input_layernorm.weight",
                (
                    f"{prefix}self_attn.q_proj.weight",
                    f"{prefix}self_attn.k_proj.weight",
                    f"{prefix}self_attn.v_proj.weight",
                ),
            ),
            (
                f"{prefix}post_attention_layernorm.weight",
                (
                    f"{prefix}mlp.gate_proj.weight",
                    f"{prefix}mlp.up_proj.weight",
                ),
            ),
        )

        q_cached: np.ndarray | None = None
        eff_block = 1

        for norm_w_name, proj_names in norm_groups:
            if norm_w_name not in out_tensors:
                continue
            present = [p for p in proj_names if p in out_tensors]
            if not present:
                continue

            g_np, g_is_pt, g_orig = _to_f32_np(out_tensors[norm_w_name])
            dim = g_np.shape[0]
            if q_cached is None or q_cached.shape[0] != dim:
                eff_block = resolve_hadamard_block_size(dim, req_block)
                q_cached = build_block_hadamard(dim, eff_block)

            # Absorb RMSNorm weight g into linear weights, set norm gain to ones, and rotate right by Q^T
            ones_g = np.ones_like(g_np, dtype=np.float32)
            out_tensors[norm_w_name] = _restore_like(ones_g, g_is_pt, g_orig)

            for pname in present:
                w_np, w_is_pt, w_orig = _to_f32_np(out_tensors[pname])
                w_eff = w_np * g_np[None, :]
                w_rot = w_eff @ q_cached.T
                out_tensors[pname] = _restore_like(w_rot, w_is_pt, w_orig)

                if pname in out_hess:
                    h_np, h_is_pt, h_orig = _to_f32_np(out_hess[pname])
                    h_eff = h_np.reshape(-1) * (g_np * g_np)
                    h_rot = _block_average_hessian(h_eff, eff_block)
                    out_hess[pname] = _restore_like(h_rot, h_is_pt, h_orig)

        if rotate_residual:
            for out_proj in (
                f"{prefix}self_attn.o_proj.weight",
                f"{prefix}mlp.down_proj.weight",
            ):
                if out_proj not in out_tensors:
                    continue
                w_np, w_is_pt, w_orig = _to_f32_np(out_tensors[out_proj])
                out_dim = w_np.shape[0]
                q_out = (
                    q_cached
                    if (q_cached is not None and q_cached.shape[0] == out_dim)
                    else build_block_hadamard(out_dim, req_block)
                )
                w_rot = q_out @ w_np
                out_tensors[out_proj] = _restore_like(w_rot, w_is_pt, w_orig)

                bias_name = out_proj.removesuffix(".weight") + ".bias"
                if bias_name in out_tensors:
                    b_np, b_is_pt, b_orig = _to_f32_np(out_tensors[bias_name])
                    out_tensors[bias_name] = _restore_like(q_out @ b_np, b_is_pt, b_orig)

        return out_tensors, out_hess


def fold_residual_endpoints(
    embed_weight: Any,
    lm_head_weight: Any | None,
    final_norm_weight: Any | None,
    *,
    block_size: int = 64,
    untie_from_embed: bool = False,
) -> tuple[Any, Any | None, Any | None]:
    """Rotate embedding output & final norm/lm_head input by Q for full-model R_1 equivalence."""
    if lm_head_weight is None:
        if not untie_from_embed:
            raise ValueError(
                "Hadamard fold_residual_endpoints requires lm_head_weight or untie_from_embed=True "
                "when tie_word_embeddings=True to avoid corrupting shared weights"
            )
        lm_head_weight = embed_weight

    emb_np, emb_pt, emb_orig = _to_f32_np(embed_weight)
    dim = emb_np.shape[-1]
    q = build_block_hadamard(dim, block_size)
    emb_rot = _restore_like(emb_np @ q.T, emb_pt, emb_orig)

    norm_rot = final_norm_weight
    if final_norm_weight is not None:
        fn_np, fn_pt, fn_orig = _to_f32_np(final_norm_weight)
        norm_rot = _restore_like(np.ones_like(fn_np, dtype=np.float32), fn_pt, fn_orig)
        lm_np, lm_pt, lm_orig = _to_f32_np(lm_head_weight)
        lm_rot = _restore_like((lm_np * fn_np[None, :]) @ q.T, lm_pt, lm_orig)
    else:
        lm_np, lm_pt, lm_orig = _to_f32_np(lm_head_weight)
        lm_rot = _restore_like(lm_np @ q.T, lm_pt, lm_orig)

    return emb_rot, lm_rot, norm_rot
