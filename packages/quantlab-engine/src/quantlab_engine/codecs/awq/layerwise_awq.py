"""Shard-Streaming Layerwise AWQ quantizer with coupled upstream scale folding (§3.4, §4.2)."""

from __future__ import annotations

import json
import re
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
from quantlab_core.ir import GateIntegrityError, ModelTopology, TensorQuantOption
from quantlab_core.ports import SharedModelAssets

from quantlab_engine.arch_adapters import (
    build_meta_model_from_config,
    is_moe_router_tensor,
    is_vision_or_projector_tensor,
    pack_fused_moe_experts_for_state_dict,
)
from quantlab_engine.codecs.base_helpers import (
    ShardedSafetensorsWriter,
    copy_model_non_weight_files,
    iter_safetensors_layers,
    os_replace_with_retry,
    tensor_sha256,
)

AWQ_IGNORE_SUBSTRINGS: tuple[str, ...] = (
    "lm_head",
    "embed_tokens",
    "norm",
    "router",
    "gate.weight",
)

# Bounded <= 4 GiB shard size so persist_artifact() never accumulates huge shards in RAM (F-13)
MAX_SHARD_BYTES = 4 * 1024 * 1024 * 1024
_LAYER_PREFIX_RE = re.compile(r"^((?:.*?\.)?(?:layers|h|blocks)\.\d+\.)(.+)$")
_EXPERT_PROJ_RE = re.compile(
    r"^((?:mlp\.)?(?:experts\.\d+|shared_expert)\.)(gate_proj|up_proj|down_proj)\.weight$"
)


@dataclass(frozen=True)
class CachedAWQTensorParams:
    """Tiny per-projection learned AWQ parameters kept in RAM (~120 MB for 13B)."""

    option_id: str
    bits: int
    group_size: int | None
    awq_scale: np.ndarray        # float32 [in_features]
    weight_scale: np.ndarray     # float32 [out_features, n_groups]
    weight_zero_point: np.ndarray  # int32 [out_features, n_groups]


def is_awq_quantizable_tensor(name: str) -> bool:
    """Return True if tensor is a decoder linear projection weight."""
    if not name.endswith(".weight"):
        return False
    if is_moe_router_tensor(name) or is_vision_or_projector_tensor(name):
        return False
    if "layers." not in name and ".h." not in name and "blocks." not in name:
        return False
    return not any(p in name for p in AWQ_IGNORE_SUBSTRINGS)


def pack_uint4_to_int32(u4_tensor: Any) -> Any:
    """Pack uint8 values in [0, 15] along last dim (8 per int32) -> int32."""
    import torch

    out_f, in_f = u4_tensor.shape
    pad = (8 - (in_f % 8)) % 8
    t = u4_tensor.to(torch.int32)
    if pad:
        t = torch.nn.functional.pad(t, (0, pad), value=0)
    reshaped = t.reshape(out_f, -1, 8)
    packed = torch.zeros((out_f, reshaped.shape[1]), dtype=torch.int32, device=t.device)
    for idx in range(8):
        packed |= (reshaped[:, :, idx] & 0xF) << (4 * idx)
    return packed


def unpack_int32_to_uint4(packed: Any, in_features: int) -> Any:
    """Unpack int32 tensor [out_features, ceil(in_features/8)] -> float32 [out_features, in_features]."""
    import torch

    out_f, chunks = packed.shape
    parts = [((packed >> (4 * idx)) & 0xF) for idx in range(8)]
    unpacked = torch.stack(parts, dim=-1).reshape(out_f, chunks * 8)
    return unpacked[:, :in_features].float()


def pack_uint4_dim0_to_int32(u4_tensor: Any) -> Any:
    """Pack uint8 values in [0, 15] along dim=0 (8 per int32) -> int32 [ceil(out_f/8), cols]."""
    return pack_uint4_to_int32(u4_tensor.transpose(0, 1).contiguous()).transpose(0, 1).contiguous()


def unpack_int32_dim0_to_uint4(packed: Any, out_features: int) -> Any:
    """Unpack int32 tensor [ceil(out_f/8), cols] packed along dim=0 -> float32 [out_f, cols]."""
    return unpack_int32_to_uint4(packed.transpose(0, 1).contiguous(), out_features).transpose(0, 1).contiguous()


def pack_int8_to_int32(i8_tensor: Any) -> Any:
    """Pack int8 values along dim=1 with +128 offset (4 bytes per int32) -> int32."""
    import torch

    out_f, in_f = i8_tensor.shape
    pad = (4 - (in_f % 4)) % 4
    t = i8_tensor.to(torch.int32) + 128
    if pad:
        t = torch.nn.functional.pad(t, (0, pad), value=0)
    reshaped = t.reshape(out_f, -1, 4)
    packed = torch.zeros((out_f, reshaped.shape[1]), dtype=torch.int32, device=t.device)
    for idx in range(4):
        packed |= (reshaped[:, :, idx] & 0xFF) << (8 * idx)
    return packed


def unpack_int32_to_int8(packed: Any, in_features: int) -> Any:
    """Unpack int32 tensor [out_f, ceil(in_f/4)] with -128 offset -> float32 [out_f, in_f]."""
    import torch

    out_f, chunks = packed.shape
    parts = [(((packed >> (8 * idx)) & 0xFF) - 128) for idx in range(4)]
    unpacked = torch.stack(parts, dim=-1).reshape(out_f, chunks * 4)
    return unpacked[:, :in_features].float()


def _quantize_grouped_4bit(
    w_scaled: Any,
    group_size: int,
) -> tuple[Any, Any, Any, Any]:
    """Asymmetric per-group uint4 quantization returning (q_u4, w_scale, zero_point, w_hat)."""
    import torch

    out_f, in_f = w_scaled.shape
    eff_gs = group_size if (group_size > 0 and in_f % group_size == 0) else in_f
    n_groups = in_f // eff_gs
    w_g = w_scaled.reshape(out_f, n_groups, eff_gs)
    w_min = w_g.amin(dim=-1, keepdim=True)
    w_max = w_g.amax(dim=-1, keepdim=True)
    scale = ((w_max - w_min) / 15.0).clamp(min=1e-8)
    zp = torch.round(-w_min / scale).clamp(0, 15)
    q = torch.round(w_g / scale + zp).clamp(0, 15).to(torch.uint8)
    w_hat = ((q.float() - zp) * scale).reshape(out_f, in_f)
    return q.reshape(out_f, in_f), scale.squeeze(-1), zp.squeeze(-1).to(torch.int32), w_hat


_AWQ_SLAB_ALPHA_GRID: tuple[float, ...] = (0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0)
_AWQ_FALLBACK_ALPHA_GRID: tuple[float, ...] = (0.0, 0.25, 0.5, 0.75)
_AWQ_MAX_SLAB_SEQS = 16
_AWQ_MAX_ACT_TOKENS = 512


def _subsample_activation_rows(x_2d: Any, max_rows: int = _AWQ_MAX_ACT_TOKENS) -> Any:
    """Deterministically subsample token rows from [T, in_f] to at most max_rows."""
    import torch

    n_rows = int(x_2d.shape[0])
    if n_rows <= max_rows:
        return x_2d
    idx = torch.linspace(0, n_rows - 1, steps=max_rows, device=x_2d.device).long()
    return x_2d.index_select(0, idx)


class _AWQActivationSlabRunner:
    """Streams 1 decoder layer at a time against a ping-pong ActivationSlab (§3.4)."""

    def __init__(
        self,
        model_dir: Path,
        topo: ModelTopology,
        calib_token_ids: list[list[int]],
        *,
        device: Any,
        max_seqs: int = _AWQ_MAX_SLAB_SEQS,
        max_act_tokens: int = _AWQ_MAX_ACT_TOKENS,
    ) -> None:
        import torch
        from transformers import AutoConfig

        from quantlab_engine.profiler.activation_slab import (
            MAX_SLAB_BYTES,
            ActivationSlab,
            compute_max_slab_sequences,
        )
        from quantlab_engine.profiler.unified_profiler import _resolve_language_backbone

        self.device = device
        self.work_dtype = torch.bfloat16 if device.type == "cuda" else torch.float32
        self.max_act_tokens = max(16, int(max_act_tokens))
        self.enabled = False
        self.layers: Any = None
        self.rotary_emb: Any = None
        self.layer_prefix_base: str = "model.layers."
        self.slab: Any = None
        self.id_batches: list[Any] = []
        self.mask_batches: list[Any] = []

        if not calib_token_ids or not (model_dir / "config.json").is_file():
            return

        # Trim/pad calibration token rows to uniform rectangular [N, seq_len]
        raw_rows = [list(map(int, r[:512])) for r in calib_token_ids if r]
        if not raw_rows:
            return
        seq_len = max(1, min(512, max(len(r) for r in raw_rows)))
        elem_bytes = 2 if self.work_dtype in (torch.bfloat16, torch.float16) else 4
        max_fit = compute_max_slab_sequences(
            seq_len,
            max(1, int(topo.arch.hidden_size)),
            elem_bytes=elem_bytes,
            max_bytes=MAX_SLAB_BYTES,
            max_cap=max_seqs,
        )
        rows = raw_rows[:max_fit]
        padded_ids: list[list[int]] = []
        padded_mask: list[list[int]] = []
        for r in rows:
            if len(r) < seq_len:
                pad_n = seq_len - len(r)
                padded_ids.append(r + [0] * pad_n)
                padded_mask.append([1] * len(r) + [0] * pad_n)
            else:
                padded_ids.append(r[:seq_len])
                padded_mask.append([1] * seq_len)

        cfg = AutoConfig.from_pretrained(str(model_dir), local_files_only=True)
        with torch.device("meta"):
            meta_model = build_meta_model_from_config(cfg, attn_implementation="eager")
        core_model, layers, _norm_mod, _lm_head, layer_prefix_base = _resolve_language_backbone(
            meta_model
        )
        rotary_emb = None
        if hasattr(core_model, "rotary_emb"):
            rotary_cls = type(core_model.rotary_emb)
            text_cfg = getattr(cfg, "text_config", cfg)
            rotary_emb = rotary_cls(config=text_cfg).to(device)

        micro_bs = 4 if device.type == "cuda" else 2
        ids_t = torch.tensor(padded_ids, dtype=torch.long)
        mask_t = torch.tensor(padded_mask, dtype=torch.long)
        self.id_batches = [
            ids_t[i : i + micro_bs] for i in range(0, int(ids_t.shape[0]), micro_bs)
        ]
        self.mask_batches = [
            mask_t[i : i + micro_bs] for i in range(0, int(mask_t.shape[0]), micro_bs)
        ]
        self.layers = layers
        self.rotary_emb = rotary_emb
        self.layer_prefix_base = layer_prefix_base
        self.slab = ActivationSlab(micro_batch_size=micro_bs, max_bytes=MAX_SLAB_BYTES)
        self.enabled = True

    def on_embed(self, weights: Mapping[str, Any]) -> None:
        if not self.enabled:
            return
        import torch

        emb_w = weights.get("model.embed_tokens.weight")
        if emb_w is None:
            emb_w = next(
                (v for k, v in weights.items() if "embed_tokens.weight" in k),
                next(iter(weights.values()), None),
            )
        if emb_w is None:
            return
        with torch.inference_mode():
            emb_gpu = emb_w.to(device=self.device, dtype=self.work_dtype)
            self.slab.set_batches(
                [torch.nn.functional.embedding(b.to(self.device), emb_gpu) for b in self.id_batches]
            )
            del emb_gpu

    def run_layer_and_capture(
        self,
        layer_idx: int,
        weights: Mapping[str, Any],
    ) -> dict[str, Any]:
        """Run one decoder layer against the ping-pong slab and return per-linear input activations."""
        if not self.enabled or self.slab is None or len(self.slab) == 0:
            return {}
        if layer_idx < 0 or layer_idx >= len(self.layers):
            return {}

        import torch
        from torch import nn

        from quantlab_engine.profiler.unified_profiler import _make_causal_mask, _strip_prefix

        layer_mod = self.layers[layer_idx]
        prefix = f"{self.layer_prefix_base}{layer_idx}."
        for wk in weights:
            idx_pos = wk.find(f"layers.{layer_idx}.")
            if idx_pos >= 0:
                prefix = wk[: idx_pos + len(f"layers.{layer_idx}.")]
                break
            h_pos = wk.find(f".h.{layer_idx}.")
            if h_pos >= 0:
                prefix = wk[: h_pos + len(f".h.{layer_idx}.")]
                break

        captured_chunks: dict[str, list[Any]] = {}
        active_valid_mask: list[Any] = [None]
        handles = []
        n_batches = max(1, len(self.slab))
        per_batch_cap = max(16, (self.max_act_tokens + n_batches - 1) // n_batches)

        def _make_hook(proj_full_name: str):
            def _hook(_mod: Any, inp: tuple[Any, ...], _out: Any) -> None:
                if not inp or not torch.is_tensor(inp[0]):
                    return
                x = inp[0].detach().reshape(-1, inp[0].shape[-1])
                vm = active_valid_mask[0]
                if vm is not None and int(vm.numel()) == int(x.shape[0]):
                    x = x[vm]
                if int(x.shape[0]) == 0:
                    return
                x_sub = _subsample_activation_rows(x, max_rows=per_batch_cap)
                captured_chunks.setdefault(proj_full_name, []).append(
                    x_sub.to(device="cpu", dtype=torch.float16)
                )

            return _hook

        sub_sd = _strip_prefix(dict(weights), prefix)
        layer_param_keys = {k for k, _ in layer_mod.named_parameters()} | {
            k for k, _ in layer_mod.named_buffers()
        }
        sub_sd = pack_fused_moe_experts_for_state_dict(sub_sd, layer_param_keys)
        try:
            with torch.inference_mode():
                layer_mod.to_empty(device=self.device)
                layer_mod.load_state_dict(sub_sd, strict=False, assign=True)
                layer_mod.to(device=self.device, dtype=self.work_dtype)
                layer_mod.eval()

                for sub_name, sub_mod in layer_mod.named_modules():
                    if isinstance(sub_mod, nn.Linear):
                        full_name = f"{prefix}{sub_name}.weight"
                        if is_awq_quantizable_tensor(full_name):
                            handles.append(sub_mod.register_forward_hook(_make_hook(full_name)))

                for b_idx in range(len(self.slab)):
                    batch_cpu = self.slab.get_batch(b_idx)
                    mask_cpu = self.mask_batches[b_idx]
                    bs, sl, _ = batch_cpu.shape
                    hs = batch_cpu.to(device=self.device, dtype=self.work_dtype)
                    pos_ids = torch.arange(sl, device=self.device).unsqueeze(0).expand(bs, sl)
                    cmask = _make_causal_mask(
                        bs, sl, self.work_dtype, self.device, attention_mask=mask_cpu
                    )
                    pos_emb = self.rotary_emb(hs, pos_ids) if self.rotary_emb is not None else None
                    active_valid_mask[0] = (mask_cpu.to(self.device) != 0).reshape(-1)
                    out = layer_mod(
                        hs,
                        attention_mask=cmask,
                        position_ids=pos_ids,
                        position_embeddings=pos_emb,
                    )
                    if isinstance(out, tuple):
                        out = out[0]
                    self.slab.replace_batch(b_idx, out)
        finally:
            active_valid_mask[0] = None
            for h in handles:
                h.remove()
            layer_mod.to("meta")
            del sub_sd
            if self.device.type == "cuda":
                torch.cuda.empty_cache()

        activations: dict[str, Any] = {}
        for name, chunks in captured_chunks.items():
            cat = torch.cat(chunks, dim=0)
            activations[name] = _subsample_activation_rows(cat, max_rows=self.max_act_tokens)
        return activations

    def close(self) -> None:
        if self.slab is not None:
            self.slab.clear()
        self.enabled = False


def _search_coupled_awq_scale(
    group_items: list[tuple[str, Any, TensorQuantOption]],
    assets: SharedModelAssets,
    *,
    device: Any,
    layer_activations: Mapping[str, Any] | None = None,
) -> np.ndarray:
    """Search one shared AWQ salience exponent minimizing true layer forward MSE on activation slabs (§3.4)."""
    import torch

    assert group_items
    first_w = group_items[0][1].detach().float()
    if first_w.ndim != 2:
        first_w = first_w.reshape(first_w.shape[0], -1)
    in_f = int(first_w.shape[1])

    # If all options are >=8-bit or shapes disagree, return identity scale.
    if all(round(opt.bits_per_weight) >= 8 for _, _, opt in group_items):
        return np.ones((in_f,), dtype=np.float32)

    # Check whether true ping-pong activation slab tensors are available for this coupled group.
    shared_x: Any | None = None
    if layer_activations:
        for name, _, _ in group_items:
            cand_x = layer_activations.get(name)
            if cand_x is not None and int(cand_x.shape[-1]) == in_f and int(cand_x.shape[0]) > 0:
                shared_x = cand_x.detach().to(device=device, dtype=torch.float32)
                break

    s_accum = torch.zeros((in_f,), dtype=torch.float32, device=device)
    s_count = 0
    prepared: list[tuple[Any, Any, int, Any | None]] = []
    for name, weight, opt in group_items:
        w = weight.detach().to(device=device, dtype=torch.float32)
        if w.ndim != 2:
            w = w.reshape(w.shape[0], -1)
        if int(w.shape[1]) != in_f:
            return np.ones((in_f,), dtype=np.float32)

        x_item: Any | None = None
        if layer_activations and name in layer_activations:
            raw_x = layer_activations[name]
            if raw_x is not None and int(raw_x.shape[-1]) == in_f and int(raw_x.shape[0]) > 0:
                x_item = raw_x.detach().to(device=device, dtype=torch.float32)
        if x_item is None:
            x_item = shared_x

        h_arr = assets.diag_hessian.get(name)
        act_arr = assets.act_abs_max.get(name)
        if h_arr is not None:
            h_vec = torch.as_tensor(h_arr, dtype=torch.float32, device=device).clamp(min=1e-8)
        else:
            h_vec = torch.ones(in_f, dtype=torch.float32, device=device)
        if h_vec.shape[0] != in_f:
            h_vec = torch.ones(in_f, dtype=torch.float32, device=device)

        if x_item is not None:
            # True AWQ channel salience: per-channel mean absolute activation from real slab
            s_i = x_item.abs().mean(dim=0).clamp(min=1e-4)
        elif act_arr is not None and len(act_arr) == in_f:
            s_i = torch.as_tensor(act_arr, dtype=torch.float32, device=device).clamp(min=1e-4)
        else:
            s_i = torch.sqrt(h_vec).clamp(min=1e-4)
        s_i = (s_i / s_i.mean().clamp(min=1e-6)).clamp(min=0.1, max=10.0)
        s_accum += s_i
        s_count += 1
        eff_gs = opt.group_size or 128
        prepared.append((w, h_vec, eff_gs, x_item))

    s_base = (s_accum / max(1, s_count)).clamp(min=0.1, max=10.0)
    use_act_mse = any(x_item is not None for _, _, _, x_item in prepared)
    alpha_grid = _AWQ_SLAB_ALPHA_GRID if use_act_mse else _AWQ_FALLBACK_ALPHA_GRID
    best_err = float("inf")
    best_s: Any = None
    with torch.inference_mode():
        for alpha in alpha_grid:
            awq_s = torch.pow(s_base, alpha).clamp(min=0.1, max=10.0)
            total_err = 0.0
            for w, h_vec, eff_gs, x_item in prepared:
                w_scaled = w * awq_s.unsqueeze(0)
                _, _, _, w_hat = _quantize_grouped_4bit(w_scaled, eff_gs)
                deq = w_hat / awq_s.unsqueeze(0)
                diff = w - deq
                if x_item is not None:
                    # Exact layer forward output MSE: || X @ (W - W_hat)^T ||_F^2 / T
                    out_diff = torch.nn.functional.linear(x_item, diff)
                    total_err += float((out_diff * out_diff).mean().item())
                else:
                    total_err += float(((diff * diff) * h_vec.unsqueeze(0)).sum().item())
            if total_err < best_err:
                best_err = total_err
                best_s = awq_s

    assert best_s is not None
    return best_s.detach().cpu().numpy().astype(np.float32)


def _compute_awq_params_with_scale(
    weight: Any,
    option: TensorQuantOption,
    awq_scale_np: np.ndarray,
    *,
    device: Any | None = None,
) -> CachedAWQTensorParams:
    """Compute packed quantization scale & zero_point given a fixed AWQ input scale."""
    import torch

    dev = device if device is not None else torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    w = weight.detach().to(device=dev, dtype=torch.float32)
    if w.ndim != 2:
        w = w.reshape(w.shape[0], -1)
    out_f, in_f = w.shape
    bits = 8 if round(option.bits_per_weight) >= 8 else 4

    if bits == 8:
        max_abs = w.abs().amax(dim=-1, keepdim=True).clamp(min=1e-8)
        w_scale = (max_abs / 127.0).squeeze(-1).cpu().numpy().astype(np.float32)
        zp = np.zeros((out_f,), dtype=np.int32)
        return CachedAWQTensorParams(
            option_id=option.option_id,
            bits=8,
            group_size=None,
            awq_scale=np.ones((in_f,), dtype=np.float32),
            weight_scale=w_scale,
            weight_zero_point=zp,
        )

    eff_gs = option.group_size or 128
    awq_s = torch.as_tensor(awq_scale_np, dtype=torch.float32, device=dev)
    with torch.inference_mode():
        w_scaled = w * awq_s.unsqueeze(0)
        _, w_scale, zp, _ = _quantize_grouped_4bit(w_scaled, eff_gs)
    return CachedAWQTensorParams(
        option_id=option.option_id,
        bits=4,
        group_size=eff_gs,
        awq_scale=np.asarray(awq_scale_np, dtype=np.float32).copy(),
        weight_scale=w_scale.detach().cpu().numpy().astype(np.float32),
        weight_zero_point=zp.detach().cpu().numpy().astype(np.int32),
    )


def search_awq_params_for_tensor(
    name: str,
    weight: Any,
    option: TensorQuantOption,
    assets: SharedModelAssets,
) -> CachedAWQTensorParams:
    """Search salience exponent alpha in {0.0, 0.25, 0.5, 0.75} minimizing weighted MSE."""
    import torch

    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    scale_np = _search_coupled_awq_scale([(name, weight, option)], assets, device=device)
    return _compute_awq_params_with_scale(weight, option, scale_np, device=device)


def apply_cached_awq_quant_dequant(
    weight: Any,
    params: CachedAWQTensorParams,
    *,
    unscale_on_dequant: bool = False,
) -> tuple[Any, Any, Any | None, Any]:
    """Deterministically pack + dequantize one weight tensor from cached AWQ params.

    When unscale_on_dequant=False (the default for upstream-folded layers), dequantized weights
    match standard compressed-tensors WNA16 pack-quantized runtime semantics bit-for-bit.
    Returns: (packed_int32, weight_scale_bf16, packed_zp_or_none, dequant_bf16)
    """
    import torch

    w = weight.detach().float().cpu()
    if w.ndim != 2:
        w = w.reshape(w.shape[0], -1)
    out_f, in_f = w.shape

    if params.bits == 8:
        ws = torch.from_numpy(params.weight_scale).reshape(out_f, 1)
        ws_bf16 = ws.to(torch.bfloat16).contiguous()
        ws_f = ws_bf16.float().clamp(min=1e-8)
        q_i8 = torch.round(w / ws_f).clamp(-127, 127).to(torch.int8)
        packed = pack_int8_to_int32(q_i8).contiguous()
        deq = (q_i8.float() * ws_f).to(torch.bfloat16)
        return packed, ws_bf16, None, deq

    awq_s = torch.from_numpy(params.awq_scale).unsqueeze(0)
    w_scale_bf16 = torch.from_numpy(params.weight_scale).to(torch.bfloat16).contiguous()
    w_scale = w_scale_bf16.float()
    zp = torch.from_numpy(params.weight_zero_point).clamp(0, 15).to(torch.uint8)
    eff_gs = params.group_size if (params.group_size and in_f % params.group_size == 0) else in_f
    n_groups = in_f // eff_gs

    w_scaled = (w * awq_s).reshape(out_f, n_groups, eff_gs)
    ws_exp = w_scale.unsqueeze(-1)
    zp_exp = zp.float().unsqueeze(-1)
    q_u4 = torch.round(w_scaled / ws_exp + zp_exp).clamp(0, 15).to(torch.uint8).reshape(out_f, in_f)
    packed = pack_uint4_to_int32(q_u4).contiguous()
    packed_zp = pack_uint4_dim0_to_int32(zp).contiguous()

    unpacked = unpack_int32_to_uint4(packed, in_f).reshape(out_f, n_groups, eff_gs)
    deq_f32 = ((unpacked - zp_exp) * ws_exp).reshape(out_f, in_f)
    if unscale_on_dequant:
        deq_f32 = deq_f32 / awq_s
    return packed, w_scale_bf16, packed_zp, deq_f32.to(torch.bfloat16)


def _fold_upstream_div(
    mod_w: dict[str, Any],
    weight_key: str,
    bias_key: str | None,
    scale_np: np.ndarray,
) -> None:
    """Fold 1 / awq_scale into upstream 1D norm or 2D linear output rows in-place on mod_w."""
    import torch

    s_t = torch.from_numpy(scale_np).float()
    w = mod_w[weight_key]
    w_dev = w.device
    w_dtype = w.dtype
    w_f32 = w.detach().float().cpu()
    if w_f32.ndim == 1 and w_f32.shape[0] == s_t.shape[0]:
        mod_w[weight_key] = (w_f32 / s_t).to(device=w_dev, dtype=w_dtype)
    elif w_f32.ndim == 2 and w_f32.shape[0] == s_t.shape[0]:
        mod_w[weight_key] = (w_f32 / s_t.unsqueeze(1)).to(device=w_dev, dtype=w_dtype)

    if bias_key and bias_key in mod_w:
        b = mod_w[bias_key]
        b_f32 = b.detach().float().cpu()
        if b_f32.ndim == 1 and b_f32.shape[0] == s_t.shape[0]:
            mod_w[bias_key] = (b_f32 / s_t).to(device=b.device, dtype=b.dtype)


def prepare_folded_awq_layer(
    weights: Mapping[str, Any],
    topo: ModelTopology,
    option: TensorQuantOption,
    assets: SharedModelAssets,
    *,
    learned: dict[str, CachedAWQTensorParams],
    tensor_options: Mapping[str, TensorQuantOption] | None = None,
    layer_activations: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Compute coupled AWQ scales and fold inverse 1/s into upstream weights per layer (F-01)."""
    import torch

    mod_w = dict(weights)
    prefix = ""
    for k in mod_w:
        m = _LAYER_PREFIX_RE.match(k)
        if m:
            prefix = m.group(1)
            break
    if not prefix:
        return mod_w

    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

    def _opt(name: str) -> TensorQuantOption:
        return tensor_options.get(name, option) if tensor_options else option

    # 1. Self-attention o_proj <- v_proj (exact 1:1 channel fold ONLY when MHA, not GQA)
    v_w_name = f"{prefix}self_attn.v_proj.weight"
    v_b_name = f"{prefix}self_attn.v_proj.bias"
    o_w_name = f"{prefix}self_attn.o_proj.weight"
    if o_w_name in mod_w and is_awq_quantizable_tensor(o_w_name):
        if o_w_name in learned:
            s_o = learned[o_w_name].awq_scale
        elif (
            topo.arch.num_attention_heads == topo.arch.num_key_value_heads
            and v_w_name in mod_w
            and mod_w[v_w_name].shape[0] == mod_w[o_w_name].shape[1]
        ):
            s_o = _search_coupled_awq_scale(
                [(o_w_name, mod_w[o_w_name], _opt(o_w_name))],
                assets,
                device=device,
                layer_activations=layer_activations,
            )
        else:
            s_o = np.ones((int(mod_w[o_w_name].shape[1]),), dtype=np.float32)

        if (
            topo.arch.num_attention_heads == topo.arch.num_key_value_heads
            and v_w_name in mod_w
            and mod_w[v_w_name].shape[0] == s_o.shape[0]
            and not np.allclose(s_o, 1.0)
        ):
            _fold_upstream_div(mod_w, v_w_name, v_b_name if v_b_name in mod_w else None, s_o)
        if o_w_name not in learned:
            learned[o_w_name] = _compute_awq_params_with_scale(mod_w[o_w_name], _opt(o_w_name), s_o, device=device)

    # 2. MLP down_proj <- up_proj (dense + MoE per-expert up_proj -> down_proj pairs)
    down_pairs: list[tuple[str, str, str]] = [
        (f"{prefix}mlp.up_proj.weight", f"{prefix}mlp.up_proj.bias", f"{prefix}mlp.down_proj.weight")
    ]
    for k in sorted(mod_w.keys()):
        if not k.startswith(prefix):
            continue
        rel = k[len(prefix) :]
        em = _EXPERT_PROJ_RE.match(rel)
        if em and em.group(2) == "down_proj":
            up_k = f"{prefix}{em.group(1)}up_proj.weight"
            up_b = f"{prefix}{em.group(1)}up_proj.bias"
            down_pairs.append((up_k, up_b, k))

    for up_w_name, up_b_name, down_w_name in down_pairs:
        if down_w_name not in mod_w or not is_awq_quantizable_tensor(down_w_name):
            continue
        if down_w_name in learned:
            s_down = learned[down_w_name].awq_scale
        elif up_w_name in mod_w and mod_w[up_w_name].shape[0] == mod_w[down_w_name].shape[1]:
            s_down = _search_coupled_awq_scale(
                [(down_w_name, mod_w[down_w_name], _opt(down_w_name))],
                assets,
                device=device,
                layer_activations=layer_activations,
            )
        else:
            s_down = np.ones((int(mod_w[down_w_name].shape[1]),), dtype=np.float32)

        if up_w_name in mod_w and mod_w[up_w_name].shape[0] == s_down.shape[0] and not np.allclose(s_down, 1.0):
            _fold_upstream_div(mod_w, up_w_name, up_b_name if up_b_name in mod_w else None, s_down)
        if down_w_name not in learned:
            learned[down_w_name] = _compute_awq_params_with_scale(
                mod_w[down_w_name], _opt(down_w_name), s_down, device=device
            )

    # 3. Coupled input_layernorm -> (q_proj, k_proj, v_proj)
    in_norm_w = f"{prefix}input_layernorm.weight"
    in_norm_b = f"{prefix}input_layernorm.bias"
    qkv_names = [
        f"{prefix}self_attn.q_proj.weight",
        f"{prefix}self_attn.k_proj.weight",
        f"{prefix}self_attn.v_proj.weight",
    ]
    qkv_present = [n for n in qkv_names if n in mod_w and is_awq_quantizable_tensor(n)]
    if qkv_present:
        if all(n in learned for n in qkv_present):
            s_qkv = learned[qkv_present[0]].awq_scale
        elif in_norm_w in mod_w and mod_w[in_norm_w].shape[0] == mod_w[qkv_present[0]].shape[1]:
            s_qkv = _search_coupled_awq_scale(
                [(n, mod_w[n], _opt(n)) for n in qkv_present],
                assets,
                device=device,
                layer_activations=layer_activations,
            )
        else:
            s_qkv = np.ones((int(mod_w[qkv_present[0]].shape[1]),), dtype=np.float32)

        if in_norm_w in mod_w and mod_w[in_norm_w].shape[0] == s_qkv.shape[0] and not np.allclose(s_qkv, 1.0):
            _fold_upstream_div(mod_w, in_norm_w, in_norm_b if in_norm_b in mod_w else None, s_qkv)
        for n in qkv_present:
            if n not in learned:
                learned[n] = _compute_awq_params_with_scale(mod_w[n], _opt(n), s_qkv, device=device)

    # 4. Coupled post_attention_layernorm -> (gate_proj, up_proj [+ MoE expert gate_proj/up_proj])
    #    Skip folding into post_attention_layernorm when MoE routers share that norm output so
    #    unquantized router weights remain bit-exact and routing logits are never distorted.
    has_layer_router = any(is_moe_router_tensor(k) for k in mod_w)
    post_norm_w = f"{prefix}post_attention_layernorm.weight"
    post_norm_b = f"{prefix}post_attention_layernorm.bias"
    mlp_names = [f"{prefix}mlp.gate_proj.weight", f"{prefix}mlp.up_proj.weight"]
    for k in sorted(mod_w.keys()):
        if not k.startswith(prefix):
            continue
        em = _EXPERT_PROJ_RE.match(k[len(prefix) :])
        if em and em.group(2) in ("gate_proj", "up_proj"):
            mlp_names.append(k)
    mlp_present = [n for n in dict.fromkeys(mlp_names) if n in mod_w and is_awq_quantizable_tensor(n)]
    if mlp_present:
        if all(n in learned for n in mlp_present):
            s_mlp = learned[mlp_present[0]].awq_scale
        elif (
            not has_layer_router
            and post_norm_w in mod_w
            and mod_w[post_norm_w].shape[0] == mod_w[mlp_present[0]].shape[1]
        ):
            s_mlp = _search_coupled_awq_scale(
                [(n, mod_w[n], _opt(n)) for n in mlp_present],
                assets,
                device=device,
                layer_activations=layer_activations,
            )
        else:
            s_mlp = np.ones((int(mod_w[mlp_present[0]].shape[1]),), dtype=np.float32)

        if (
            not has_layer_router
            and post_norm_w in mod_w
            and mod_w[post_norm_w].shape[0] == s_mlp.shape[0]
            and not np.allclose(s_mlp, 1.0)
        ):
            _fold_upstream_div(mod_w, post_norm_w, post_norm_b if post_norm_b in mod_w else None, s_mlp)
        for n in mlp_present:
            if n not in learned:
                learned[n] = _compute_awq_params_with_scale(mod_w[n], _opt(n), s_mlp, device=device)

    # 5. Any remaining quantizable projection uses identity awq_scale=1
    for n in sorted(mod_w.keys()):
        if is_awq_quantizable_tensor(n) and n not in learned:
            s_id = np.ones((int(mod_w[n].shape[-1]),), dtype=np.float32)
            learned[n] = _compute_awq_params_with_scale(mod_w[n], _opt(n), s_id, device=device)

    return mod_w


def _awq_weights_spec(option: TensorQuantOption) -> dict[str, Any]:
    bits = 8 if round(option.bits_per_weight) >= 8 else 4
    return {
        "num_bits": bits,
        "type": "int",
        "symmetric": bits == 8,
        "strategy": "channel" if bits == 8 else "group",
        "group_size": None if bits == 8 else (option.group_size or 128),
    }


def _awq_spec_key(option: TensorQuantOption) -> tuple[int, bool, str, int | None]:
    spec = _awq_weights_spec(option)
    return (
        int(spec["num_bits"]),
        bool(spec["symmetric"]),
        str(spec["strategy"]),
        spec["group_size"],
    )


def build_awq_quant_config(
    option: TensorQuantOption,
    *,
    tensor_options: Mapping[str, TensorQuantOption] | None = None,
) -> dict[str, Any]:
    """Return HF compressed-tensors WNA16 pack-quantized config supporting mixed per-tensor groups."""
    default_key = _awq_spec_key(option)
    config_groups: dict[str, Any] = {
        "group_0": {
            "targets": ["Linear"],
            "weights": _awq_weights_spec(option),
        }
    }

    if tensor_options:
        by_spec: dict[tuple[int, bool, str, int | None], tuple[TensorQuantOption, list[str]]] = {}
        for tname, opt in sorted(tensor_options.items()):
            if tname == "*" or not is_awq_quantizable_tensor(tname):
                continue
            skey = _awq_spec_key(opt)
            if skey == default_key:
                continue
            mod_name = tname.removesuffix(".weight")
            if skey not in by_spec:
                by_spec[skey] = (opt, [mod_name])
            else:
                by_spec[skey][1].append(mod_name)

        for idx, (_skey, (opt, mod_targets)) in enumerate(sorted(by_spec.items()), start=1):
            config_groups[f"group_{idx}"] = {
                "targets": sorted(set(mod_targets)),
                "weights": _awq_weights_spec(opt),
            }

    return {
        "quant_method": "compressed-tensors",
        "format": "pack-quantized",
        "quantization_status": "compressed",
        "ignore": [
            "lm_head",
            "re:.*embed_tokens.*",
            "re:.*norm.*",
            "re:.*router.*",
            r"re:.*\.mlp\.gate$",
            "re:.*shared_expert_gate.*",
            "re:.*visual.*",
            "re:.*vision_tower.*",
            "re:.*vision_model.*",
            "re:.*multi_modal_projector.*",
            "re:.*mm_projector.*",
        ],
        "config_groups": config_groups,
    }


def run_layerwise_awq(
    model_dir: Path,
    topo: ModelTopology,
    option: TensorQuantOption,
    assets: SharedModelAssets,
    *,
    out_dir: Path | None = None,
    expected_digests: dict[str, str] | None = None,
    cached_params: dict[str, CachedAWQTensorParams] | None = None,
    tensor_options: Mapping[str, TensorQuantOption] | None = None,
    test_mode: bool = False,
) -> tuple[dict[str, str], dict[str, CachedAWQTensorParams], list[Path]]:
    """Stream 1 decoder layer at a time for coupled AWQ folding & sharded WNA16 emission (< 9 GiB RSS)."""
    import torch

    option.validate(test_mode=test_mode)
    if tensor_options:
        for opt in tensor_options.values():
            opt.validate(test_mode=test_mode)

    digests: dict[str, str] = {}
    learned: dict[str, CachedAWQTensorParams] = {} if cached_params is None else cached_params
    written_files: list[Path] = []
    writer: ShardedSafetensorsWriter | None = None

    if out_dir is not None:
        out_dir.mkdir(parents=True, exist_ok=True)
        copy_model_non_weight_files(model_dir, out_dir)
        writer = ShardedSafetensorsWriter(out_dir, max_shard_bytes=MAX_SHARD_BYTES)

    slab_runner: _AWQActivationSlabRunner | None = None
    if cached_params is None and assets.calib_token_ids:
        try:
            dev = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
            slab_runner = _AWQActivationSlabRunner(
                model_dir, topo, assets.calib_token_ids, device=dev
            )
            if not slab_runner.enabled:
                slab_runner = None
        except (OSError, RuntimeError, ValueError, KeyError, AttributeError):
            slab_runner = None

    try:
        for gkey, weights in iter_safetensors_layers(model_dir, topo, cast_fp32_to_bf16=True):
            layer_acts: dict[str, Any] | None = None
            if slab_runner is not None:
                if gkey == "embed":
                    slab_runner.on_embed(weights)
                elif gkey.startswith("layer."):
                    layer_idx = int(gkey.split(".", 1)[1])
                    layer_acts = slab_runner.run_layer_and_capture(layer_idx, weights)

            folded_weights = prepare_folded_awq_layer(
                weights,
                topo,
                option,
                assets,
                learned=learned,
                tensor_options=tensor_options,
                layer_activations=layer_acts,
            )
            for name, tensor in folded_weights.items():
                if is_awq_quantizable_tensor(name):
                    params = learned[name]
                    packed, w_scale, w_zp, _ = apply_cached_awq_quant_dequant(
                        tensor, params, unscale_on_dequant=False
                    )
                    base_name = name[: -len(".weight")]
                    p_key = f"{base_name}.weight_packed"
                    s_key = f"{base_name}.weight_scale"
                    z_key = f"{base_name}.weight_zero_point"
                    sh_key = f"{base_name}.weight_shape"
                    shape_t = torch.tensor(list(tensor.shape), dtype=torch.int64)

                    p_dig = tensor_sha256(packed)
                    if expected_digests is not None and expected_digests.get(p_key) != p_dig:
                        raise GateIntegrityError(
                            f"AWQ compressed tensor digest mismatch for '{p_key}': "
                            f"expected {str(expected_digests.get(p_key))[:16]}, got {p_dig[:16]}"
                        )
                    digests[p_key] = p_dig
                    digests[s_key] = tensor_sha256(w_scale)
                    digests[sh_key] = tensor_sha256(shape_t)

                    emit_items: list[tuple[str, Any]] = [
                        (p_key, packed),
                        (s_key, w_scale),
                        (sh_key, shape_t),
                    ]
                    if w_zp is not None:
                        digests[z_key] = tensor_sha256(w_zp)
                        emit_items.append((z_key, w_zp))

                    if writer is not None:
                        for k, v in emit_items:
                            writer.add_tensor(k, v)
                else:
                    t_cpu = tensor.detach().cpu().contiguous()
                    t_dig = tensor_sha256(t_cpu)
                    if expected_digests is not None and expected_digests.get(name) != t_dig:
                        raise GateIntegrityError(
                            f"AWQ non-quantized tensor digest mismatch for '{name}'"
                        )
                    digests[name] = t_dig
                    if writer is not None:
                        writer.add_tensor(name, t_cpu)

            del weights, folded_weights, layer_acts
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
    finally:
        if slab_runner is not None:
            slab_runner.close()

    if out_dir is not None and writer is not None:
        writer.finalize()

        cfg_path = out_dir / "config.json"
        if cfg_path.exists():
            cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
            cfg["quantization_config"] = build_awq_quant_config(
                option, tensor_options=tensor_options
            )
            cfg_part = out_dir / ".config.json.part"
            cfg_part.write_text(json.dumps(cfg, indent=2), encoding="utf-8")
            os_replace_with_retry(cfg_part, cfg_path)

        # Standard compressed-tensors export only (zero custom awq_scales.safetensors sidecar)
        for fp in sorted(out_dir.rglob("*")):
            if fp.is_file():
                written_files.append(fp)

    return digests, learned, written_files
