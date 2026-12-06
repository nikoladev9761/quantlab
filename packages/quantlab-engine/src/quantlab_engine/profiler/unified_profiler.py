"""Single-pass layer-streaming UnifiedModelProfiler (§3.1)."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

import numpy as np
from quantlab_core.ir.topology import HardwareProfile, ModelTopology
from quantlab_core.ports.codec import SharedModelAssets

from quantlab_engine.cache import ProfilerCache, compute_calib_sha256
from quantlab_engine.calib import load_default_calibration_texts, load_kld_reference_texts
from quantlab_engine.codecs.base_helpers import (
    enforce_stage_vram_cap,
    iter_safetensors_layers,
    set_oom_score_adj,
)
from quantlab_engine.profiler.activation_slab import ActivationSlab
from quantlab_engine.profiler.kld_tail_ref import save_kld_tail_ref


def _make_causal_mask(batch_size: int, seq_len: int, dtype: Any, device: Any) -> Any:
    import torch

    mask = torch.full((seq_len, seq_len), torch.finfo(dtype).min, dtype=dtype, device=device)
    mask = torch.triu(mask, diagonal=1)
    return mask.unsqueeze(0).unsqueeze(0).expand(batch_size, 1, seq_len, seq_len)


def _strip_prefix(state_dict: dict[str, Any], prefix: str) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for k, v in state_dict.items():
        if k.startswith(prefix):
            out[k[len(prefix) :]] = v
        else:
            out[k] = v
    return out


def _resolve_language_backbone(meta_model: Any) -> tuple[Any, Any, Any, Any, str]:
    """Resolve (core_model, layers, norm_mod, lm_head, layer_prefix) across CausalLM & VLM models (F-17)."""
    if hasattr(meta_model, "language_model"):
        lm = meta_model.language_model
        inner = getattr(lm, "model", lm)
        if hasattr(inner, "layers"):
            lm_head = getattr(lm, "lm_head", getattr(meta_model, "lm_head", None))
            prefix_base = "language_model.model" if hasattr(lm, "model") else "language_model"
            return inner, inner.layers, getattr(inner, "norm", None), lm_head, f"{prefix_base}.layers."
    core_model = getattr(meta_model, "model", meta_model)
    if hasattr(core_model, "layers"):
        return (
            core_model,
            core_model.layers,
            getattr(core_model, "norm", None),
            getattr(meta_model, "lm_head", None),
            "model.layers.",
        )
    transformer = getattr(meta_model, "transformer", None)
    if transformer is not None and hasattr(transformer, "h"):
        return (
            transformer,
            transformer.h,
            getattr(transformer, "ln_f", getattr(transformer, "norm", None)),
            getattr(meta_model, "lm_head", None),
            "transformer.h.",
        )
    raise AttributeError("Unable to locate transformer decoder layers on model skeleton")


class UnifiedModelProfiler:
    """Extracts diag_hessian, 0.999 outlier quantiles, gamma_l, and kld_tail_ref in ONE pass."""

    def __init__(self, cache_dir: Path) -> None:
        self.cache = ProfilerCache(cache_dir)

    def profile(
        self,
        model_dir: Path,
        topo: ModelTopology,
        hw: HardwareProfile,
        *,
        num_calib_samples: int | None = None,
        seq_len: int | None = None,
        micro_batch_size: int | None = None,
        test_mode: bool = False,
    ) -> SharedModelAssets:
        import torch
        from torch import nn
        from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer

        # Production defaults: 128 x 512 with micro_batch_size=1; lightweight defaults only when test_mode=True
        eff_samples = (16 if test_mode else 128) if num_calib_samples is None else int(num_calib_samples)
        eff_seq_len = (128 if test_mode else 512) if seq_len is None else int(seq_len)
        eff_micro_bs = (4 if test_mode else 1) if micro_batch_size is None else int(micro_batch_size)

        set_oom_score_adj(1000)
        enforce_stage_vram_cap(hw)

        calib_texts = load_default_calibration_texts(num_samples=eff_samples)
        kld_texts = load_kld_reference_texts()
        calib_sha = compute_calib_sha256(calib_texts, seq_len=eff_seq_len)
        kld_key = hashlib.sha256(
            json.dumps({"kld_texts": kld_texts, "seq_len": eff_seq_len}).encode("utf-8")
        ).hexdigest()[:16]

        cached = self.cache.load(topo.behavior_fingerprint, calib_sha, kld_key)
        if cached is not None:
            return cached

        tokenizer = AutoTokenizer.from_pretrained(str(model_dir), local_files_only=True)
        if tokenizer.pad_token_id is None:
            tokenizer.pad_token_id = tokenizer.eos_token_id or 0

        calib_enc = tokenizer(
            calib_texts,
            truncation=True,
            max_length=eff_seq_len,
            padding="max_length",
            return_tensors="pt",
        )
        kld_enc = tokenizer(
            kld_texts,
            truncation=True,
            max_length=eff_seq_len,
            padding="max_length",
            return_tensors="pt",
        )
        calib_ids_t = calib_enc["input_ids"]
        kld_ids_t = kld_enc["input_ids"]

        device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
        work_dtype = torch.bfloat16 if device.type == "cuda" else torch.float32

        cfg = AutoConfig.from_pretrained(str(model_dir), local_files_only=True)
        with torch.device("meta"):
            meta_model = AutoModelForCausalLM.from_config(cfg, attn_implementation="eager")

        core_model, layers, norm_mod, lm_head, layer_prefix_base = _resolve_language_backbone(meta_model)
        # Build analytical rotary_emb directly on compute device (tiny config buffers only)
        rotary_emb = None
        if hasattr(core_model, "rotary_emb"):
            rotary_cls = type(core_model.rotary_emb)
            text_cfg = getattr(cfg, "text_config", cfg)
            rotary_emb = rotary_cls(config=text_cfg).to(device)

        calib_slab = ActivationSlab(micro_batch_size=eff_micro_bs)
        kld_slab = ActivationSlab(micro_batch_size=eff_micro_bs)

        diag_hessian: dict[str, np.ndarray] = {}
        act_abs_max: dict[str, np.ndarray] = {}
        act_q999: dict[str, np.ndarray] = {}
        layer_sensitivity: dict[int, float] = {}
        embed_weight_cpu: Any = None
        tail_weights: dict[str, Any] = {}

        def _split_batches(tensor_2d: Any) -> list[Any]:
            return [
                tensor_2d[i : i + eff_micro_bs]
                for i in range(0, tensor_2d.shape[0], eff_micro_bs)
            ]

        calib_id_batches = _split_batches(calib_ids_t)
        kld_id_batches = _split_batches(kld_ids_t)

        with torch.inference_mode():
            for group_name, weights in iter_safetensors_layers(
                model_dir, topo, cast_fp32_to_bf16=True
            ):
                if group_name == "embed":
                    emb_w = weights.get("model.embed_tokens.weight")
                    if emb_w is None:
                        emb_w = next(
                            (v for k, v in weights.items() if "embed_tokens.weight" in k),
                            next(iter(weights.values())),
                        )
                    if topo.arch.tie_word_embeddings:
                        embed_weight_cpu = emb_w.clone()
                    emb_gpu = emb_w.to(device=device, dtype=work_dtype)
                    calib_slab.set_batches(
                        [torch.nn.functional.embedding(b.to(device), emb_gpu) for b in calib_id_batches]
                    )
                    kld_slab.set_batches(
                        [torch.nn.functional.embedding(b.to(device), emb_gpu) for b in kld_id_batches]
                    )
                    del emb_gpu

                elif group_name.startswith("layer."):
                    layer_idx = int(group_name.split(".")[1])
                    layer_mod = layers[layer_idx]
                    layer_mod.to_empty(device=device)
                    # Detect actual key prefix present in shard (supports CausalLM and VLM checkpoints)
                    prefix = f"{layer_prefix_base}{layer_idx}."
                    for wk in weights:
                        idx_pos = wk.find(f"layers.{layer_idx}.")
                        if idx_pos >= 0:
                            prefix = wk[: idx_pos + len(f"layers.{layer_idx}.")]
                            break
                        h_pos = wk.find(f".h.{layer_idx}.")
                        if h_pos >= 0:
                            prefix = wk[: h_pos + len(f".h.{layer_idx}.")]
                            break
                    sub_sd = _strip_prefix(weights, prefix)
                    layer_mod.load_state_dict(sub_sd, strict=False, assign=True)
                    layer_mod.to(device=device, dtype=work_dtype)
                    layer_mod.eval()

                    # Accumulators per linear projection inside this layer (true 0.999 empirical quantile)
                    sum_sq: dict[str, Any] = {}
                    tok_count: dict[str, int] = {}
                    abs_max: dict[str, Any] = {}
                    q999_sum: dict[str, Any] = {}
                    q999_batches: dict[str, int] = {}
                    handles = []

                    def _make_hook(
                        proj_full_name: str,
                        _sum_sq: dict[str, Any] = sum_sq,
                        _tok_count: dict[str, int] = tok_count,
                        _abs_max: dict[str, Any] = abs_max,
                        _q999_sum: dict[str, Any] = q999_sum,
                        _q999_batches: dict[str, int] = q999_batches,
                    ):
                        def _hook(_mod: Any, inp: tuple[Any, ...], _out: Any) -> None:
                            x = inp[0].detach().float().reshape(-1, inp[0].shape[-1])
                            x_abs = x.abs()
                            sq = (x * x).sum(dim=0).cpu()
                            mx = x_abs.amax(dim=0).cpu()
                            # True empirical per-channel 0.999 quantile over tokens in the activation batch
                            batch_q999 = torch.quantile(x_abs, 0.999, dim=0).cpu()
                            if proj_full_name not in _sum_sq:
                                _sum_sq[proj_full_name] = sq
                                _tok_count[proj_full_name] = int(x.shape[0])
                                _abs_max[proj_full_name] = mx
                                _q999_sum[proj_full_name] = batch_q999
                                _q999_batches[proj_full_name] = 1
                            else:
                                _sum_sq[proj_full_name] += sq
                                _tok_count[proj_full_name] += int(x.shape[0])
                                _abs_max[proj_full_name] = torch.maximum(_abs_max[proj_full_name], mx)
                                _q999_sum[proj_full_name] += batch_q999
                                _q999_batches[proj_full_name] += 1

                        return _hook

                    for sub_name, sub_mod in layer_mod.named_modules():
                        if isinstance(sub_mod, nn.Linear):
                            full_name = f"{prefix}{sub_name}.weight"
                            handles.append(sub_mod.register_forward_hook(_make_hook(full_name)))

                    new_calib: list[Any] = []
                    rel_gain_accum = 0.0
                    rel_gain_count = 0
                    for batch_cpu in calib_slab.iter_batches():
                        bs, sl, _ = batch_cpu.shape
                        hs = batch_cpu.to(device=device, dtype=work_dtype)
                        pos_ids = torch.arange(sl, device=device).unsqueeze(0).expand(bs, sl)
                        cmask = _make_causal_mask(bs, sl, work_dtype, device)
                        pos_emb = rotary_emb(hs, pos_ids) if rotary_emb is not None else None
                        out = layer_mod(
                            hs,
                            attention_mask=cmask,
                            position_ids=pos_ids,
                            position_embeddings=pos_emb,
                        )
                        if isinstance(out, tuple):
                            out = out[0]
                        delta_norm = (out.float() - hs.float()).norm().item()
                        in_norm = max(hs.float().norm().item(), 1e-6)
                        rel_gain_accum += 1.0 + delta_norm / in_norm
                        rel_gain_count += 1
                        new_calib.append(out)
                    calib_slab.set_batches(new_calib)

                    for h in handles:
                        h.remove()

                    # Forward KLD slab cleanly (no Hessian hooks needed on disjoint KLD text)
                    new_kld: list[Any] = []
                    for batch_cpu in kld_slab.iter_batches():
                        bs, sl, _ = batch_cpu.shape
                        hs = batch_cpu.to(device=device, dtype=work_dtype)
                        pos_ids = torch.arange(sl, device=device).unsqueeze(0).expand(bs, sl)
                        cmask = _make_causal_mask(bs, sl, work_dtype, device)
                        pos_emb = rotary_emb(hs, pos_ids) if rotary_emb is not None else None
                        out = layer_mod(
                            hs,
                            attention_mask=cmask,
                            position_ids=pos_ids,
                            position_embeddings=pos_emb,
                        )
                        if isinstance(out, tuple):
                            out = out[0]
                        new_kld.append(out)
                    kld_slab.set_batches(new_kld)

                    for proj_name, sq_sum in sum_sq.items():
                        cnt = max(1, tok_count[proj_name])
                        diag_hessian[proj_name] = (sq_sum / float(cnt)).numpy().astype(np.float32)
                        mx_arr = abs_max[proj_name].numpy().astype(np.float32)
                        act_abs_max[proj_name] = mx_arr
                        nb = max(1, q999_batches[proj_name])
                        act_q999[proj_name] = (q999_sum[proj_name] / float(nb)).numpy().astype(np.float32)

                    avg_gain = rel_gain_accum / max(1, rel_gain_count)
                    # Extra protection on attention-sink layers 0, 1 and final decoder layer
                    if layer_idx in (0, 1, topo.arch.num_hidden_layers - 1):
                        avg_gain *= 1.5
                    layer_sensitivity[layer_idx] = round(avg_gain, 6)

                    layer_mod.to("meta")
                    del sub_sd
                    if device.type == "cuda":
                        torch.cuda.empty_cache()

                elif group_name == "tail":
                    tail_weights.update(weights)

            # Compute final KLD Top-128 + p_tail zstd reference at lm_head
            if norm_mod is not None:
                norm_mod.to_empty(device=device)
                norm_sd = _strip_prefix(tail_weights, "model.norm.")
                if "weight" not in norm_sd:
                    for tk, tv in tail_weights.items():
                        if "norm" in tk and tk.endswith((".weight", ".bias")):
                            norm_sd[tk.rsplit(".", 1)[-1]] = tv
                norm_mod.load_state_dict(norm_sd, strict=False, assign=True)
                norm_mod.to(device=device, dtype=work_dtype)

            assert lm_head is not None
            lm_head.to_empty(device=device)
            lm_head_w = tail_weights.get("lm_head.weight")
            if lm_head_w is None:
                lm_head_w = next((v for k, v in tail_weights.items() if "lm_head.weight" in k), None)
            if lm_head_w is None and embed_weight_cpu is not None:
                lm_head_w = embed_weight_cpu
            if lm_head_w is not None:
                lm_head.load_state_dict({"weight": lm_head_w}, strict=False, assign=True)
            lm_head.to(device=device, dtype=work_dtype)

            kld_logits_batches: list[Any] = []
            for batch_cpu in kld_slab.iter_batches():
                hs = batch_cpu.to(device=device, dtype=work_dtype)
                hs_normed = norm_mod(hs) if norm_mod is not None else hs
                logits = lm_head(hs_normed)
                kld_logits_batches.append(logits.cpu())

            if norm_mod is not None:
                norm_mod.to("meta")
            lm_head.to("meta")
            if device.type == "cuda":
                torch.cuda.empty_cache()

        entry_dir = self.cache.entry_dir(topo.behavior_fingerprint, calib_sha, kld_key)
        kld_path = save_kld_tail_ref(entry_dir / "kld_tail_ref.zst", kld_logits_batches)

        assets = SharedModelAssets(
            model_fingerprint=topo.behavior_fingerprint,
            calib_sha256=calib_sha,
            kld_key=kld_key,
            calib_token_ids=calib_ids_t.tolist(),
            kld_token_ids=kld_ids_t.tolist(),
            diag_hessian=diag_hessian,
            act_abs_max=act_abs_max,
            act_q999=act_q999,
            layer_sensitivity=layer_sensitivity,
            kld_tail_ref_path=kld_path,
        )
        self.cache.save(assets)
        return assets
