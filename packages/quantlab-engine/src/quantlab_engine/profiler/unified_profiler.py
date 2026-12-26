"""Single-pass layer-streaming UnifiedModelProfiler (§3.1)."""

from __future__ import annotations

import hashlib
import json
import logging
import math
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np
from quantlab_core.ir.topology import HardwareProfile, ModelTopology
from quantlab_core.ports.codec import SharedModelAssets

from quantlab_engine.arch_adapters import (
    build_meta_model_from_config,
    pack_fused_moe_experts_for_state_dict,
)
from quantlab_engine.cache import ProfilerCache, compute_calib_sha256
from quantlab_engine.calib import (
    load_default_calibration_texts,
    load_kld_reference_texts,
    tokenize_texts_with_llama_cpp,
)
from quantlab_engine.codecs.base_helpers import (
    enforce_stage_vram_cap,
    iter_safetensors_layers,
    set_oom_score_adj,
)
from quantlab_engine.profiler.activation_slab import (
    MAX_SLAB_BYTES,
    MAX_SLAB_MICRO_BATCH_SEQS,
    ActivationSlab,
    compute_max_slab_sequences,
)
from quantlab_engine.profiler.kld_tail_ref import save_kld_tail_ref

logger = logging.getLogger(__name__)


def _finalize_exact_q999(top_desc: Any, total_count: int) -> np.ndarray:
    """Compute exact linear-interpolated Q_0.999 from descending top-K values per channel."""
    cnt = max(1, int(total_count))
    m = int(top_desc.shape[0])
    if cnt <= 1 or m <= 1:
        return top_desc[0].detach().float().cpu().numpy().astype(np.float32)

    p = 0.999 * float(cnt - 1)
    lo = math.floor(p)
    hi = math.ceil(p)
    frac = p - float(lo)
    idx_lo = min(m - 1, max(0, cnt - 1 - lo))
    idx_hi = min(m - 1, max(0, cnt - 1 - hi))
    v_lo = top_desc[idx_lo].float()
    v_hi = top_desc[idx_hi].float()
    q = v_lo + frac * (v_hi - v_lo)
    return q.detach().cpu().numpy().astype(np.float32)


def _make_causal_mask(
    batch_size: int,
    seq_len: int,
    dtype: Any,
    device: Any,
    attention_mask: Any | None = None,
) -> Any:
    """Build 4D causal mask [bs, 1, sl, sl], masking PAD key columns safely without NaN rows."""
    import torch

    min_val = torch.finfo(dtype).min
    base = torch.full((seq_len, seq_len), min_val, dtype=dtype, device=device)
    base = torch.triu(base, diagonal=1)
    mask = base.unsqueeze(0).unsqueeze(0).expand(batch_size, 1, seq_len, seq_len)

    if attention_mask is not None:
        attn = attention_mask.to(device=device)
        if bool((attn == 0).any().item()):
            mask = mask.clone()
            key_pad = (attn == 0).unsqueeze(1).unsqueeze(2)  # [bs, 1, 1, sl]
            mask = mask.masked_fill(key_pad, min_val)
            # Keep diagonal finite so any padded query position avoids all -inf softmax NaN
            diag = torch.eye(seq_len, dtype=torch.bool, device=device).unsqueeze(0).unsqueeze(0)
            mask = mask.masked_fill(diag, 0.0)
    return mask


def _pack_token_sequences(
    token_lists: Sequence[Sequence[int]],
    *,
    seq_len: int,
    num_sequences: int,
    eos_id: int,
    pad_id: int,
) -> tuple[Any, Any]:
    """Pack tokenized passages into fixed-length [N, seq_len] blocks with exact attention_mask.

    Minimizes PAD waste (~0% PAD on real corpora) and marks any residual trailing PAD tokens with
    attention_mask=0 so PAD tokens never pollute attention or Hessian/outlier statistics.
    """
    import torch

    stream: list[int] = []
    target_tokens = max(1, int(num_sequences)) * max(1, int(seq_len))
    for toks in token_lists:
        if not toks:
            continue
        if stream:
            stream.append(int(eos_id))
        stream.extend(int(t) for t in toks)
        if len(stream) >= target_tokens:
            break

    if not stream:
        stream = [int(eos_id)]

    rows_ids: list[list[int]] = []
    rows_mask: list[list[int]] = []
    for off in range(0, min(len(stream), target_tokens), seq_len):
        chunk = stream[off : off + seq_len]
        if len(chunk) == seq_len:
            rows_ids.append(chunk)
            rows_mask.append([1] * seq_len)
        else:
            pad_n = seq_len - len(chunk)
            rows_ids.append(chunk + [int(pad_id)] * pad_n)
            rows_mask.append([1] * len(chunk) + [0] * pad_n)
        if len(rows_ids) >= num_sequences:
            break

    return (
        torch.tensor(rows_ids, dtype=torch.long),
        torch.tensor(rows_mask, dtype=torch.long),
    )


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
    outer_model = getattr(meta_model, "model", None)
    if outer_model is not None and hasattr(outer_model, "language_model"):
        lm = outer_model.language_model
        inner = getattr(lm, "model", lm)
        if hasattr(inner, "layers"):
            lm_head = getattr(lm, "lm_head", getattr(meta_model, "lm_head", None))
            return inner, inner.layers, getattr(inner, "norm", None), lm_head, "model.layers."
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

    def __init__(self, cache_dir: Path, *, data_dir: Path | None = None) -> None:
        self.cache = ProfilerCache(cache_dir)
        self.data_dir = data_dir if data_dir is not None else cache_dir.parent

    def profile(
        self,
        model_dir: Path,
        topo: ModelTopology,
        hw: HardwareProfile,
        *,
        num_calib_samples: int | None = None,
        seq_len: int | None = None,
        micro_batch_size: int | None = None,
        data_dir: Path | None = None,
        calib_texts: Sequence[str] | None = None,
        calib_id_override: str | None = None,
        calib_token_ids: Sequence[Sequence[int]] | None = None,
        kld_token_ids: Sequence[Sequence[int]] | None = None,
        llama_tokenizer_gguf: Path | None = None,
        test_mode: bool = False,
    ) -> SharedModelAssets:
        import torch
        from torch import nn
        from transformers import AutoConfig, AutoTokenizer

        eff_data_dir = data_dir if data_dir is not None else self.data_dir
        # Production defaults: 128 x 512; lightweight defaults only when test_mode=True
        eff_samples = (16 if test_mode else 128) if num_calib_samples is None else int(num_calib_samples)
        eff_seq_len = (128 if test_mode else 512) if seq_len is None else int(seq_len)
        if micro_batch_size is not None:
            eff_micro_bs = max(1, int(micro_batch_size))
        elif test_mode:
            eff_micro_bs = 4
        else:
            # Batch 4 on >=10 GiB GPUs cuts profiler latency ~3-4x while keeping VRAM < 1 GiB
            eff_micro_bs = 4 if hw.vram_free_bytes >= 10 * (1024**3) else 1

        set_oom_score_adj(1000)
        enforce_stage_vram_cap(hw)

        if calib_token_ids is not None:
            eff_calib_texts: list[str] = []
        elif calib_texts is not None and len(calib_texts) > 0:
            eff_calib_texts = [str(t) for t in calib_texts if str(t).strip()]
        else:
            eff_calib_texts = load_default_calibration_texts(num_samples=eff_samples, data_dir=eff_data_dir)
        kld_texts = (
            []
            if kld_token_ids is not None
            else load_kld_reference_texts(data_dir=eff_data_dir)
        )

        tok_tag = f"llama_cpp:{llama_tokenizer_gguf.name}" if llama_tokenizer_gguf is not None else "hf"
        if calib_id_override:
            calib_sha = str(calib_id_override)
        elif calib_token_ids is not None:
            calib_sha = hashlib.sha256(
                json.dumps({"token_ids": [list(r) for r in calib_token_ids], "seq_len": eff_seq_len}).encode("utf-8")
            ).hexdigest()[:16]
        else:
            base_calib_sha = compute_calib_sha256(eff_calib_texts, seq_len=eff_seq_len)
            calib_sha = (
                hashlib.sha256(f"{base_calib_sha}:{tok_tag}".encode()).hexdigest()[:16]
                if llama_tokenizer_gguf is not None
                else base_calib_sha
            )

        if kld_token_ids is not None:
            kld_key = hashlib.sha256(
                json.dumps({"kld_token_ids": [list(r) for r in kld_token_ids], "seq_len": eff_seq_len}).encode("utf-8")
            ).hexdigest()[:16]
        else:
            kld_payload: dict[str, Any] = {"kld_texts": kld_texts, "seq_len": eff_seq_len}
            if llama_tokenizer_gguf is not None:
                kld_payload["tokenizer"] = tok_tag
            kld_key = hashlib.sha256(
                json.dumps(kld_payload).encode("utf-8")
            ).hexdigest()[:16]

        cached = self.cache.load(topo.behavior_fingerprint, calib_sha, kld_key)
        if cached is not None:
            return cached

        tokenizer = AutoTokenizer.from_pretrained(str(model_dir), local_files_only=True)
        eos_id = int(tokenizer.eos_token_id) if tokenizer.eos_token_id is not None else 0
        if tokenizer.pad_token_id is None:
            tokenizer.pad_token_id = eos_id
        pad_id = int(tokenizer.pad_token_id)

        def _tokenize_to_packed(
            texts: Sequence[str],
            pretokenized: Sequence[Sequence[int]] | None,
            target_n: int,
        ) -> tuple[Any, Any]:
            if pretokenized is not None:
                rows = [list(map(int, r[:eff_seq_len])) for r in pretokenized if r]
                if not rows:
                    rows = [[eos_id]]
                padded_ids: list[list[int]] = []
                padded_mask: list[list[int]] = []
                for r in rows[:target_n]:
                    if len(r) < eff_seq_len:
                        pad_n = eff_seq_len - len(r)
                        padded_ids.append(r + [pad_id] * pad_n)
                        padded_mask.append([1] * len(r) + [0] * pad_n)
                    else:
                        padded_ids.append(r)
                        padded_mask.append([1] * eff_seq_len)
                return (
                    torch.tensor(padded_ids, dtype=torch.long),
                    torch.tensor(padded_mask, dtype=torch.long),
                )

            llama_ids = (
                tokenize_texts_with_llama_cpp(texts, llama_tokenizer_gguf)
                if llama_tokenizer_gguf is not None
                else None
            )
            if llama_ids is not None:
                # Verify token-ID parity against HF tokenizer (§3.1) and prefer llama.cpp IDs
                hf_enc = tokenizer(list(texts), add_special_tokens=False, truncation=False)
                hf_lists = [list(ids) for ids in hf_enc["input_ids"]]
                mismatches = sum(
                    1
                    for a, b in zip(llama_ids, hf_lists, strict=False)
                    if list(a) != list(b)
                )
                if mismatches > 0:
                    logger.warning(
                        "llama.cpp vs transformers tokenizer differed on %d/%d texts for %s; "
                        "using llama.cpp token_ids as canonical shared stream (§3.1).",
                        mismatches,
                        len(llama_ids),
                        llama_tokenizer_gguf,
                    )
                raw_lists: list[list[int]] = llama_ids
            else:
                enc = tokenizer(list(texts), add_special_tokens=False, truncation=False)
                raw_lists = [list(ids) for ids in enc["input_ids"]]
            return _pack_token_sequences(
                raw_lists,
                seq_len=eff_seq_len,
                num_sequences=target_n,
                eos_id=eos_id,
                pad_id=pad_id,
            )

        calib_ids_t, calib_mask_t = _tokenize_to_packed(eff_calib_texts, calib_token_ids, eff_samples)
        kld_target_n = len(kld_token_ids) if kld_token_ids is not None else max(1, len(kld_texts))
        kld_ids_t, kld_mask_t = _tokenize_to_packed(kld_texts, kld_token_ids, kld_target_n)

        device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
        work_dtype = torch.bfloat16 if device.type == "cuda" else torch.float32
        elem_bytes = 2 if work_dtype in (torch.bfloat16, torch.float16) else 4

        cfg = AutoConfig.from_pretrained(str(model_dir), local_files_only=True)
        with torch.device("meta"):
            meta_model = build_meta_model_from_config(cfg, attn_implementation="eager")

        core_model, layers, norm_mod, lm_head, layer_prefix_base = _resolve_language_backbone(meta_model)
        rotary_emb = None
        if hasattr(core_model, "rotary_emb"):
            rotary_cls = type(core_model.rotary_emb)
            text_cfg = getattr(cfg, "text_config", cfg)
            rotary_emb = rotary_cls(config=text_cfg).to(device)

        # Enforce <= 1.2 GiB ActivationSlab cap via <= 64-sequence macro-chunks (§3.1)
        hidden_size = max(1, int(topo.arch.hidden_size))
        max_slab_seqs = compute_max_slab_sequences(
            eff_seq_len,
            hidden_size,
            elem_bytes=elem_bytes,
            max_bytes=MAX_SLAB_BYTES,
            max_cap=MAX_SLAB_MICRO_BATCH_SEQS,
        )

        # Cross-chunk accumulators per projection & per layer
        total_calib_tokens = max(1, int((calib_mask_t != 0).sum().item()))
        # Exact top-K tail size guaranteeing exact global Q_0.999 across all chunks/batches
        q999_k_keep = min(
            total_calib_tokens,
            math.ceil(0.001 * max(1, total_calib_tokens - 1)) + 2,
        )
        global_sum_sq: dict[str, Any] = {}
        global_tok_count: dict[str, int] = {}
        global_abs_max: dict[str, Any] = {}
        global_top_k: dict[str, Any] = {}
        finalized_act_q999: dict[str, np.ndarray] = {}
        layer_gain_accum: dict[int, float] = {}
        layer_gain_count: dict[int, int] = {}
        kld_logits_batches: list[Any] = []

        def _split_batches(tensor_2d: Any) -> list[Any]:
            return [
                tensor_2d[i : i + eff_micro_bs]
                for i in range(0, int(tensor_2d.shape[0]), eff_micro_bs)
            ]

        n_calib = int(calib_ids_t.shape[0])
        calib_chunk_ranges = [
            (start, min(start + max_slab_seqs, n_calib))
            for start in range(0, n_calib, max_slab_seqs)
        ]
        n_kld = int(kld_ids_t.shape[0])
        kld_chunk_ranges = [
            (start, min(start + max_slab_seqs, n_kld))
            for start in range(0, n_kld, max_slab_seqs)
        ]
        total_chunks = max(len(calib_chunk_ranges), len(kld_chunk_ranges))
        last_calib_chunk_idx = len(calib_chunk_ranges) - 1

        with torch.inference_mode():
            for chunk_idx in range(total_chunks):
                has_calib = chunk_idx < len(calib_chunk_ranges)
                has_kld = chunk_idx < len(kld_chunk_ranges)
                if has_calib:
                    c_start, c_end = calib_chunk_ranges[chunk_idx]
                    c_id_batches = _split_batches(calib_ids_t[c_start:c_end])
                    c_mask_batches = _split_batches(calib_mask_t[c_start:c_end])
                else:
                    c_id_batches = []
                    c_mask_batches = []

                if has_kld:
                    k_start, k_end = kld_chunk_ranges[chunk_idx]
                    k_id_batches = _split_batches(kld_ids_t[k_start:k_end])
                    k_mask_batches = _split_batches(kld_mask_t[k_start:k_end])
                else:
                    k_id_batches = []
                    k_mask_batches = []

                calib_slab = ActivationSlab(micro_batch_size=eff_micro_bs, max_bytes=MAX_SLAB_BYTES)
                kld_slab = ActivationSlab(micro_batch_size=eff_micro_bs, max_bytes=MAX_SLAB_BYTES)

                embed_weight_cpu: Any = None
                tail_weights: dict[str, Any] = {}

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
                        if has_kld and topo.arch.tie_word_embeddings:
                            embed_weight_cpu = emb_w.clone()
                        emb_gpu = emb_w.to(device=device, dtype=work_dtype)
                        if has_calib:
                            calib_slab.set_batches(
                                [torch.nn.functional.embedding(b.to(device), emb_gpu) for b in c_id_batches]
                            )
                        if has_kld:
                            kld_slab.set_batches(
                                [torch.nn.functional.embedding(b.to(device), emb_gpu) for b in k_id_batches]
                            )
                        del emb_gpu

                    elif group_name.startswith("layer."):
                        layer_idx = int(group_name.split(".")[1])
                        layer_mod = layers[layer_idx]
                        layer_mod.to_empty(device=device)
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
                        layer_param_keys = {k for k, _ in layer_mod.named_parameters()} | {
                            k for k, _ in layer_mod.named_buffers()
                        }
                        sub_sd = pack_fused_moe_experts_for_state_dict(sub_sd, layer_param_keys)
                        layer_mod.load_state_dict(sub_sd, strict=False, assign=True)
                        layer_mod.to(device=device, dtype=work_dtype)
                        layer_mod.eval()

                        # Active valid-token mask shared with forward hooks (excludes PAD tokens!)
                        active_valid_mask: list[Any] = [None]
                        handles = []
                        layer_seen_projs: set[str] = set()

                        def _record_stats(
                            proj_full_name: str,
                            x_2d: Any,
                            _seen: set[str] = layer_seen_projs,
                        ) -> None:
                            if int(x_2d.shape[0]) == 0:
                                return
                            finite_rows = torch.isfinite(x_2d).all(dim=-1)
                            if not bool(finite_rows.all().item()):
                                dropped = int((~finite_rows).sum().item())
                                logger.warning(
                                    "UnifiedModelProfiler dropped %d non-finite activation rows for %s",
                                    dropped,
                                    proj_full_name,
                                )
                                x_2d = x_2d[finite_rows]
                            n_tok = int(x_2d.shape[0])
                            if n_tok == 0:
                                return
                            _seen.add(proj_full_name)
                            x_abs = x_2d.abs()
                            sq = (x_2d * x_2d).sum(dim=0).cpu()
                            mx = x_abs.amax(dim=0).cpu()
                            new_cnt = global_tok_count.get(proj_full_name, 0) + n_tok
                            k_eff = max(
                                q999_k_keep,
                                math.ceil(0.001 * max(1, new_cnt - 1)) + 2,
                            )
                            k_cur = min(n_tok, k_eff)
                            cur_top = torch.topk(x_abs, k=k_cur, dim=0, largest=True, sorted=True).values.cpu()
                            if proj_full_name not in global_sum_sq:
                                global_sum_sq[proj_full_name] = sq
                                global_tok_count[proj_full_name] = n_tok
                                global_abs_max[proj_full_name] = mx
                                global_top_k[proj_full_name] = cur_top
                            else:
                                global_sum_sq[proj_full_name] += sq
                                global_tok_count[proj_full_name] = new_cnt
                                global_abs_max[proj_full_name] = torch.maximum(
                                    global_abs_max[proj_full_name], mx
                                )
                                combined = torch.cat([global_top_k[proj_full_name], cur_top], dim=0)
                                k_merged = min(int(combined.shape[0]), k_eff)
                                global_top_k[proj_full_name] = torch.topk(
                                    combined, k=k_merged, dim=0, largest=True, sorted=True
                                ).values

                        def _make_hook(
                            proj_full_name: str,
                            _active_mask: list[Any] = active_valid_mask,
                        ):
                            def _hook(_mod: Any, inp: tuple[Any, ...], _out: Any) -> None:
                                x = inp[0].detach().float().reshape(-1, inp[0].shape[-1])
                                vm = _active_mask[0]
                                if vm is not None and int(vm.numel()) == int(x.shape[0]):
                                    x = x[vm]
                                _record_stats(proj_full_name, x)

                            return _hook

                        def _make_fused_experts_hook(
                            experts_sub_name: str,
                            _prefix: str = prefix,
                            _active_mask: list[Any] = active_valid_mask,
                        ):
                            def _hook(mod: Any, inp: tuple[Any, ...], _out: Any) -> None:
                                if not inp or not torch.is_tensor(inp[0]):
                                    return
                                x_all = inp[0].detach().reshape(-1, inp[0].shape[-1])
                                vm = _active_mask[0]
                                num_exp = int(getattr(mod, "num_experts", mod.gate_up_proj.shape[0]))
                                top_k_index = inp[1] if len(inp) >= 2 and torch.is_tensor(inp[1]) else None
                                x_valid = (
                                    x_all[vm]
                                    if vm is not None and int(vm.numel()) == int(x_all.shape[0])
                                    else x_all
                                )
                                if int(x_valid.shape[0]) == 0:
                                    return
                                x_valid_f32 = x_valid.float()
                                gu_w = mod.gate_up_proj.detach()
                                act_fn = getattr(mod, "act_fn", torch.nn.functional.silu)
                                if top_k_index is not None:
                                    tk = top_k_index.detach().reshape(-1, top_k_index.shape[-1])
                                    if vm is not None and int(vm.numel()) == int(tk.shape[0]):
                                        tk = tk[vm]
                                    for e_idx in range(num_exp):
                                        hit_rows = (tk == e_idx).any(dim=-1).nonzero(as_tuple=False).reshape(-1)
                                        x_e = x_valid[hit_rows] if int(hit_rows.numel()) > 0 else x_valid[: min(8, int(x_valid.shape[0]))]
                                        x_e_f32 = x_e.float()
                                        base = f"{_prefix}{experts_sub_name}.{e_idx}"
                                        _record_stats(f"{base}.gate_proj.weight", x_e_f32)
                                        _record_stats(f"{base}.up_proj.weight", x_e_f32)
                                        g_out, u_out = torch.nn.functional.linear(x_e, gu_w[e_idx]).chunk(2, dim=-1)
                                        mid = (act_fn(g_out) * u_out).float()
                                        _record_stats(f"{base}.down_proj.weight", mid)
                                else:
                                    for e_idx in range(num_exp):
                                        base = f"{_prefix}{experts_sub_name}.{e_idx}"
                                        _record_stats(f"{base}.gate_proj.weight", x_valid_f32)
                                        _record_stats(f"{base}.up_proj.weight", x_valid_f32)

                            return _hook

                        if has_calib:
                            try:
                                for sub_name, sub_mod in layer_mod.named_modules():
                                    if isinstance(sub_mod, nn.Linear):
                                        full_name = f"{prefix}{sub_name}.weight"
                                        handles.append(sub_mod.register_forward_hook(_make_hook(full_name)))
                                    elif hasattr(sub_mod, "gate_up_proj") and hasattr(sub_mod, "down_proj"):
                                        handles.append(
                                            sub_mod.register_forward_hook(_make_fused_experts_hook(sub_name))
                                        )

                                for b_idx in range(len(calib_slab)):
                                    batch_cpu = calib_slab.get_batch(b_idx)
                                    mask_cpu = c_mask_batches[b_idx]
                                    bs, sl, _ = batch_cpu.shape
                                    hs = batch_cpu.to(device=device, dtype=work_dtype)
                                    pos_ids = torch.arange(sl, device=device).unsqueeze(0).expand(bs, sl)
                                    cmask = _make_causal_mask(
                                        bs, sl, work_dtype, device, attention_mask=mask_cpu
                                    )
                                    pos_emb = rotary_emb(hs, pos_ids) if rotary_emb is not None else None
                                    valid_flat = (mask_cpu.to(device) != 0).reshape(-1)
                                    active_valid_mask[0] = valid_flat
                                    out = layer_mod(
                                        hs,
                                        attention_mask=cmask,
                                        position_ids=pos_ids,
                                        position_embeddings=pos_emb,
                                    )
                                    if isinstance(out, tuple):
                                        out = out[0]
                                    hs_valid = hs.float().reshape(-1, hs.shape[-1])[valid_flat]
                                    out_valid = out.float().reshape(-1, out.shape[-1])[valid_flat]
                                    if int(hs_valid.shape[0]) > 0:
                                        delta_norm = (out_valid - hs_valid).norm().item()
                                        in_norm = max(hs_valid.norm().item(), 1e-6)
                                        if math.isfinite(delta_norm) and math.isfinite(in_norm):
                                            layer_gain_accum[layer_idx] = (
                                                layer_gain_accum.get(layer_idx, 0.0) + 1.0 + delta_norm / in_norm
                                            )
                                            layer_gain_count[layer_idx] = layer_gain_count.get(layer_idx, 0) + 1
                                    calib_slab.replace_batch(b_idx, out)
                            finally:
                                active_valid_mask[0] = None
                                for h in handles:
                                    h.remove()
                            if chunk_idx == last_calib_chunk_idx:
                                for pname in layer_seen_projs:
                                    top_buf = global_top_k.pop(pname, None)
                                    if top_buf is not None:
                                        finalized_act_q999[pname] = _finalize_exact_q999(
                                            top_buf, global_tok_count[pname]
                                        )

                        if has_kld:
                            for b_idx in range(len(kld_slab)):
                                batch_cpu = kld_slab.get_batch(b_idx)
                                mask_cpu = k_mask_batches[b_idx]
                                bs, sl, _ = batch_cpu.shape
                                hs = batch_cpu.to(device=device, dtype=work_dtype)
                                pos_ids = torch.arange(sl, device=device).unsqueeze(0).expand(bs, sl)
                                cmask = _make_causal_mask(
                                    bs, sl, work_dtype, device, attention_mask=mask_cpu
                                )
                                pos_emb = rotary_emb(hs, pos_ids) if rotary_emb is not None else None
                                out = layer_mod(
                                    hs,
                                    attention_mask=cmask,
                                    position_ids=pos_ids,
                                    position_embeddings=pos_emb,
                                )
                                if isinstance(out, tuple):
                                    out = out[0]
                                kld_slab.replace_batch(b_idx, out)

                        layer_mod.to("meta")
                        del sub_sd
                        if device.type == "cuda":
                            torch.cuda.empty_cache()

                    elif group_name == "tail" and has_kld:
                        tail_weights.update(weights)

                calib_slab.clear()

                if has_kld:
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
                        lm_head_w = next(
                            (v for k, v in tail_weights.items() if "lm_head.weight" in k), None
                        )
                    if lm_head_w is None and embed_weight_cpu is not None:
                        lm_head_w = embed_weight_cpu
                    if lm_head_w is not None:
                        lm_head.load_state_dict({"weight": lm_head_w}, strict=False, assign=True)
                    lm_head.to(device=device, dtype=work_dtype)

                    for batch_cpu in kld_slab.iter_batches():
                        hs = batch_cpu.to(device=device, dtype=work_dtype)
                        hs_normed = norm_mod(hs) if norm_mod is not None else hs
                        logits = lm_head(hs_normed)
                        kld_logits_batches.append(logits.cpu())

                    kld_slab.clear()
                    if norm_mod is not None:
                        norm_mod.to("meta")
                    lm_head.to("meta")
                    if device.type == "cuda":
                        torch.cuda.empty_cache()

        diag_hessian: dict[str, np.ndarray] = {}
        act_abs_max: dict[str, np.ndarray] = {}
        act_q999: dict[str, np.ndarray] = {}
        for proj_name, sq_sum in global_sum_sq.items():
            cnt = max(1, global_tok_count[proj_name])
            diag_hessian[proj_name] = (sq_sum / float(cnt)).numpy().astype(np.float32)
            act_abs_max[proj_name] = global_abs_max[proj_name].numpy().astype(np.float32)
            if proj_name in finalized_act_q999:
                act_q999[proj_name] = finalized_act_q999[proj_name]
            else:
                act_q999[proj_name] = _finalize_exact_q999(global_top_k[proj_name], cnt)

        layer_sensitivity: dict[int, float] = {}
        for layer_idx, acc in sorted(layer_gain_accum.items()):
            avg_gain = acc / max(1, layer_gain_count.get(layer_idx, 1))
            if layer_idx in (0, 1, topo.arch.num_hidden_layers - 1):
                avg_gain *= 1.5
            layer_sensitivity[layer_idx] = round(avg_gain, 6)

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
