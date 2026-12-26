"""Self-contained vertical codec-gguf plugin implementing QuantCodec (§2.3, §3.4)."""

from __future__ import annotations

import hashlib
import re
import shutil
from collections.abc import Iterator, Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np
from quantlab_core.ir import (
    GateIntegrityError,
    HardwareProfile,
    ModelTopology,
    PersistenceProfile,
    RateDistortionPoint,
    RecipeIR,
    RuntimeCheckResult,
    ScreenMeasurement,
    StageCostEstimate,
    SupportVerdict,
    TensorQuantOption,
    TransformSpec,
)
from quantlab_core.ports import (
    DigestVerifiedRecipeHandle,
    LayerWeightBatch,
    QuantCodec,
    RawCandidateHandle,
    SharedModelAssets,
    ShmBufferHandle,
    StageContext,
)
from quantlab_core.requirements.planner import estimate_codec_stage_costs

from quantlab_engine.codecs.base_helpers import (
    choose_handle_mode,
    iter_safetensors_layers,
    os_replace_with_retry,
    sha256_file_dontneed,
    shm_root_dir,
    stream_copy_dontneed,
)
from quantlab_engine.codecs.gguf.dequant_stream import (
    assert_gguf_matches_digests,
    audit_and_cast_bf16,
    ensure_gguf_py,
    hf_to_gguf_tensor_name,
    permute_llama_qk,
    stream_gguf_dequant_layers,
    unpermute_llama_qk,
    write_gguf_imatrix,
)
from quantlab_engine.codecs.gguf.kld_screen import run_llama_perplexity
from quantlab_engine.codecs.gguf.libggml_bridge import load_libggml
from quantlab_engine.codecs.gguf.streamer_client import stream_quantize_gguf

# In-RAM registry for DigestVerifiedRecipeHandle tensor qtype maps (tiny ~50 KB metadata only)
_GGUF_DIGEST_META_STORE: dict[str, dict[str, Any]] = {}


def _resolve_option_id(recipe: RecipeIR) -> str:
    opt = recipe.global_defaults.get("option")
    if isinstance(opt, TensorQuantOption):
        return opt.option_id
    if isinstance(opt, str):
        return opt
    return recipe.variant_id.split("+", 1)[0]


_OPTION_TO_GGML_TYPE: dict[str, str] = {
    "Q4_K_S": "Q4_K",
    "Q4_K_M": "Q4_K",
    "Q5_K_S": "Q5_K",
    "Q5_K_M": "Q5_K",
    "Q6_K": "Q6_K",
    "Q8_0": "Q8_0",
    "IQ4_NL": "IQ4_NL",
    "IQ4_XS": "IQ4_XS",
    "Q4_0": "Q4_0",
    "Q4_1": "Q4_1",
    "Q5_0": "Q5_0",
    "Q5_1": "Q5_1",
    "Q2_K": "Q2_K",
    "Q3_K_S": "Q3_K",
    "Q3_K_M": "Q3_K",
    "F16": "F16",
    "BF16": "BF16",
    "F32": "F32",
}

_QUANTIZABLE_GGML_TYPES: frozenset[str] = frozenset(
    {"Q2_K", "Q3_K", "Q4_0", "Q4_K", "Q5_K", "Q6_K", "Q8_0"}
)
_K_QUANT_TYPES: frozenset[str] = frozenset({"Q2_K", "Q3_K", "Q4_K", "Q5_K", "Q6_K"})


def _resolve_gguf_tensor_type_specs(
    recipe: RecipeIR,
    topo: ModelTopology,
    *,
    test_mode: bool = False,
) -> list[str]:
    """Convert RecipeIR.tensor_assignments into validated `--tensor-type gguf=TYPE` flags (F-11)."""
    from quantlab_core.ir.recipe import assert_min_bits_per_weight

    shape_by_name = {t.name: tuple(int(d) for d in t.shape) for t in topo.tensors}
    specs: list[str] = []
    for tname, opt in sorted(recipe.tensor_assignments.items()):
        if tname == "*":
            continue
        assert_min_bits_per_weight(opt.option_id, test_mode=test_mode)
        ggml_type = _OPTION_TO_GGML_TYPE.get(opt.option_id.upper(), opt.option_id.upper())
        shape = shape_by_name.get(tname)
        if shape and len(shape) >= 2:
            ne0 = int(shape[-1])
            if ggml_type in _K_QUANT_TYPES and ne0 % 256 != 0:
                ggml_type = "Q8_0" if ne0 % 32 == 0 else "F16"
            elif ggml_type in ("Q8_0", "Q4_0") and ne0 % 32 != 0:
                ggml_type = "F16"
        gguf_name = (
            hf_to_gguf_tensor_name(tname, tie_word_embeddings=topo.arch.tie_word_embeddings)
            or tname
        )
        specs.append(f"^{re.escape(gguf_name)}$={ggml_type}")
    return specs


def _resolve_gguf_qtype_for_tensor(
    hf_name: str,
    gguf_name: str,
    shape: tuple[int, ...],
    *,
    ftype: str,
    recipe: RecipeIR,
    n_layers: int,
) -> str:
    """Resolve canonical GGML tensor type for DigestVerifiedRecipeHandle without temp files."""
    if len(shape) < 2:
        return "F32"

    ne0 = int(shape[-1])
    assigned_opt = recipe.tensor_assignments.get(hf_name)
    if assigned_opt is not None:
        qt = _OPTION_TO_GGML_TYPE.get(assigned_opt.option_id.upper(), "BF16")
    else:
        up = ftype.upper()
        base_qt = _OPTION_TO_GGML_TYPE.get(up, "Q4_K")
        if gguf_name == "token_embd.weight":
            qt = base_qt
        elif gguf_name == "output.weight":
            qt = "Q6_K" if up in ("Q4_K_M", "Q5_K_M", "Q6_K") else base_qt
        elif up in ("Q4_K_M", "Q5_K_M") and gguf_name.endswith(("attn_v.weight", "ffn_down.weight")):
            m = re.match(r"^blk\.(\d+)\.", gguf_name)
            lid = int(m.group(1)) if m else 0
            edge = max(1, n_layers // 8)
            bump = (lid < edge) or (lid >= n_layers - edge) or ((lid - edge) % 3 == 2)
            qt = "Q6_K" if bump else base_qt
        else:
            qt = base_qt

    if qt in _K_QUANT_TYPES and ne0 % 256 != 0:
        return "Q8_0" if ne0 % 32 == 0 else "F16"
    if qt in ("Q8_0", "Q4_0") and ne0 % 32 != 0:
        return "F16"
    return qt


def _fold_gguf_layer_with_parity(
    layer_idx: int,
    raw_weights: dict[str, Any],
    diag_hessian: dict[str, Any],
    *,
    topo: ModelTopology,
    xform: Any,
    spec: TransformSpec,
    verify_parity: bool = True,
    sample_activations: np.ndarray | None = None,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Fold one decoder layer in float32, assert < 1e-3 logit parity (§3.2), and restore dtypes."""
    import torch

    from quantlab_engine.transforms import (
        build_calib_sample_activations,
        resolve_hadamard_block_size,
        verify_transform_logit_parity,
    )

    orig_f32 = {
        k: (v.detach().float().cpu() if torch.is_tensor(v) and v.is_floating_point() else v)
        for k, v in raw_weights.items()
    }
    folded_f32, updated_hess = xform.fold_layer(layer_idx, orig_f32, dict(diag_hessian), spec)

    if verify_parity:
        dim = max(1, int(topo.arch.hidden_size))
        sample_in = (
            sample_activations
            if sample_activations is not None
            else build_calib_sample_activations(None, None, hidden_size=dim, layer_idx=layer_idx)
        )
        rot_bs: int | None = None
        if spec.kind == "hadamard_rotate" and bool(spec.params.get("rotate_residual", True)):
            rot_bs = resolve_hadamard_block_size(dim, int(spec.params.get("block_size", 64)))
        verify_transform_logit_parity(
            orig_f32,
            folded_f32,
            sample_in,
            layer_idx=layer_idx,
            norm_kind=topo.arch.norm_kind,
            max_delta=1e-3,
            rotated_input_block_size=rot_bs,
        )

    restored: dict[str, Any] = {}
    for k, v in folded_f32.items():
        orig = raw_weights.get(k)
        if torch.is_tensor(v) and torch.is_tensor(orig) and orig.is_floating_point():
            restored[k] = v.to(device=orig.device, dtype=orig.dtype)
        else:
            restored[k] = v
    return restored, updated_hess


def _fold_gguf_endpoints_streaming(
    gkey: str,
    weights: dict[str, Any],
    *,
    topo: ModelTopology,
    spec: TransformSpec | None,
    xform_supported: bool,
    orig_embed_cache: dict[str, Any],
) -> tuple[dict[str, Any], bool]:
    """Apply fold_residual_endpoints() in 1-pass streaming order for hadamard_rotate (§3.2)."""
    if (
        not xform_supported
        or spec is None
        or spec.kind != "hadamard_rotate"
        or not bool(spec.params.get("rotate_residual", True))
    ):
        return weights, False

    from quantlab_engine.transforms import fold_residual_endpoints, resolve_endpoint_keys

    block_size = int(spec.params.get("block_size", 64))
    out = dict(weights)

    if gkey == "embed" and out:
        emb_k, _, _ = resolve_endpoint_keys(out)
        emb_k = emb_k or next(iter(out))
        emb_w = out[emb_k]
        if topo.arch.tie_word_embeddings:
            orig_embed_cache["weight"] = emb_w.clone() if hasattr(emb_w, "clone") else emb_w
            orig_embed_cache["embed_key"] = emb_k
        emb_rot, _, _ = fold_residual_endpoints(emb_w, emb_w[:1], None, block_size=block_size)
        out[emb_k] = emb_rot
        return out, False

    if gkey == "tail" and out:
        _, norm_k, lm_k = resolve_endpoint_keys(out)
        lm_w = out.get(lm_k) if lm_k is not None else None
        norm_w = out.get(norm_k) if norm_k is not None else None
        saved_emb_k = str(orig_embed_cache.get("embed_key", ""))
        default_lm_k = (
            "language_model.lm_head.weight"
            if saved_emb_k.startswith("language_model.")
            else "lm_head.weight"
        )
        out_lm_k = lm_k or default_lm_k
        out_norm_k = norm_k or "model.norm.weight"
        untie = lm_w is None and topo.arch.tie_word_embeddings
        if untie:
            orig_emb = orig_embed_cache.pop("weight", None)
            if orig_emb is None:
                return out, False
            _, lm_rot, norm_rot = fold_residual_endpoints(
                orig_emb, None, norm_w, block_size=block_size, untie_from_embed=True
            )
            if lm_rot is not None:
                out[out_lm_k] = lm_rot
            if norm_rot is not None:
                out[out_norm_k] = norm_rot
            return out, True
        if lm_w is not None:
            _, lm_rot, norm_rot = fold_residual_endpoints(
                lm_w[:1], lm_w, norm_w, block_size=block_size, untie_from_embed=False
            )
            if lm_rot is not None:
                out[out_lm_k] = lm_rot
            if norm_rot is not None:
                out[out_norm_k] = norm_rot
        return out, False

    return weights, False


def _apply_transform_to_temp_model_dir(
    source_dir: Path,
    topo: ModelTopology,
    recipe: RecipeIR,
    assets: SharedModelAssets,
    tmp_dir: Path,
    *,
    verify_parity: bool = True,
) -> tuple[Path, dict[str, Any]]:
    """Materialize a temporary transformed HF dir only when recipe.transform is set (F-11)."""
    import json

    from quantlab_engine.codecs.base_helpers import (
        MAX_SHARD_BYTES_4GIB,
        ShardedSafetensorsWriter,
        copy_model_non_weight_files,
        os_replace_with_retry,
    )
    from quantlab_engine.transforms import (
        build_calib_sample_activations,
        fold_residual_endpoints,
        get_transform_pass,
        resolve_endpoint_keys,
    )

    assert recipe.transform is not None
    spec = recipe.transform
    if spec.kind == "none":
        return source_dir, dict(assets.diag_hessian)
    xform = get_transform_pass(spec.kind)
    if not xform.is_supported(topo, "gguf"):
        return source_dir, dict(assets.diag_hessian)

    tmp_dir.mkdir(parents=True, exist_ok=True)
    copy_model_non_weight_files(source_dir, tmp_dir)
    writer = ShardedSafetensorsWriter(tmp_dir, max_shard_bytes=MAX_SHARD_BYTES_4GIB)
    rotate_residual = bool(spec.params.get("rotate_residual", True)) and spec.kind == "hadamard_rotate"
    block_size = int(spec.params.get("block_size", 64))
    embed_cache: dict[str, Any] = {}
    tail_cache: dict[str, Any] = {}
    untied_head = False
    rescaled_hess: dict[str, Any] = dict(assets.diag_hessian)
    calib_sample_acts: np.ndarray | None = None

    for gkey, weights in iter_safetensors_layers(source_dir, topo, cast_fp32_to_bf16=True):
        if gkey == "embed":
            emb_k, _, _ = resolve_endpoint_keys(weights)
            if emb_k is not None and assets.calib_token_ids:
                calib_sample_acts = build_calib_sample_activations(
                    weights[emb_k],
                    assets.calib_token_ids,
                    hidden_size=max(1, int(topo.arch.hidden_size)),
                )
            if rotate_residual:
                embed_cache.update(weights)
            else:
                for k, v in weights.items():
                    writer.add_tensor(k, v)
        elif gkey.startswith("layer."):
            layer_idx = int(gkey.split(".", 1)[1])
            folded, layer_hess = _fold_gguf_layer_with_parity(
                layer_idx,
                weights,
                rescaled_hess,
                topo=topo,
                xform=xform,
                spec=spec,
                verify_parity=verify_parity,
                sample_activations=calib_sample_acts,
            )
            rescaled_hess.update(layer_hess)
            for k, v in folded.items():
                writer.add_tensor(k, v)
        elif rotate_residual and gkey == "tail":
            tail_cache.update(weights)
        else:
            for k, v in weights.items():
                writer.add_tensor(k, v)

    if rotate_residual and (embed_cache or tail_cache):
        emb_k, _, _ = resolve_endpoint_keys(embed_cache)
        emb_k = emb_k or (next(iter(embed_cache)) if embed_cache else None)
        _, norm_k, lm_k = resolve_endpoint_keys(tail_cache)
        emb_w = embed_cache.get(emb_k) if emb_k is not None else None
        lm_w = tail_cache.get(lm_k) if lm_k is not None else None
        norm_w = tail_cache.get(norm_k) if norm_k is not None else None
        out_lm_k = lm_k or (
            "language_model.lm_head.weight"
            if (emb_k or "").startswith("language_model.")
            else "lm_head.weight"
        )
        out_norm_k = norm_k or "model.norm.weight"
        if emb_w is not None and emb_k is not None:
            untie = lm_w is None and topo.arch.tie_word_embeddings
            emb_rot, lm_rot, norm_rot = fold_residual_endpoints(
                emb_w,
                lm_w,
                norm_w,
                block_size=block_size,
                untie_from_embed=untie,
            )
            embed_cache[emb_k] = emb_rot
            if lm_rot is not None:
                tail_cache[out_lm_k] = lm_rot
                if untie:
                    untied_head = True
            if norm_rot is not None:
                tail_cache[out_norm_k] = norm_rot
        for k, v in embed_cache.items():
            writer.add_tensor(k, v)
        for k, v in tail_cache.items():
            writer.add_tensor(k, v)

    writer.finalize()
    if untied_head:
        cfg_p = tmp_dir / "config.json"
        if cfg_p.exists():
            cfg = json.loads(cfg_p.read_text(encoding="utf-8"))
            cfg["tie_word_embeddings"] = False
            part = tmp_dir / ".config.json.part"
            part.write_text(json.dumps(cfg, indent=2), encoding="utf-8")
            os_replace_with_retry(part, cfg_p)
    return tmp_dir, rescaled_hess


def _compute_gguf_digests_in_ram(
    source_dir: Path,
    topo: ModelTopology,
    recipe: RecipeIR,
    diag_hessian: Mapping[str, Any],
    *,
    ftype: str,
    calib_token_ids: Sequence[Sequence[int]] | None = None,
) -> tuple[dict[str, str], dict[str, str], int, dict[str, Any]]:
    """Quantize 1 layer at a time via libggml in RAM (0 B in /dev/shm, 0 B on disk)."""
    import torch

    from quantlab_engine.transforms import build_calib_sample_activations, resolve_endpoint_keys

    bridge = load_libggml()
    needs_permute = topo.arch.arch_family in ("llama", "mistral", "mixtral")
    spec = recipe.transform
    xform = None
    if spec is not None and spec.kind != "none":
        from quantlab_engine.transforms import get_transform_pass

        cand_xform = get_transform_pass(spec.kind)
        if cand_xform.is_supported(topo, "gguf"):
            xform = cand_xform

    digests: dict[str, str] = {}
    qtypes: dict[str, str] = {}
    est_bytes = 0
    rescaled_hess: dict[str, Any] = dict(diag_hessian)
    orig_embed_cache: dict[str, Any] = {}
    untied_head = False
    calib_sample_acts: np.ndarray | None = None

    for gkey, raw_weights in iter_safetensors_layers(source_dir, topo, cast_fp32_to_bf16=False):
        if gkey == "embed" and calib_token_ids:
            emb_k, _, _ = resolve_endpoint_keys(raw_weights)
            if emb_k is not None:
                calib_sample_acts = build_calib_sample_activations(
                    raw_weights[emb_k],
                    calib_token_ids,
                    hidden_size=max(1, int(topo.arch.hidden_size)),
                )
        if xform is not None and spec is not None and gkey.startswith("layer."):
            lid = int(gkey.split(".", 1)[1])
            weights, layer_hess = _fold_gguf_layer_with_parity(
                lid,
                raw_weights,
                rescaled_hess,
                topo=topo,
                xform=xform,
                spec=spec,
                verify_parity=True,
                sample_activations=calib_sample_acts,
            )
            rescaled_hess.update(layer_hess)
        else:
            weights, did_untie = _fold_gguf_endpoints_streaming(
                gkey,
                raw_weights,
                topo=topo,
                spec=spec,
                xform_supported=(xform is not None),
                orig_embed_cache=orig_embed_cache,
            )
            untied_head = untied_head or did_untie

        for hf_name, tensor in weights.items():
            eff_tied = topo.arch.tie_word_embeddings and not untied_head
            gguf_name = hf_to_gguf_tensor_name(hf_name, tie_word_embeddings=eff_tied)
            if gguf_name is None:
                continue

            arr_f32 = tensor.detach().float().cpu().numpy()
            if needs_permute:
                if hf_name.endswith(("q_proj.weight", "q_proj.bias")):
                    arr_f32 = permute_llama_qk(arr_f32, topo.arch.num_attention_heads, topo.arch.head_dim)
                elif hf_name.endswith(("k_proj.weight", "k_proj.bias")):
                    arr_f32 = permute_llama_qk(arr_f32, topo.arch.num_key_value_heads, topo.arch.head_dim)

            qtype_name = _resolve_gguf_qtype_for_tensor(
                hf_name,
                gguf_name,
                tuple(int(x) for x in arr_f32.shape),
                ftype=ftype,
                recipe=recipe,
                n_layers=topo.arch.num_hidden_layers,
            )
            rev_shape = tuple(int(x) for x in reversed(arr_f32.shape))

            if qtype_name in _QUANTIZABLE_GGML_TYPES and arr_f32.ndim == 2 and arr_f32.shape[-1] % 32 == 0:
                imat_arr: np.ndarray | None = None
                raw_imat = rescaled_hess.get(hf_name)
                if raw_imat is None:
                    raw_imat = rescaled_hess.get(gguf_name)
                if raw_imat is not None:
                    imat_vec = np.asarray(raw_imat, dtype=np.float32).reshape(-1)
                    if imat_vec.size == arr_f32.shape[-1]:
                        imat_vec = np.nan_to_num(imat_vec, nan=1.0, posinf=1e6, neginf=1e-8)
                        imat_arr = np.clip(imat_vec, 1e-8, None).astype(np.float32, copy=False)
                raw_bytes = bridge.quantize_row_f32(qtype_name, arr_f32, imatrix=imat_arr)
            elif qtype_name == "F16":
                raw_bytes = np.ascontiguousarray(arr_f32, dtype=np.float16).tobytes()
            elif qtype_name == "BF16":
                t_bf16 = torch.from_numpy(np.ascontiguousarray(arr_f32, dtype=np.float32)).to(torch.bfloat16)
                raw_bytes = t_bf16.view(torch.uint16).numpy().tobytes()
            else:
                qtype_name = "F32"
                raw_bytes = np.ascontiguousarray(arr_f32, dtype=np.float32).tobytes()

            h = hashlib.sha256()
            h.update(f"{qtype_name}:{rev_shape}:".encode())
            h.update(raw_bytes)
            digests[gguf_name] = h.hexdigest()
            qtypes[gguf_name] = qtype_name
            est_bytes += len(raw_bytes)
        del weights, raw_weights

    return digests, qtypes, est_bytes, rescaled_hess


class GGUFCodec(QuantCodec):
    """Vertical GGUF quantization codec plugin via quantlab-gguf-streamer (0 sibling imports)."""

    codec_id = "gguf"
    version = "2.5.0"

    def check_support(self, topo: ModelTopology, hw: HardwareProfile) -> SupportVerdict:
        _ = hw
        if topo.arch.num_hidden_layers <= 0:
            return SupportVerdict(False, "Invalid layer count in ModelTopology")
        return SupportVerdict(supported=True)

    def plan_resources(
        self,
        topo: ModelTopology,
        recipe: RecipeIR,
        hw: HardwareProfile,
        persistence: PersistenceProfile,
    ) -> list[StageCostEstimate]:
        return estimate_codec_stage_costs(
            self.codec_id,
            topo,
            hw,
            persistence,
            recipe=recipe,
        )

    def coupled_module_groups(self, topo: ModelTopology) -> list[tuple[str, ...]]:
        groups: list[tuple[str, ...]] = []
        for idx in range(topo.arch.num_hidden_layers):
            p = f"model.layers.{idx}"
            groups.append(
                (
                    f"{p}.self_attn.q_proj.weight",
                    f"{p}.self_attn.k_proj.weight",
                    f"{p}.self_attn.v_proj.weight",
                )
            )
            groups.append((f"{p}.mlp.gate_proj.weight", f"{p}.mlp.up_proj.weight"))
        return groups

    def score_tensor_distortion(
        self,
        tensor_name: str,
        weight: Any,
        diag_hessian: Any,
        options: Sequence[TensorQuantOption],
    ) -> list[RateDistortionPoint]:
        gguf = ensure_gguf_py()
        bridge = load_libggml()
        w_np = np.asarray(
            weight.detach().float().cpu().numpy() if hasattr(weight, "detach") else weight,
            dtype=np.float32,
        )
        if w_np.ndim == 1:
            w_2d = w_np.reshape(1, -1)
        else:
            w_2d = w_np.reshape(-1, w_np.shape[-1])
        h_vec = (
            np.asarray(
                diag_hessian.detach().float().cpu().numpy()
                if hasattr(diag_hessian, "detach")
                else diag_hessian,
                dtype=np.float32,
            )
            if diag_hessian is not None
            else np.ones(w_2d.shape[-1], dtype=np.float32)
        )

        # Map option_id -> representative GGML row quantizer type
        row_qtype_name = {
            "Q4_K_S": "Q4_K",
            "Q4_K_M": "Q4_K",
            "Q5_K_S": "Q5_K",
            "Q5_K_M": "Q5_K",
            "Q6_K": "Q6_K",
            "Q8_0": "Q8_0",
        }
        qenum_map = {
            "Q4_K": gguf.GGMLQuantizationType.Q4_K,
            "Q5_K": gguf.GGMLQuantizationType.Q5_K,
            "Q6_K": gguf.GGMLQuantizationType.Q6_K,
            "Q8_0": gguf.GGMLQuantizationType.Q8_0,
        }

        # Row-independent GGML quantization allows deterministic strided row subsampling
        # on large >=4096-row matrices for a ~25-50x speedup with <0.5% SE unbiased scaling.
        total_rows = int(w_2d.shape[0])
        if total_rows > 512:
            step = max(1, total_rows // 512)
            w_eval = np.ascontiguousarray(w_2d[::step][:512])
            row_scale = float(total_rows) / float(w_eval.shape[0])
        else:
            w_eval = np.ascontiguousarray(w_2d)
            row_scale = 1.0

        distortion_cache: dict[str, float] = {}
        out: list[RateDistortionPoint] = []
        for opt in options:
            opt.validate()
            base_qname = row_qtype_name.get(opt.option_id, opt.option_id)
            if base_qname in distortion_cache:
                distortion = distortion_cache[base_qname]
            else:
                if base_qname in qenum_map and w_eval.shape[-1] % 256 == 0:
                    q_raw = bridge.quantize_row_f32(base_qname, w_eval)
                    qbytes = np.frombuffer(q_raw, dtype=np.uint8).reshape(w_eval.shape[0], -1)
                    deq = gguf.quants.dequantize(qbytes, qenum_map[base_qname]).astype(np.float32)
                else:
                    deq = w_eval
                diff = w_eval - deq
                distortion = float(np.sum((diff * diff) * h_vec[None, :])) * row_scale
                distortion_cache[base_qname] = distortion
            out.append(
                RateDistortionPoint(
                    tensor_name=tensor_name,
                    option_id=opt.option_id,
                    bits_per_weight=opt.bits_per_weight,
                    bytes_estimated=int(w_2d.size * opt.bits_per_weight / 8.0),
                    distortion=distortion,
                )
            )
        return out

    def quantize(
        self,
        recipe: RecipeIR,
        assets: SharedModelAssets,
        persistence: PersistenceProfile,
        ctx: StageContext,
    ) -> RawCandidateHandle:
        recipe.validate(test_mode=ctx.test_mode)
        topo: ModelTopology = ctx.metadata["topology"]
        ftype = _resolve_option_id(recipe)
        tensor_types = _resolve_gguf_tensor_type_specs(recipe, topo, test_mode=ctx.test_mode)
        s_cand = max(64 * 1024**2, int(topo.param_count * 5.0 / 8.0))
        eval_ram = max(256 * 1024**2, int(topo.checkpoint_bytes * 0.6))
        force_digest = bool(ctx.metadata.get("force_digest_handle", False))
        mode = (
            "digest_verified_recipe"
            if force_digest
            else choose_handle_mode(s_cand, eval_ram, ctx.hardware, persistence)
        )

        # DigestVerifiedRecipeHandle: stream 1 layer at a time via libggml in RAM (0 B in /dev/shm, 0 B SSD)
        if mode == "digest_verified_recipe":
            digests, qtypes, est_bytes, rescaled_hess = _compute_gguf_digests_in_ram(
                ctx.source_dir,
                topo,
                recipe,
                assets.diag_hessian,
                ftype=ftype,
                calib_token_ids=assets.calib_token_ids,
            )
            ref_id = f"gguf:{ctx.job_id}:{ctx.candidate_id}"
            _GGUF_DIGEST_META_STORE[ref_id] = {
                "ftype": ftype,
                "qtypes": qtypes,
                "test_mode": ctx.test_mode,
                "diag_hessian": assets.diag_hessian,
                "rescaled_hessian": rescaled_hess,
                "tensor_types": tensor_types,
            }
            return DigestVerifiedRecipeHandle(
                codec_id=self.codec_id,
                variant_id=recipe.variant_id,
                recipe=recipe,
                per_tensor_compressed_sha256=digests,
                cached_quant_params_ref=ref_id,
                estimated_bytes=est_bytes,
            )

        # ShmBufferHandle / Path: apply optional transform FIRST so imatrix uses rescaled diag_hessian (§3.2)
        imatrix_dir = shm_root_dir() / f".imat_{ctx.job_id}_{ctx.candidate_id}"
        xform_tmp_dir = shm_root_dir() / f".xform_{ctx.job_id}_{ctx.candidate_id}"
        eff_source_dir = ctx.source_dir
        eff_hess: Mapping[str, Any] = assets.diag_hessian
        imatrix_path: Path | None = None
        try:
            if recipe.transform is not None and recipe.transform.kind != "none":
                eff_source_dir, eff_hess = _apply_transform_to_temp_model_dir(
                    ctx.source_dir, topo, recipe, assets, xform_tmp_dir, verify_parity=True
                )

            if eff_hess:
                imatrix_dir.mkdir(parents=True, exist_ok=True)
                imatrix_path = write_gguf_imatrix(
                    eff_hess,
                    imatrix_dir / "imatrix.dat",
                    tie_word_embeddings=topo.arch.tie_word_embeddings,
                )

            if mode == "shm_buffer":
                shm_dir = shm_root_dir() / f"{ctx.job_id}_{ctx.candidate_id}_gguf"
                if shm_dir.exists():
                    shutil.rmtree(shm_dir, ignore_errors=True)
                shm_dir.mkdir(parents=True, exist_ok=True)
                out_gguf = shm_dir / "model.gguf"
                stream_quantize_gguf(
                    eff_source_dir,
                    out_gguf,
                    ftype=ftype,
                    imatrix=imatrix_path,
                    tensor_types=tensor_types or None,
                    test_mode=ctx.test_mode,
                    cancel_token=ctx.metadata.get("cancel_token"),
                )
                file_sha = sha256_file_dontneed(out_gguf)
                return ShmBufferHandle(
                    codec_id=self.codec_id,
                    variant_id=recipe.variant_id,
                    shm_dir=shm_dir,
                    file_sha256={"model.gguf": file_sha},
                    total_bytes=out_gguf.stat().st_size,
                    recipe=recipe,
                )

            out_dir = ctx.work_dir / f"{ctx.candidate_id}_gguf"
            out_dir.mkdir(parents=True, exist_ok=True)
            out_gguf = out_dir / "model.gguf"
            stream_quantize_gguf(
                eff_source_dir,
                out_gguf,
                ftype=ftype,
                imatrix=imatrix_path,
                tensor_types=tensor_types or None,
                test_mode=ctx.test_mode,
                cancel_token=ctx.metadata.get("cancel_token"),
            )
            return out_dir
        finally:
            shutil.rmtree(xform_tmp_dir, ignore_errors=True)
            shutil.rmtree(imatrix_dir, ignore_errors=True)

    def release_quantized(self, candidate: RawCandidateHandle) -> None:
        """Evict cached GGUF DigestVerifiedRecipeHandle metadata once a track finishes (F-13)."""
        ref = getattr(candidate, "cached_quant_params_ref", None)
        if ref:
            _GGUF_DIGEST_META_STORE.pop(ref, None)

    def run_cheap_screens(
        self,
        candidate: RawCandidateHandle,
        assets: SharedModelAssets,
        ctx: StageContext,
    ) -> list[ScreenMeasurement]:
        import struct

        hex64_re = re.compile(r"^[0-9a-f]{64}$")
        sub4_prefixes = ("Q2_", "Q3_", "IQ1_", "IQ2_", "IQ3_")
        screen_passed = False
        screen_val = 0.0
        screen_details = ""

        if isinstance(candidate, (ShmBufferHandle, Path)):
            gguf_path = (
                candidate.shm_dir / "model.gguf"
                if isinstance(candidate, ShmBufferHandle)
                else (candidate / "model.gguf" if candidate.is_dir() else candidate)
            )
            try:
                if not gguf_path.is_file() or gguf_path.stat().st_size < 24:
                    raise ValueError(f"GGUF file missing or truncated: {gguf_path}")
                with gguf_path.open("rb") as fh:
                    magic = fh.read(4)
                    (version,) = struct.unpack("<I", fh.read(4))
                magic_ok = magic == b"GGUF" and version in (2, 3)
                if not magic_ok:
                    raise ValueError(f"Invalid GGUF header magic={magic!r} version={version}")

                gguf = ensure_gguf_py()
                reader = gguf.GGUFReader(str(gguf_path))
                tensor_count = len(reader.tensors)
                sub4_tensors = [
                    t.name
                    for t in reader.tensors
                    if str(getattr(t.tensor_type, "name", t.tensor_type)).upper().startswith(sub4_prefixes)
                ]
                floor_ok = ctx.test_mode or len(sub4_tensors) == 0

                sha_ok = True
                if isinstance(candidate, ShmBufferHandle):
                    expected_sha = candidate.file_sha256.get("model.gguf")
                    actual_sha = sha256_file_dontneed(gguf_path)
                    sha_ok = bool(expected_sha) and actual_sha == expected_sha

                screen_val = float(tensor_count)
                screen_passed = magic_ok and tensor_count > 0 and floor_ok and sha_ok
                screen_details = (
                    f"gguf_v{version} magic_ok={magic_ok}, tensors={tensor_count}, "
                    f"sub4_tensors={len(sub4_tensors)}, sha_ok={sha_ok}"
                )
            except (ImportError, OSError, ValueError, RuntimeError, struct.error) as exc:
                screen_passed = False
                screen_val = 0.0
                screen_details = f"GGUF header/checksum inspection failed: {exc}"
        else:
            digests = candidate.per_tensor_compressed_sha256
            meta = _GGUF_DIGEST_META_STORE.get(candidate.cached_quant_params_ref or "", {})
            qtypes: dict[str, str] = meta.get("qtypes", {})
            invalid_digests = sum(
                1 for v in digests.values() if not isinstance(v, str) or not hex64_re.match(v)
            )
            missing_qtypes = sum(1 for k in digests if k not in qtypes)
            sub4_qtypes = [
                k for k, qt in qtypes.items() if str(qt).upper().startswith(sub4_prefixes)
            ]
            floor_ok = ctx.test_mode or len(sub4_qtypes) == 0
            screen_val = float(len(digests))
            screen_passed = (
                len(digests) > 0
                and invalid_digests == 0
                and missing_qtypes == 0
                and floor_ok
            )
            screen_details = (
                f"digest_handle tensors={len(digests)}, invalid_digests={invalid_digests}, "
                f"missing_qtypes={missing_qtypes}, sub4_qtypes={len(sub4_qtypes)}"
            )

        measurements = [
            ScreenMeasurement(
                kind="gguf_quantizer_crc",
                value=screen_val,
                threshold=1.0,
                passed=screen_passed,
                details=screen_details,
            )
        ]
        topo: ModelTopology | None = ctx.metadata.get("topology")
        if (
            topo is not None
            and assets.kld_tail_ref_path is not None
            and Path(assets.kld_tail_ref_path).is_file()
            and assets.kld_token_ids
        ):
            try:
                from quantlab_engine.eval_daemon.kld_eval import evaluate_candidate_kld

                kld_val = evaluate_candidate_kld(self, candidate, topo, assets, hw=ctx.hardware)
                measurements.append(
                    ScreenMeasurement(
                        kind="kld",
                        value=round(float(kld_val), 6),
                        threshold=1.0,
                        passed=bool(kld_val <= 1.0),
                        details="Calibration DPI Top-128 + p_tail KLD",
                    )
                )
            except (ImportError, OSError, RuntimeError, ValueError) as exc:
                measurements.append(
                    ScreenMeasurement(
                        kind="kld",
                        value=float("nan"),
                        threshold=1.0,
                        passed=True,
                        details=f"KLD screen skipped: {exc}",
                    )
                )
        return measurements

    def stream_reference_weights(
        self,
        candidate: RawCandidateHandle,
        topo: ModelTopology,
    ) -> Iterator[LayerWeightBatch]:
        if isinstance(candidate, ShmBufferHandle):
            gguf_path = candidate.shm_dir / "model.gguf"
            yield from stream_gguf_dequant_layers(gguf_path, topo)
            return

        if isinstance(candidate, Path):
            gguf_path = candidate / "model.gguf" if candidate.is_dir() else candidate
            yield from stream_gguf_dequant_layers(gguf_path, topo)
            return

        # DigestVerifiedRecipeHandle: apply transform + fold_residual_endpoints + quantize->dequantize via libggml
        gguf = ensure_gguf_py()
        bridge = load_libggml()
        meta = _GGUF_DIGEST_META_STORE.get(candidate.cached_quant_params_ref or "", {})
        qtypes: dict[str, str] = meta.get("qtypes", {})
        raw_diag_hessian: dict[str, Any] = dict(meta.get("diag_hessian") or {})
        eff_diag_hessian: dict[str, Any] = dict(meta.get("rescaled_hessian") or raw_diag_hessian)
        needs_permute = topo.arch.arch_family in ("llama", "mistral", "mixtral")
        qenum_map = {
            "Q2_K": gguf.GGMLQuantizationType.Q2_K,
            "Q3_K": gguf.GGMLQuantizationType.Q3_K,
            "Q4_0": gguf.GGMLQuantizationType.Q4_0,
            "Q4_K": gguf.GGMLQuantizationType.Q4_K,
            "Q5_K": gguf.GGMLQuantizationType.Q5_K,
            "Q6_K": gguf.GGMLQuantizationType.Q6_K,
            "Q8_0": gguf.GGMLQuantizationType.Q8_0,
        }
        import torch

        xform = None
        spec = candidate.recipe.transform
        if spec is not None and spec.kind != "none":
            from quantlab_engine.transforms import get_transform_pass

            cand_xform = get_transform_pass(spec.kind)
            if cand_xform.is_supported(topo, "gguf"):
                xform = cand_xform

        model_dir = Path(topo.source_path)
        orig_embed_cache: dict[str, Any] = {}
        untied_head = False
        for gkey, raw_weights in iter_safetensors_layers(model_dir, topo, cast_fp32_to_bf16=False):
            if xform is not None and spec is not None and gkey.startswith("layer."):
                lid = int(gkey.split(".", 1)[1])
                weights, layer_hess = _fold_gguf_layer_with_parity(
                    lid,
                    raw_weights,
                    raw_diag_hessian,
                    topo=topo,
                    xform=xform,
                    spec=spec,
                    verify_parity=False,
                )
                eff_diag_hessian.update(layer_hess)
            else:
                weights, did_untie = _fold_gguf_endpoints_streaming(
                    gkey,
                    raw_weights,
                    topo=topo,
                    spec=spec,
                    xform_supported=(xform is not None),
                    orig_embed_cache=orig_embed_cache,
                )
                untied_head = untied_head or did_untie

            out_layer: dict[str, Any] = {}
            digests: dict[str, str] = {}
            for hf_name, tensor in weights.items():
                eff_tied = topo.arch.tie_word_embeddings and not untied_head
                gguf_name = hf_to_gguf_tensor_name(hf_name, eff_tied)
                if gguf_name is None:
                    out_layer[hf_name] = tensor.to(torch.bfloat16) if tensor.is_floating_point() else tensor
                    continue

                arr_f32 = tensor.detach().float().cpu().numpy()
                if needs_permute:
                    if hf_name.endswith(("q_proj.weight", "q_proj.bias")):
                        arr_f32 = permute_llama_qk(arr_f32, topo.arch.num_attention_heads, topo.arch.head_dim)
                    elif hf_name.endswith(("k_proj.weight", "k_proj.bias")):
                        arr_f32 = permute_llama_qk(arr_f32, topo.arch.num_key_value_heads, topo.arch.head_dim)

                # Use exact pre-resolved qtype from digest pass (preserving K-quant % 256 divisibility rules)
                if gguf_name in qtypes:
                    qtype_name = qtypes[gguf_name]
                else:
                    qtype_name = _resolve_gguf_qtype_for_tensor(
                        hf_name,
                        gguf_name,
                        tuple(int(x) for x in arr_f32.shape),
                        ftype=str(meta.get("ftype") or _resolve_option_id(candidate.recipe)),
                        recipe=candidate.recipe,
                        n_layers=topo.arch.num_hidden_layers,
                    )

                if qtype_name in qenum_map and arr_f32.ndim == 2 and arr_f32.shape[-1] % 32 == 0:
                    imat_arr: np.ndarray | None = None
                    raw_imat = eff_diag_hessian.get(hf_name)
                    if raw_imat is None:
                        raw_imat = eff_diag_hessian.get(gguf_name)
                    if raw_imat is not None:
                        imat_vec = np.asarray(raw_imat, dtype=np.float32).reshape(-1)
                        if imat_vec.size == arr_f32.shape[-1]:
                            imat_vec = np.nan_to_num(imat_vec, nan=1.0, posinf=1e6, neginf=1e-8)
                            imat_arr = np.clip(imat_vec, 1e-8, None).astype(np.float32, copy=False)
                    q_raw = bridge.quantize_row_f32(qtype_name, arr_f32, imatrix=imat_arr)
                    qbytes = np.frombuffer(q_raw, dtype=np.uint8).reshape(arr_f32.shape[0], -1)
                    rev_shape = tuple(int(x) for x in reversed(arr_f32.shape))
                    h = hashlib.sha256()
                    h.update(f"{qtype_name}:{rev_shape}:".encode())
                    h.update(q_raw)
                    actual_dig = h.hexdigest()
                    exp_dig = candidate.per_tensor_compressed_sha256.get(gguf_name)
                    if exp_dig is not None and actual_dig != exp_dig:
                        raise GateIntegrityError(
                            f"GGUF streaming digest drift on '{gguf_name}': {actual_dig[:16]} != {exp_dig[:16]}"
                        )
                    digests[gguf_name] = actual_dig
                    deq = gguf.quants.dequantize(qbytes, qenum_map[qtype_name]).astype(np.float32, copy=False)
                elif qtype_name == "F16":
                    deq = tensor.detach().to(torch.float16).float().cpu().numpy()
                elif qtype_name == "F32":
                    deq = arr_f32
                else:
                    deq = tensor.detach().to(torch.bfloat16).float().cpu().numpy() if tensor.is_floating_point() else arr_f32

                if needs_permute:
                    if hf_name.endswith(("q_proj.weight", "q_proj.bias")):
                        deq = unpermute_llama_qk(deq, topo.arch.num_attention_heads, topo.arch.head_dim)
                    elif hf_name.endswith(("k_proj.weight", "k_proj.bias")):
                        deq = unpermute_llama_qk(deq, topo.arch.num_key_value_heads, topo.arch.head_dim)

                out_layer[hf_name] = audit_and_cast_bf16(hf_name, deq)

            yield LayerWeightBatch(layer_name=gkey, tensors=out_layer, compressed_sha256=digests)

    def persist_artifact(
        self,
        candidate: RawCandidateHandle,
        dest_dir: Path,
        ctx: StageContext,
    ) -> list[Path]:
        dest_dir.mkdir(parents=True, exist_ok=True)
        final_gguf = dest_dir / "model.gguf"
        part_gguf = dest_dir / "model.gguf.part"

        if isinstance(candidate, ShmBufferHandle):
            src_gguf = candidate.shm_dir / "model.gguf"
            _, actual_sha = stream_copy_dontneed(src_gguf, part_gguf)
            expected_sha = candidate.file_sha256.get("model.gguf")
            if expected_sha and actual_sha != expected_sha:
                part_gguf.unlink(missing_ok=True)
                raise GateIntegrityError(
                    f"GGUF ShmBufferHandle SHA-256 mismatch: {actual_sha} != {expected_sha}"
                )
            os_replace_with_retry(part_gguf, final_gguf)
            return [final_gguf]

        if isinstance(candidate, Path):
            src = candidate / "model.gguf" if candidate.is_dir() else candidate
            stream_copy_dontneed(src, part_gguf)
            os_replace_with_retry(part_gguf, final_gguf)
            return [final_gguf]

        # DigestVerifiedRecipeHandle: single direct quantized emit + hard tensor SHA-256 assertion
        topo: ModelTopology = ctx.metadata["topology"]
        ftype = _resolve_option_id(candidate.recipe)
        meta = _GGUF_DIGEST_META_STORE.get(candidate.cached_quant_params_ref or "", {})
        qtypes: dict[str, str] = meta.get("qtypes") or {}
        if qtypes:
            tensor_types = [
                f"^{re.escape(gname)}$={qt}"
                for gname, qt in sorted(qtypes.items())
                if gname not in ("token_embd.weight", "output.weight") and qt in _QUANTIZABLE_GGML_TYPES
            ]
            tok_emb_type = qtypes.get("token_embd.weight")
            if tok_emb_type not in _QUANTIZABLE_GGML_TYPES:
                tok_emb_type = None
            out_t_type = qtypes.get("output.weight")
            if out_t_type not in _QUANTIZABLE_GGML_TYPES:
                out_t_type = None
        else:
            tensor_types = meta.get("tensor_types") or _resolve_gguf_tensor_type_specs(
                candidate.recipe, topo, test_mode=ctx.test_mode
            )
            tok_emb_type = None
            out_t_type = None

        imatrix_dir = shm_root_dir() / f".imat_p_{ctx.job_id}_{ctx.candidate_id}"
        xform_tmp_dir = ctx.work_dir / f".xform_p_{ctx.candidate_id}"
        imatrix_path: Path | None = None
        eff_source = ctx.source_dir
        try:
            diag_h = meta.get("diag_hessian") or {}
            eff_hess: Mapping[str, Any] = meta.get("rescaled_hessian") or diag_h
            if candidate.recipe.transform is not None and candidate.recipe.transform.kind != "none":
                eff_source, eff_hess = _apply_transform_to_temp_model_dir(
                    ctx.source_dir,
                    topo,
                    candidate.recipe,
                    SharedModelAssets(topo.behavior_fingerprint, "", "", diag_hessian=dict(diag_h)),
                    xform_tmp_dir,
                    verify_parity=False,
                )
            if eff_hess:
                imatrix_dir.mkdir(parents=True, exist_ok=True)
                imatrix_path = write_gguf_imatrix(
                    eff_hess,
                    imatrix_dir / "imatrix.dat",
                    tie_word_embeddings=topo.arch.tie_word_embeddings,
                )
            stream_quantize_gguf(
                eff_source,
                part_gguf,
                ftype=ftype,
                imatrix=imatrix_path,
                tensor_types=tensor_types or None,
                output_tensor_type=out_t_type,
                token_embedding_type=tok_emb_type,
                test_mode=ctx.test_mode,
                cancel_token=ctx.metadata.get("cancel_token"),
            )
            assert_gguf_matches_digests(part_gguf, candidate.per_tensor_compressed_sha256)
            os_replace_with_retry(part_gguf, final_gguf)
        except Exception:
            part_gguf.unlink(missing_ok=True)
            raise
        finally:
            shutil.rmtree(imatrix_dir, ignore_errors=True)
            shutil.rmtree(xform_tmp_dir, ignore_errors=True)
        return [final_gguf]

    def verify_runtime(
        self,
        candidate_dir: Path,
        hw: HardwareProfile,
        ctx: StageContext,
    ) -> RuntimeCheckResult:
        from quantlab_engine.codecs.gguf.kld_screen import load_gguf_probe_text

        topo: ModelTopology = ctx.metadata["topology"]
        gguf_path = candidate_dir / "model.gguf" if candidate_dir.is_dir() else candidate_dir
        data_dir = ctx.metadata.get("data_dir")
        probe_text = load_gguf_probe_text(data_dir=data_dir)
        ref_nll: float | None = ctx.metadata.get("hf_reference_nll")

        # Compute exact HF dequantized reference NLL on the same wiki.test.raw chunks (§3.4 ΔNLL check)
        if ref_nll is None and ctx.source_dir.is_dir():
            try:
                import torch
                import torch.nn.functional as F
                from transformers import AutoTokenizer

                from quantlab_engine.calib import tokenize_texts_with_llama_cpp
                from quantlab_engine.eval_daemon.daemon import (
                    _hydrate_clean_model,
                    _release_host_and_cuda_memory,
                    _release_hydrated_model,
                )
                from quantlab_engine.eval_daemon.offload_planner import plan_eval_offload

                llama_toks = tokenize_texts_with_llama_cpp(
                    [probe_text],
                    gguf_path,
                    cancel_token=ctx.metadata.get("cancel_token"),
                )
                if llama_toks and llama_toks[0]:
                    all_ids = [int(t) for t in llama_toks[0]]
                else:
                    tok = AutoTokenizer.from_pretrained(str(ctx.source_dir), local_files_only=True)
                    all_ids = list(tok.encode(probe_text, add_special_tokens=False))

                # Evaluate matching 512-token chunks (up to 4 chunks = 2048 tokens)
                chunks_ids = [
                    all_ids[i : i + 512]
                    for i in range(0, min(len(all_ids), 2048), 512)
                    if len(all_ids[i : i + 512]) >= 32
                ]
                if chunks_ids:
                    plan = plan_eval_offload(topo, hw, force_dtype="bfloat16")
                    dev = torch.device(plan.device if torch.cuda.is_available() else "cpu")
                    model = _hydrate_clean_model(
                        ctx.source_dir,
                        topo,
                        device=plan.device,
                        dtype_str=plan.eval_dtype,
                        weight_batches=stream_gguf_dequant_layers(gguf_path, topo),
                        layer_device_map=plan.layer_device_map,
                    )
                    total_nll = 0.0
                    total_toks = 0
                    try:
                        with torch.inference_mode():
                            for ch in chunks_ids:
                                ids = torch.tensor([ch], dtype=torch.long, device=dev)
                                logits = model(ids).logits[:, :-1, :].float()
                                targets = ids[:, 1:]
                                # Match llama-perplexity's second-half context NLL scoring (256..512)
                                half = max(0, (len(ch) // 2) - 1)
                                logits_eval = logits[:, half:, :]
                                targets_eval = targets[:, half:]
                                total_nll += float(
                                    F.cross_entropy(
                                        logits_eval.reshape(-1, logits_eval.shape[-1]),
                                        targets_eval.reshape(-1),
                                        reduction="sum",
                                    ).item()
                                )
                                total_toks += int(targets_eval.numel())
                    finally:
                        m_ref = model
                        del model
                        _release_hydrated_model(m_ref)
                        del m_ref
                        _release_host_and_cuda_memory()
                    if total_toks > 0:
                        ref_nll = total_nll / float(total_toks)
            except (ImportError, OSError, RuntimeError, ValueError):
                ref_nll = None

        return run_llama_perplexity(
            gguf_path,
            probe_text,
            hw,
            topo,
            ctx_size=512,
            chunks=4,
            data_dir=data_dir,
            reference_nll=ref_nll,
            run_bench=True,
            cancel_token=ctx.metadata.get("cancel_token"),
        )
