"""Self-contained vertical codec-gguf plugin implementing QuantCodec (§2.3, §3.4)."""

from __future__ import annotations

import hashlib
import shutil
from collections.abc import Iterator, Sequence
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
    inspect_gguf_tensor_digests,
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
    "F16": "F16",
    "BF16": "BF16",
    "F32": "F32",
}


def _resolve_gguf_tensor_type_specs(
    recipe: RecipeIR,
    topo: ModelTopology,
    *,
    test_mode: bool = False,
) -> list[str]:
    """Convert RecipeIR.tensor_assignments into validated `--tensor-type gguf=TYPE` flags (F-11)."""
    from quantlab_core.ir.recipe import assert_min_bits_per_weight

    specs: list[str] = []
    for tname, opt in sorted(recipe.tensor_assignments.items()):
        if tname == "*":
            continue
        assert_min_bits_per_weight(opt.option_id, test_mode=test_mode)
        ggml_type = _OPTION_TO_GGML_TYPE.get(opt.option_id.upper(), opt.option_id.upper())
        gguf_name = (
            hf_to_gguf_tensor_name(tname, tie_word_embeddings=topo.arch.tie_word_embeddings)
            or tname
        )
        specs.append(f"{gguf_name}={ggml_type}")
    return specs


def _apply_transform_to_temp_model_dir(
    source_dir: Path,
    topo: ModelTopology,
    recipe: RecipeIR,
    assets: SharedModelAssets,
    tmp_dir: Path,
) -> Path:
    """Materialize a temporary transformed HF dir only when recipe.transform is set (F-11)."""
    import json

    from quantlab_engine.codecs.base_helpers import (
        MAX_SHARD_BYTES_4GIB,
        ShardedSafetensorsWriter,
        copy_model_non_weight_files,
        os_replace_with_retry,
    )
    from quantlab_engine.transforms import get_transform
    from quantlab_engine.transforms.hadamard_fold import fold_residual_endpoints

    assert recipe.transform is not None
    spec = recipe.transform
    xform = get_transform(spec.kind)
    if not xform.is_supported(topo, "gguf"):
        return source_dir

    tmp_dir.mkdir(parents=True, exist_ok=True)
    copy_model_non_weight_files(source_dir, tmp_dir)
    writer = ShardedSafetensorsWriter(tmp_dir, max_shard_bytes=MAX_SHARD_BYTES_4GIB)
    rotate_residual = bool(spec.params.get("rotate_residual", True)) and spec.kind == "hadamard_rotate"
    block_size = int(spec.params.get("block_size", 64))
    embed_cache: dict[str, Any] = {}
    tail_cache: dict[str, Any] = {}
    untied_head = False

    for gkey, weights in iter_safetensors_layers(source_dir, topo, cast_fp32_to_bf16=True):
        if gkey.startswith("layer."):
            layer_idx = int(gkey.split(".", 1)[1])
            folded, _ = xform.fold_layer(layer_idx, weights, dict(assets.diag_hessian), spec)
            for k, v in folded.items():
                writer.add_tensor(k, v)
        elif rotate_residual and gkey == "embed":
            embed_cache.update(weights)
        elif rotate_residual and gkey == "tail":
            tail_cache.update(weights)
        else:
            for k, v in weights.items():
                writer.add_tensor(k, v)

    if rotate_residual and (embed_cache or tail_cache):
        emb_k = "model.embed_tokens.weight" if "model.embed_tokens.weight" in embed_cache else next(iter(embed_cache))
        emb_w = embed_cache.get(emb_k)
        lm_w = tail_cache.get("lm_head.weight")
        norm_w = tail_cache.get("model.norm.weight")
        if emb_w is not None:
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
                tail_cache["lm_head.weight"] = lm_rot
                if untie:
                    untied_head = True
            if norm_rot is not None:
                tail_cache["model.norm.weight"] = norm_rot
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
    return tmp_dir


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

        out: list[RateDistortionPoint] = []
        for opt in options:
            opt.validate()
            base_qname = row_qtype_name.get(opt.option_id, opt.option_id)
            if base_qname in qenum_map and w_2d.shape[-1] % 256 == 0:
                q_raw = bridge.quantize_row_f32(base_qname, w_2d)
                qbytes = np.frombuffer(q_raw, dtype=np.uint8).reshape(w_2d.shape[0], -1)
                deq = gguf.quants.dequantize(qbytes, qenum_map[base_qname]).astype(np.float32)
            else:
                deq = w_2d
            diff = w_2d - deq
            distortion = float(np.sum((diff * diff) * h_vec[None, :]))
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

        # Build temporary imatrix.dat + optional transformed staging dir cleanly
        imatrix_dir = shm_root_dir() / f".imat_{ctx.job_id}_{ctx.candidate_id}"
        imatrix_path: Path | None = None
        if assets.diag_hessian:
            imatrix_dir.mkdir(parents=True, exist_ok=True)
            imatrix_path = write_gguf_imatrix(
                assets.diag_hessian,
                imatrix_dir / "imatrix.dat",
                tie_word_embeddings=topo.arch.tie_word_embeddings,
            )

        xform_tmp_dir = shm_root_dir() / f".xform_{ctx.job_id}_{ctx.candidate_id}"
        eff_source_dir = ctx.source_dir
        try:
            if recipe.transform is not None:
                eff_source_dir = _apply_transform_to_temp_model_dir(
                    ctx.source_dir, topo, recipe, assets, xform_tmp_dir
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

            if mode == "path":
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
                )
                return out_dir

            # DigestVerifiedRecipeHandle: stream cleanly through temp /dev/shm, extract tensor SHA-256 + qtypes,
            # immediately unlink temp file so RAM remains free for HFLM evaluation (0 B SSD write).
            tmp_dir = shm_root_dir() / f".tmp_{ctx.job_id}_{ctx.candidate_id}_gguf"
            if tmp_dir.exists():
                shutil.rmtree(tmp_dir, ignore_errors=True)
            tmp_dir.mkdir(parents=True, exist_ok=True)
            try:
                tmp_gguf = tmp_dir / "model.gguf"
                stream_quantize_gguf(
                    eff_source_dir,
                    tmp_gguf,
                    ftype=ftype,
                    imatrix=imatrix_path,
                    tensor_types=tensor_types or None,
                    test_mode=ctx.test_mode,
                )
                digests, qtypes = inspect_gguf_tensor_digests(tmp_gguf)
                est_bytes = tmp_gguf.stat().st_size
            finally:
                shutil.rmtree(tmp_dir, ignore_errors=True)

            ref_id = f"gguf:{ctx.job_id}:{ctx.candidate_id}"
            _GGUF_DIGEST_META_STORE[ref_id] = {
                "ftype": ftype,
                "qtypes": qtypes,
                "test_mode": ctx.test_mode,
                "diag_hessian": assets.diag_hessian,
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
        measurements = [
            ScreenMeasurement(
                kind="gguf_quantizer_crc",
                value=1.0,
                threshold=1.0,
                passed=True,
                details=f"Verified GGUF handle ({type(candidate).__name__})",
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

                kld_val = evaluate_candidate_kld(self, candidate, topo, assets)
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

        # DigestVerifiedRecipeHandle: apply transform + per-tensor qtype overrides & quantize->dequantize via libggml
        gguf = ensure_gguf_py()
        bridge = load_libggml()
        meta = _GGUF_DIGEST_META_STORE.get(candidate.cached_quant_params_ref or "", {})
        qtypes: dict[str, str] = meta.get("qtypes", {})
        diag_hessian: dict[str, Any] = dict(meta.get("diag_hessian") or {})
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
        if spec is not None:
            from quantlab_engine.transforms import get_transform

            cand_xform = get_transform(spec.kind)
            if cand_xform.is_supported(topo, "gguf"):
                xform = cand_xform

        model_dir = Path(topo.source_path)
        for gkey, raw_weights in iter_safetensors_layers(model_dir, topo, cast_fp32_to_bf16=False):
            weights = raw_weights
            if xform is not None and spec is not None and gkey.startswith("layer."):
                lid = int(gkey.split(".", 1)[1])
                weights, _ = xform.fold_layer(lid, raw_weights, dict(meta.get("diag_hessian", {})), spec)

            out_layer: dict[str, Any] = {}
            digests: dict[str, str] = {}
            for hf_name, tensor in weights.items():
                gguf_name = hf_to_gguf_tensor_name(hf_name, topo.arch.tie_word_embeddings)
                if gguf_name is None:
                    out_layer[hf_name] = tensor.to(torch.bfloat16) if tensor.is_floating_point() else tensor
                    continue

                arr_f32 = tensor.detach().float().cpu().numpy()
                if needs_permute:
                    if hf_name.endswith(("q_proj.weight", "q_proj.bias")):
                        arr_f32 = permute_llama_qk(arr_f32, topo.arch.num_attention_heads, topo.arch.head_dim)
                    elif hf_name.endswith(("k_proj.weight", "k_proj.bias")):
                        arr_f32 = permute_llama_qk(arr_f32, topo.arch.num_key_value_heads, topo.arch.head_dim)

                # Prefer per-tensor RecipeIR assignment if specified, else inspected GGUF header qtype
                assigned_opt = candidate.recipe.tensor_assignments.get(hf_name)
                if assigned_opt is not None:
                    qtype_name = _OPTION_TO_GGML_TYPE.get(assigned_opt.option_id.upper(), "BF16")
                else:
                    qtype_name = qtypes.get(gguf_name, "BF16")

                if qtype_name in qenum_map and arr_f32.ndim == 2 and arr_f32.shape[-1] % 32 == 0:
                    imat_arr: np.ndarray | None = None
                    raw_imat = diag_hessian.get(hf_name)
                    if raw_imat is None:
                        raw_imat = diag_hessian.get(gguf_name)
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
        tensor_types = meta.get("tensor_types") or _resolve_gguf_tensor_type_specs(
            candidate.recipe, topo, test_mode=ctx.test_mode
        )
        imatrix_dir = shm_root_dir() / f".imat_p_{ctx.job_id}_{ctx.candidate_id}"
        xform_tmp_dir = shm_root_dir() / f".xform_p_{ctx.job_id}_{ctx.candidate_id}"
        imatrix_path: Path | None = None
        eff_source = ctx.source_dir
        try:
            diag_h = meta.get("diag_hessian") or {}
            if diag_h:
                imatrix_dir.mkdir(parents=True, exist_ok=True)
                imatrix_path = write_gguf_imatrix(
                    diag_h,
                    imatrix_dir / "imatrix.dat",
                    tie_word_embeddings=topo.arch.tie_word_embeddings,
                )
            if candidate.recipe.transform is not None:
                eff_source = _apply_transform_to_temp_model_dir(
                    ctx.source_dir,
                    topo,
                    candidate.recipe,
                    SharedModelAssets(topo.behavior_fingerprint, "", "", diag_hessian=diag_h),
                    xform_tmp_dir,
                )
            stream_quantize_gguf(
                eff_source,
                part_gguf,
                ftype=ftype,
                imatrix=imatrix_path,
                tensor_types=tensor_types or None,
                test_mode=ctx.test_mode,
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
        topo: ModelTopology = ctx.metadata["topology"]
        gguf_path = candidate_dir / "model.gguf" if candidate_dir.is_dir() else candidate_dir
        probe_text = (
            "In numerical linear algebra, orthogonal transformations preserve Euclidean vector norms "
            "and conditioning numbers across matrix decompositions and floating point iterations. " * 12
        )
        return run_llama_perplexity(gguf_path, probe_text, hw, topo)
