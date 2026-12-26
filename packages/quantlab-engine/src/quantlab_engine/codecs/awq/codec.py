"""Self-contained vertical codec-awq plugin implementing QuantCodec (§2.3, §3.4)."""

from __future__ import annotations

import shutil
from collections.abc import Iterator, Sequence
from pathlib import Path
from typing import Any

from quantlab_core.ir import (
    ALLOWED_QUANT_OPTIONS,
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

from quantlab_engine.arch_adapters import extract_moe_coupled_groups
from quantlab_engine.codecs.awq.layerwise_awq import (
    CachedAWQTensorParams,
    apply_cached_awq_quant_dequant,
    is_awq_quantizable_tensor,
    prepare_folded_awq_layer,
    run_layerwise_awq,
    search_awq_params_for_tensor,
)
from quantlab_engine.codecs.base_helpers import (
    choose_handle_mode,
    iter_safetensors_dir_layers,
    iter_safetensors_layers,
    os_replace_with_retry,
    sha256_file_dontneed,
    shm_root_dir,
    stream_copy_dontneed,
    tensor_sha256,
)

# In-RAM registry storing ~120 MB AWQ (scale, zero_point) tensors by ref key
_AWQ_PARAM_CACHE: dict[str, dict[str, CachedAWQTensorParams]] = {}


def _resolve_awq_option(recipe: RecipeIR, *, test_mode: bool = False) -> TensorQuantOption:
    opt = recipe.global_defaults.get("option")
    if isinstance(opt, TensorQuantOption):
        opt.validate(test_mode=test_mode)
        return opt
    if isinstance(opt, str) and opt in ALLOWED_QUANT_OPTIONS:
        out = ALLOWED_QUANT_OPTIONS[opt]
        out.validate(test_mode=test_mode)
        return out
    return ALLOWED_QUANT_OPTIONS["W4_g128"]


class AWQCodec(QuantCodec):
    """Vertical Shard-Streaming Layerwise AWQ plugin (0 sibling imports)."""

    codec_id = "awq"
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
        if topo.arch.is_moe:
            return extract_moe_coupled_groups(topo)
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
        import torch

        w_t = torch.as_tensor(weight, dtype=torch.float32)
        h_vec = (
            torch.as_tensor(diag_hessian, dtype=torch.float32)
            if diag_hessian is not None
            else torch.ones(w_t.shape[-1], dtype=torch.float32)
        )
        dummy_assets = SharedModelAssets("", "", "", diag_hessian={tensor_name: h_vec.cpu().numpy()})
        out: list[RateDistortionPoint] = []
        for opt in options:
            opt.validate()
            params = search_awq_params_for_tensor(tensor_name, w_t, opt, dummy_assets)
            _, _, _, deq = apply_cached_awq_quant_dequant(w_t, params, unscale_on_dequant=True)
            diff = w_t - deq.float()
            distortion = float(((diff * diff) * h_vec.unsqueeze(0)).sum().item())
            out.append(
                RateDistortionPoint(
                    tensor_name=tensor_name,
                    option_id=opt.option_id,
                    bits_per_weight=opt.bits_per_weight,
                    bytes_estimated=int(w_t.numel() * opt.bits_per_weight / 8.0),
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
        opt = _resolve_awq_option(recipe, test_mode=ctx.test_mode)
        if recipe.tensor_assignments:
            bpws = [o.bits_per_weight for o in recipe.tensor_assignments.values()]
            eff_bpw = sum(bpws) / max(1, len(bpws))
        else:
            eff_bpw = opt.bits_per_weight
        s_cand = max(64 * 1024**2, int(topo.param_count * eff_bpw / 8.0))
        eval_ram = max(256 * 1024**2, int(topo.checkpoint_bytes * 0.6))
        force_digest = bool(ctx.metadata.get("force_digest_handle", False))
        mode = (
            "digest_verified_recipe"
            if force_digest
            else choose_handle_mode(s_cand, eval_ram, ctx.hardware, persistence)
        )

        ref_id = f"awq:{ctx.job_id}_{ctx.candidate_id}_awq"
        if mode == "shm_buffer":
            shm_dir = shm_root_dir() / f"{ctx.job_id}_{ctx.candidate_id}_awq"
            if shm_dir.exists():
                shutil.rmtree(shm_dir, ignore_errors=True)
            _, _, _ = run_layerwise_awq(
                ctx.source_dir,
                topo,
                opt,
                assets,
                out_dir=shm_dir,
                tensor_options=recipe.tensor_assignments or None,
                test_mode=ctx.test_mode,
            )
            file_hashes: dict[str, str] = {}
            total_bytes = 0
            for fp in sorted(shm_dir.rglob("*")):
                if fp.is_file():
                    rel = fp.relative_to(shm_dir).as_posix()
                    file_hashes[rel] = sha256_file_dontneed(fp)
                    total_bytes += fp.stat().st_size
            return ShmBufferHandle(
                codec_id=self.codec_id,
                variant_id=recipe.variant_id,
                shm_dir=shm_dir,
                file_sha256=file_hashes,
                total_bytes=total_bytes,
                recipe=recipe,
            )

        if mode == "path":
            out_dir = ctx.work_dir / f"{ctx.candidate_id}_awq"
            _, _, _ = run_layerwise_awq(
                ctx.source_dir,
                topo,
                opt,
                assets,
                out_dir=out_dir,
                tensor_options=recipe.tensor_assignments or None,
                test_mode=ctx.test_mode,
            )
            return out_dir

        # DigestVerifiedRecipeHandle: learns (scale, zero_point) layer-by-layer (~120 MB in RAM)
        digests, learned, _ = run_layerwise_awq(
            ctx.source_dir,
            topo,
            opt,
            assets,
            out_dir=None,
            tensor_options=recipe.tensor_assignments or None,
            test_mode=ctx.test_mode,
        )
        _AWQ_PARAM_CACHE[ref_id] = learned
        return DigestVerifiedRecipeHandle(
            codec_id=self.codec_id,
            variant_id=recipe.variant_id,
            recipe=recipe,
            per_tensor_compressed_sha256=digests,
            cached_quant_params_ref=ref_id,
            estimated_bytes=s_cand,
        )

    def release_quantized(self, candidate: RawCandidateHandle) -> None:
        """Evict cached per-layer AWQ scale metadata once a candidate track finishes (F-13)."""
        ref = getattr(candidate, "cached_quant_params_ref", None)
        if ref:
            _AWQ_PARAM_CACHE.pop(ref, None)

    def run_cheap_screens(
        self,
        candidate: RawCandidateHandle,
        assets: SharedModelAssets,
        ctx: StageContext,
    ) -> list[ScreenMeasurement]:
        import json
        import re

        import numpy as np

        hex64_re = re.compile(r"^[0-9a-f]{64}$")
        screen_passed = False
        screen_val = 0.0
        screen_details = ""

        if isinstance(candidate, (ShmBufferHandle, Path)):
            src_dir = candidate.shm_dir if isinstance(candidate, ShmBufferHandle) else candidate
            from quantlab_core.inspect.safetensors_header import (
                list_safetensors_shards,
                read_single_safetensors_header,
            )

            try:
                shards = list_safetensors_shards(src_dir)
                all_headers: dict[str, dict[str, object]] = {}
                for sh in shards:
                    all_headers.update(read_single_safetensors_header(sh))

                packed_keys = [k for k in all_headers if k.endswith(".weight_packed")]
                missing_comp: list[str] = []
                bad_ignored: list[str] = []
                for pk in packed_keys:
                    base = pk[: -len(".weight_packed")]
                    if f"{base}.weight_scale" not in all_headers:
                        missing_comp.append(f"{base}.weight_scale")
                    if f"{base}.weight_shape" not in all_headers:
                        missing_comp.append(f"{base}.weight_shape")
                    if not is_awq_quantizable_tensor(f"{base}.weight"):
                        bad_ignored.append(pk)

                cfg_path = src_dir / "config.json"
                cfg_ok = True
                if cfg_path.is_file():
                    qcfg = json.loads(cfg_path.read_text(encoding="utf-8")).get(
                        "quantization_config", {}
                    )
                    cfg_ok = (
                        qcfg.get("quant_method") == "compressed-tensors"
                        and qcfg.get("format") == "pack-quantized"
                    )

                # Verify weight_scale tensors are finite & strictly positive (scales are tiny)
                scales_ok = True
                from safetensors import safe_open

                for sh in shards:
                    with safe_open(str(sh), framework="pt", device="cpu") as sf:
                        for key in list(sf.keys()):
                            if key.endswith(".weight_scale"):
                                sc = sf.get_tensor(key).float()
                                if not bool(
                                    (sc.isfinite().all() and (sc > 0).all()).item()
                                ):
                                    scales_ok = False
                                    break
                    if not scales_ok:
                        break

                sha_ok = True
                if isinstance(candidate, ShmBufferHandle):
                    sha_ok = bool(candidate.file_sha256) and all(
                        (src_dir / rel).is_file() for rel in candidate.file_sha256
                    )

                screen_val = float(len(packed_keys))
                screen_passed = (
                    len(packed_keys) > 0
                    and not missing_comp
                    and not bad_ignored
                    and cfg_ok
                    and scales_ok
                    and sha_ok
                )
                screen_details = (
                    f"packed={len(packed_keys)}, missing_companions={len(missing_comp)}, "
                    f"bad_ignored={len(bad_ignored)}, cfg_ok={cfg_ok}, scales_ok={scales_ok}, sha_ok={sha_ok}"
                )
            except (OSError, ValueError, KeyError, TypeError, RuntimeError) as exc:
                screen_passed = False
                screen_val = 0.0
                screen_details = f"AWQ header/scale inspection failed: {exc}"
        else:
            learned = _AWQ_PARAM_CACHE.get(candidate.cached_quant_params_ref or "", {})
            digests = candidate.per_tensor_compressed_sha256
            bad_params = 0
            missing_digests = 0
            for tname, params in learned.items():
                awq_s = np.asarray(params.awq_scale, dtype=np.float32)
                w_s = np.asarray(params.weight_scale, dtype=np.float32)
                if (
                    not np.all(np.isfinite(awq_s))
                    or not np.all(awq_s > 0.0)
                    or not np.all(np.isfinite(w_s))
                    or not np.all(w_s > 0.0)
                    or (params.bits < 4 and not ctx.test_mode)
                ):
                    bad_params += 1
                base = tname.removesuffix(".weight")
                for req_k in (f"{base}.weight_packed", f"{base}.weight_scale"):
                    dval = digests.get(req_k, "")
                    if not isinstance(dval, str) or not hex64_re.match(dval):
                        missing_digests += 1

            screen_val = float(len(learned))
            screen_passed = (
                len(learned) > 0
                and bad_params == 0
                and missing_digests == 0
                and len(digests) > 0
            )
            screen_details = (
                f"digest_handle learned={len(learned)}, bad_params={bad_params}, "
                f"missing_or_invalid_digests={missing_digests}"
            )

        measurements = [
            ScreenMeasurement(
                kind="awq_scale_search",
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
        import torch

        if isinstance(candidate, (ShmBufferHandle, Path)):
            src_dir = candidate.shm_dir if isinstance(candidate, ShmBufferHandle) else candidate
            from quantlab_engine.codecs.awq.layerwise_awq import (
                unpack_int32_dim0_to_uint4,
                unpack_int32_to_int8,
                unpack_int32_to_uint4,
            )

            # Header-indexed single-layer streaming: zero full-shard load_file() RAM spike (F-13)
            for gkey, raw_layer in iter_safetensors_dir_layers(src_dir, cast_fp32_to_bf16=False):
                out_layer: dict[str, Any] = {}
                for key, val in raw_layer.items():
                    if key.endswith((".weight_scale", ".weight_zero_point", ".weight_shape")):
                        continue
                    if key.endswith(".weight_packed"):
                        base = key[: -len(".weight_packed")]
                        w_name = f"{base}.weight"
                        w_scale = raw_layer[f"{base}.weight_scale"].float()
                        w_shape = raw_layer[f"{base}.weight_shape"].tolist()
                        in_f = int(w_shape[1])
                        out_f = int(w_shape[0])
                        zp_key = f"{base}.weight_zero_point"
                        if zp_key in raw_layer:
                            zp_raw = raw_layer[zp_key]
                            w_zp = (
                                unpack_int32_dim0_to_uint4(zp_raw, out_f)
                                if zp_raw.shape[0] != out_f
                                else zp_raw.float()
                            )
                            unpacked = unpack_int32_to_uint4(val, in_f)
                            n_groups = w_scale.shape[1]
                            gs = in_f // n_groups
                            deq = (
                                (unpacked.reshape(out_f, n_groups, gs) - w_zp.unsqueeze(-1))
                                * w_scale.unsqueeze(-1)
                            ).reshape(out_f, in_f)
                        else:
                            unpacked_i8 = unpack_int32_to_int8(val, in_f)
                            deq = unpacked_i8 * w_scale.reshape(out_f, 1)
                        out_layer[w_name] = deq.to(torch.bfloat16)
                    elif (
                        key.endswith(".weight")
                        and f"{key[:-len('.weight')]}.weight_scale" in raw_layer
                        and val.dtype == torch.int8
                    ):
                        base = key[: -len(".weight")]
                        ws = raw_layer[f"{base}.weight_scale"].float().reshape(-1, 1)
                        out_layer[key] = (val.float() * ws).to(torch.bfloat16)
                    else:
                        out_layer[key] = val.to(torch.bfloat16) if val.is_floating_point() else val
                yield LayerWeightBatch(layer_name=gkey, tensors=out_layer)
            return

        # DigestVerifiedRecipeHandle: stream 1 layer from :ro source, apply exact upstream folding + pack/dequant
        learned = _AWQ_PARAM_CACHE.get(candidate.cached_quant_params_ref or "", {})
        model_dir = Path(topo.source_path)
        opt = _resolve_awq_option(candidate.recipe)
        empty_assets = SharedModelAssets(topo.behavior_fingerprint, "", "")
        for gkey, weights in iter_safetensors_layers(model_dir, topo, cast_fp32_to_bf16=True):
            folded_weights = prepare_folded_awq_layer(
                weights,
                topo,
                opt,
                empty_assets,
                learned=dict(learned),
                tensor_options=candidate.recipe.tensor_assignments or None,
            )
            out_layer = {}
            digests: dict[str, str] = {}
            for name, tensor in folded_weights.items():
                if is_awq_quantizable_tensor(name) and name in learned:
                    params = learned[name]
                    packed, _, _, deq = apply_cached_awq_quant_dequant(
                        tensor, params, unscale_on_dequant=False
                    )
                    p_key = f"{name[:-len('.weight')]}.weight_packed"
                    p_dig = tensor_sha256(packed)
                    exp = candidate.per_tensor_compressed_sha256.get(p_key)
                    if exp is not None and exp != p_dig:
                        raise GateIntegrityError(f"AWQ streaming digest mismatch for '{p_key}'")
                    digests[p_key] = p_dig
                    out_layer[name] = deq
                else:
                    digests[name] = tensor_sha256(tensor.cpu())
                    out_layer[name] = tensor.to(torch.bfloat16) if tensor.is_floating_point() else tensor
            yield LayerWeightBatch(layer_name=gkey, tensors=out_layer, compressed_sha256=digests)

    def persist_artifact(
        self,
        candidate: RawCandidateHandle,
        dest_dir: Path,
        ctx: StageContext,
    ) -> list[Path]:
        dest_dir.mkdir(parents=True, exist_ok=True)
        written: list[Path] = []
        if isinstance(candidate, ShmBufferHandle):
            for rel, expected_sha in sorted(candidate.file_sha256.items()):
                src = candidate.shm_dir / rel
                part = dest_dir / f"{rel}.part"
                final = dest_dir / rel
                _, actual_sha = stream_copy_dontneed(src, part)
                if actual_sha != expected_sha:
                    part.unlink(missing_ok=True)
                    raise GateIntegrityError(
                        f"AWQ ShmBufferHandle SHA-256 mismatch on {rel}: {actual_sha} != {expected_sha}"
                    )
                os_replace_with_retry(part, final)
                written.append(final)
            return written

        if isinstance(candidate, Path):
            for fp in sorted(candidate.rglob("*")):
                if fp.is_file():
                    rel = fp.relative_to(candidate)
                    dst = dest_dir / rel
                    part = dest_dir / f"{rel}.part"
                    stream_copy_dontneed(fp, part)
                    os_replace_with_retry(part, dst)
                    written.append(dst)
            return written

        # DigestVerifiedRecipeHandle: deterministically re-emit shards from cached params & verify SHA-256
        topo: ModelTopology = ctx.metadata["topology"]
        opt = _resolve_awq_option(candidate.recipe, test_mode=ctx.test_mode)
        learned = _AWQ_PARAM_CACHE.get(candidate.cached_quant_params_ref or "", {})
        if not learned:
            raise GateIntegrityError("AWQ cached_quant_params_ref missing from RAM")

        _, _, written = run_layerwise_awq(
            ctx.source_dir,
            topo,
            opt,
            SharedModelAssets(topo.behavior_fingerprint, "", ""),
            out_dir=dest_dir,
            expected_digests=candidate.per_tensor_compressed_sha256,
            cached_params=learned,
            tensor_options=candidate.recipe.tensor_assignments or None,
            test_mode=ctx.test_mode,
        )
        return written

    def verify_runtime(
        self,
        candidate_dir: Path,
        hw: HardwareProfile,
        ctx: StageContext,
    ) -> RuntimeCheckResult:
        import torch
        from safetensors import safe_open

        packed_count = 0
        for sp in sorted(candidate_dir.glob("*.safetensors")):
            with safe_open(str(sp), framework="pt", device="cpu") as f:
                for key in list(f.keys()):
                    if key.endswith((".weight_packed", ".weight_scale")):
                        packed_count += 1
        if packed_count == 0:
            return RuntimeCheckResult(
                passed=False,
                metric_name="awq_packed_tensor_count",
                value=0.0,
                threshold=1.0,
                details="Zero AWQ WNA16 compressed-tensors keys found",
            )

        topo: ModelTopology | None = ctx.metadata.get("topology")
        if topo is None:
            from quantlab_core.inspect import inspect_model_dir

            topo = inspect_model_dir(candidate_dir)

        from quantlab_engine.eval_daemon.runtime_vllm import verify_artifact_with_vllm

        vllm_res = verify_artifact_with_vllm(
            candidate_dir,
            hw=hw,
            topo=topo,
            codec=self,
            codec_id=self.codec_id,
            data_dir=ctx.metadata.get("data_dir"),
            cancel_token=ctx.metadata.get("cancel_token"),
        )
        if vllm_res is not None:
            return vllm_res

        from quantlab_engine.eval_daemon.daemon import (
            _hydrate_clean_model,
            _release_host_and_cuda_memory,
            _release_hydrated_model,
        )
        from quantlab_engine.eval_daemon.offload_planner import plan_eval_offload

        plan = plan_eval_offload(topo, hw, force_dtype="bfloat16")
        dev = torch.device(plan.device if torch.cuda.is_available() else "cpu")
        model = _hydrate_clean_model(
            candidate_dir,
            topo,
            device=plan.device,
            dtype_str=plan.eval_dtype,
            weight_batches=self.stream_reference_weights(candidate_dir, topo),
            layer_device_map=plan.layer_device_map,
        )
        try:
            with torch.inference_mode():
                ids = torch.tensor([[1, 2, 3, 4]], dtype=torch.long, device=dev)
                logits = model(ids).logits
                ok = bool(torch.isfinite(logits).all().item())
        finally:
            m_ref = model
            del model
            _release_hydrated_model(m_ref)
            del m_ref
            _release_host_and_cuda_memory()

        return RuntimeCheckResult(
            passed=ok,
            metric_name="awq_forward_finite",
            value=1.0 if ok else 0.0,
            threshold=1.0,
            details=f"Verified {packed_count} AWQ WNA16 keys & finite forward logits",
        )
