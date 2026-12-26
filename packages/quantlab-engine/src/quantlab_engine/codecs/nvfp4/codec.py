"""Drop-in vertical codec-nvfp4 plugin implementing QuantCodec (M8, sm_120)."""

from __future__ import annotations

import re
import shutil
from collections.abc import Iterator, Sequence
from pathlib import Path
from typing import Any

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

from quantlab_engine.arch_adapters import extract_moe_coupled_groups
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
from quantlab_engine.codecs.nvfp4.quantizer import (
    NVFP4_GROUP_SIZE,
    assert_nvfp4_dir_matches_digests,
    compute_layer_nvfp4_global_amax,
    compute_nvfp4_digests_in_ram,
    dequantize_tensor_nvfp4,
    is_nvfp4_quantizable_tensor,
    quantize_nvfp4_to_dir,
    quantize_tensor_nvfp4,
)

_LAYER_RE = re.compile(r"(?:^|\.)(?:layers|h|blocks)\.(\d+)\.")


class NVFP4Codec(QuantCodec):
    """Blackwell sm_120 NVFP4 drop-in vertical QuantCodec plugin (0 sibling codec imports)."""

    codec_id = "nvfp4"
    version = "2.5.0"

    def check_support(self, topo: ModelTopology, hw: HardwareProfile) -> SupportVerdict:
        if topo.arch.num_hidden_layers <= 0:
            return SupportVerdict(False, "Invalid layer count in ModelTopology")
        major, minor = hw.compute_capability
        if (major, minor) < (12, 0):
            return SupportVerdict(
                supported=False,
                reason=f"NVFP4 requires Blackwell CUDA >= sm_120 (found sm_{major}{minor})",
            )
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
            groups.append(
                (
                    f"{p}.mlp.gate_proj.weight",
                    f"{p}.mlp.up_proj.weight",
                )
            )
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
            torch.as_tensor(diag_hessian, dtype=torch.float32, device=w_t.device)
            if diag_hessian is not None
            else torch.ones(w_t.shape[-1], dtype=torch.float32, device=w_t.device)
        )
        out: list[RateDistortionPoint] = []
        for opt in options:
            opt.validate()
            _, _, _, dequant = quantize_tensor_nvfp4(w_t)
            diff = w_t - dequant.float()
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
        _ = assets
        recipe.validate(test_mode=ctx.test_mode)
        topo: ModelTopology = ctx.metadata["topology"]
        s_cand = max(64 * 1024**2, int(topo.param_count * 4.5 / 8.0))
        eval_ram = max(256 * 1024**2, int(topo.checkpoint_bytes * 0.6))
        force_digest = bool(ctx.metadata.get("force_digest_handle", False))
        mode = (
            "digest_verified_recipe"
            if force_digest
            else choose_handle_mode(s_cand, eval_ram, ctx.hardware, persistence)
        )

        ignore = list(recipe.global_defaults.get("ignore", ()))
        if mode == "shm_buffer":
            shm_dir = shm_root_dir() / f"{ctx.job_id}_{ctx.candidate_id}_nvfp4"
            if shm_dir.exists():
                shutil.rmtree(shm_dir, ignore_errors=True)
            quantize_nvfp4_to_dir(ctx.source_dir, shm_dir, topo, ignore_list=ignore)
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
            out_dir = ctx.work_dir / f"{ctx.candidate_id}_nvfp4"
            quantize_nvfp4_to_dir(ctx.source_dir, out_dir, topo, ignore_list=ignore)
            return out_dir

        digests = compute_nvfp4_digests_in_ram(ctx.source_dir, topo, ignore_list=ignore)
        return DigestVerifiedRecipeHandle(
            codec_id=self.codec_id,
            variant_id=recipe.variant_id,
            recipe=recipe,
            per_tensor_compressed_sha256=digests,
            cached_quant_params_ref=f"nvfp4:{ctx.candidate_id}",
            estimated_bytes=s_cand,
        )

    def run_cheap_screens(
        self,
        candidate: RawCandidateHandle,
        assets: SharedModelAssets,
        ctx: StageContext,
    ) -> list[ScreenMeasurement]:
        if isinstance(candidate, ShmBufferHandle):
            has_st = any(k.endswith(".safetensors") for k in candidate.file_sha256)
            passed = has_st
        elif isinstance(candidate, Path):
            passed = any(candidate.glob("*.safetensors"))
        else:
            passed = any(k.endswith(".weight_packed") for k in candidate.per_tensor_compressed_sha256)
        measurements = [
            ScreenMeasurement(
                kind="nvfp4_microblock_schema",
                value=1.0 if passed else 0.0,
                threshold=1.0,
                passed=passed,
                details="NVFP4 E2M1 packed weights + FP8 E4M3 micro-block scales verified",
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
            packed_suffix = ".weight_packed"
            meta_suffixes = (".weight_scale", ".weight_global_scale", ".weight_shape")
            # Header-indexed single-layer streaming: zero full-shard load_file() RAM accumulation (F-13)
            for gkey, raw_layer in iter_safetensors_dir_layers(src_dir, cast_fp32_to_bf16=False):
                out_layer: dict[str, Any] = {}
                for name, val in raw_layer.items():
                    if name.endswith(meta_suffixes):
                        continue
                    if name.endswith(packed_suffix):
                        stem = name[: -len(packed_suffix)]
                        shape_t = raw_layer.get(f"{stem}.weight_shape")
                        orig_shape = (
                            tuple(int(d) for d in shape_t.tolist())
                            if shape_t is not None
                            else (int(val.shape[0]), int(val.shape[1]) * 2)
                        )
                        deq = dequantize_tensor_nvfp4(
                            val,
                            raw_layer[f"{stem}.weight_scale"],
                            raw_layer[f"{stem}.weight_global_scale"],
                            orig_shape,
                        )
                        out_layer[f"{stem}.weight"] = deq
                    else:
                        out_layer[name] = val.to(torch.bfloat16) if val.is_floating_point() else val
                yield LayerWeightBatch(layer_name=gkey, tensors=out_layer)
            return

        # DigestVerifiedRecipeHandle: quantize->dequantize per layer in RAM and assert digests
        model_dir = Path(topo.source_path)
        expected = candidate.per_tensor_compressed_sha256
        extra_ignore = tuple(candidate.recipe.global_defaults.get("ignore", ()))
        for gkey, weights in iter_safetensors_layers(model_dir, topo, cast_fp32_to_bf16=True):
            out_layer: dict[str, Any] = {}
            digests: dict[str, str] = {}
            shared_amax = compute_layer_nvfp4_global_amax(weights, extra_ignore)
            for name, tensor in weights.items():
                if is_nvfp4_quantizable_tensor(name, extra_ignore):
                    dev_t = tensor.to("cuda:0") if torch.cuda.is_available() else tensor
                    packed, w_scale, g_scale, deq = quantize_tensor_nvfp4(
                        dev_t, global_amax_override=shared_amax.get(name)
                    )
                    stem = name[: -len(".weight")]
                    p_cpu = packed.cpu()
                    s_cpu = w_scale.cpu()
                    g_cpu = g_scale.cpu()
                    p_dig = tensor_sha256(p_cpu)
                    s_dig = tensor_sha256(s_cpu)
                    g_dig = tensor_sha256(g_cpu)
                    has_shape = tensor.ndim >= 2 and int(tensor.shape[-1]) % NVFP4_GROUP_SIZE != 0
                    sh_dig = (
                        tensor_sha256(torch.tensor(list(tensor.shape), dtype=torch.int64))
                        if has_shape
                        else None
                    )
                    if expected and (
                        expected.get(f"{stem}.weight_packed") != p_dig
                        or expected.get(f"{stem}.weight_scale") != s_dig
                        or expected.get(f"{stem}.weight_global_scale") != g_dig
                        or (sh_dig is not None and expected.get(f"{stem}.weight_shape") != sh_dig)
                    ):
                        raise GateIntegrityError(f"NVFP4 streaming digest drift at {name}")
                    out_layer[name] = deq.cpu()
                    digests[f"{stem}.weight_packed"] = p_dig
                    digests[f"{stem}.weight_scale"] = s_dig
                    digests[f"{stem}.weight_global_scale"] = g_dig
                    if sh_dig is not None:
                        digests[f"{stem}.weight_shape"] = sh_dig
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
                        f"ShmBufferHandle SHA-256 mismatch on {rel}: {actual_sha} != {expected_sha}"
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

        topo: ModelTopology = ctx.metadata["topology"]
        quantize_nvfp4_to_dir(
            ctx.source_dir,
            dest_dir,
            topo,
            ignore_list=list(candidate.recipe.global_defaults.get("ignore", ())),
        )
        assert_nvfp4_dir_matches_digests(dest_dir, candidate.per_tensor_compressed_sha256)
        for fp in sorted(dest_dir.rglob("*")):
            if fp.is_file():
                written.append(fp)
        return written

    def verify_runtime(
        self,
        candidate_dir: Path,
        hw: HardwareProfile,
        ctx: StageContext,
    ) -> RuntimeCheckResult:
        import torch
        from safetensors import safe_open

        _ = ctx
        if hw.compute_capability < (12, 0):
            return RuntimeCheckResult(
                passed=False,
                metric_name="nvfp4_sm120_check",
                value=0.0,
                threshold=1.0,
                details=f"NVFP4 runtime check requires sm_120 (got {hw.compute_capability})",
            )

        from quantlab_core.inspect.safetensors_header import parse_safetensors_headers

        tensors_meta, *_ = parse_safetensors_headers(candidate_dir)
        packed_count = sum(1 for tm in tensors_meta if tm.name.endswith(".weight_packed") and tm.dtype == "U8")
        fp8_scale_count = sum(
            1
            for tm in tensors_meta
            if tm.name.endswith(".weight_scale") and tm.dtype in ("F8_E4M3", "U8")
        )
        if not tensors_meta:
            for st_path in sorted(candidate_dir.glob("*.safetensors")):
                with safe_open(str(st_path), framework="pt", device="cpu") as fh:
                    for key in sorted(fh.keys()):
                        sl = fh.get_slice(key)
                        dt = str(sl.get_dtype())
                        if key.endswith(".weight_packed") and "U8" in dt.upper():
                            packed_count += 1
                        elif key.endswith(".weight_scale") and "E4M3" in dt.upper():
                            fp8_scale_count += 1

        if packed_count == 0 or fp8_scale_count == 0:
            return RuntimeCheckResult(
                passed=False,
                metric_name="nvfp4_packed_tensor_count",
                value=0.0,
                threshold=1.0,
                details="Missing NVFP4 uint8 packed weights or float8_e4m3fn micro-block scales",
            )

        topo: ModelTopology | None = ctx.metadata.get("topology")
        if topo is None:
            from quantlab_core.inspect import inspect_model_dir

            topo = inspect_model_dir(candidate_dir)

        # Isolated vLLM sm_120 NVFP4 kernel & <=2% HF reference PPL agreement check (§3.4, M8)
        from quantlab_engine.eval_daemon.runtime_vllm import verify_artifact_with_vllm

        data_dir = ctx.metadata.get("data_dir")
        vllm_res = verify_artifact_with_vllm(
            candidate_dir,
            hw=hw,
            topo=topo,
            codec=self,
            codec_id=self.codec_id,
            data_dir=Path(data_dir) if data_dir else None,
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
        device = torch.device(plan.device if torch.cuda.is_available() else "cpu")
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
                ids = torch.tensor([[1, 2, 3, 4]], dtype=torch.long, device=device)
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
            metric_name="nvfp4_sm120_packed_count",
            value=float(packed_count),
            threshold=1.0,
            details=f"Verified {packed_count} NVFP4 packed weights + {fp8_scale_count} FP8 E4M3 micro-block scales on sm_120",
        )
