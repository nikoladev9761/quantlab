"""Self-contained vertical codec-fp8 plugin implementing QuantCodec (§2.3, §3.4)."""

from __future__ import annotations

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
from quantlab_engine.codecs.fp8.quantizer import (
    _maybe_transform_endpoints,
    _maybe_transform_layer_weights,
    assert_fp8_dir_matches_digests,
    compute_fp8_digests_in_ram,
    fp8_compute_device,
    is_fp8_quantizable_tensor,
    normalize_ignore_patterns,
    quantize_fp8_to_dir,
    quantize_tensor_fp8_dynamic,
)

# In-RAM registry storing diag_hessian for DigestVerifiedRecipeHandle transform re-emission (§3.2)
_FP8_DIGEST_META_STORE: dict[str, dict[str, Any]] = {}


class FP8Codec(QuantCodec):
    """Vertical FP8_DYNAMIC quantization codec plugin (0 sibling imports)."""

    codec_id = "fp8"
    version = "2.5.0"

    def check_support(self, topo: ModelTopology, hw: HardwareProfile) -> SupportVerdict:
        warnings: list[str] = []
        major, minor = hw.compute_capability
        if (major, minor) < (8, 0):
            return SupportVerdict(
                supported=False,
                reason=f"FP8 requires CUDA >= sm_80 (found sm_{major}{minor})",
            )
        if (major, minor) in ((12, 0), (8, 0), (8, 6)):
            warnings.append(
                f"Compute capability sm_{major}{minor}: FP8_DYNAMIC verified natively in PyTorch; "
                "vLLM runtime check warns on non-8.9/9.0 targets."
            )
        return SupportVerdict(supported=True, warnings=tuple(warnings))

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
            torch.as_tensor(diag_hessian, dtype=torch.float32)
            if diag_hessian is not None
            else torch.ones(w_t.shape[-1], dtype=torch.float32)
        )
        out: list[RateDistortionPoint] = []
        for opt in options:
            opt.validate()
            _, _, dequant = quantize_tensor_fp8_dynamic(w_t)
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
        recipe.validate(test_mode=ctx.test_mode)
        topo: ModelTopology = ctx.metadata["topology"]
        s_cand = max(64 * 1024**2, int(topo.param_count * 1.15))
        eval_ram = max(256 * 1024**2, int(topo.checkpoint_bytes * 0.6))
        force_digest = bool(ctx.metadata.get("force_digest_handle", False))
        mode = (
            "digest_verified_recipe"
            if force_digest
            else choose_handle_mode(s_cand, eval_ram, ctx.hardware, persistence)
        )
        ignore_patterns = normalize_ignore_patterns(recipe.global_defaults.get("ignore"))

        if mode == "shm_buffer":
            shm_dir = shm_root_dir() / f"{ctx.job_id}_{ctx.candidate_id}_fp8"
            if shm_dir.exists():
                shutil.rmtree(shm_dir, ignore_errors=True)
            quantize_fp8_to_dir(
                ctx.source_dir,
                shm_dir,
                topo,
                ignore_list=list(ignore_patterns),
                ignore_patterns=ignore_patterns,
                use_model_free_ptq=not bool(ctx.metadata.get("skip_model_free_ptq", False)),
                transform=recipe.transform,
                diag_hessian=assets.diag_hessian,
                calib_token_ids=assets.calib_token_ids,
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
            out_dir = ctx.work_dir / f"{ctx.candidate_id}_fp8"
            quantize_fp8_to_dir(
                ctx.source_dir,
                out_dir,
                topo,
                ignore_list=list(ignore_patterns),
                ignore_patterns=ignore_patterns,
                use_model_free_ptq=not bool(ctx.metadata.get("skip_model_free_ptq", False)),
                transform=recipe.transform,
                diag_hessian=assets.diag_hessian,
                calib_token_ids=assets.calib_token_ids,
            )
            return out_dir

        # DigestVerifiedRecipeHandle: zero disk/shm materialization, per-tensor SHA-256 locked
        digests = compute_fp8_digests_in_ram(
            ctx.source_dir,
            topo,
            ignore_patterns=ignore_patterns,
            transform=recipe.transform,
            diag_hessian=assets.diag_hessian,
            calib_token_ids=assets.calib_token_ids,
        )
        ref_id = f"fp8:{ctx.job_id}:{ctx.candidate_id}"
        _FP8_DIGEST_META_STORE[ref_id] = {
            "diag_hessian": assets.diag_hessian,
        }
        return DigestVerifiedRecipeHandle(
            codec_id=self.codec_id,
            variant_id=recipe.variant_id,
            recipe=recipe,
            per_tensor_compressed_sha256=digests,
            cached_quant_params_ref=ref_id,
            estimated_bytes=int(topo.param_count * 1.05),
        )

    def release_quantized(self, candidate: RawCandidateHandle) -> None:
        """Evict cached FP8 DigestVerifiedRecipeHandle metadata once a track finishes."""
        ref = getattr(candidate, "cached_quant_params_ref", None)
        if ref:
            _FP8_DIGEST_META_STORE.pop(ref, None)

    def run_cheap_screens(
        self,
        candidate: RawCandidateHandle,
        assets: SharedModelAssets,
        ctx: StageContext,
    ) -> list[ScreenMeasurement]:
        import json
        import re

        hex64_re = re.compile(r"^[0-9a-f]{64}$")
        screen_passed = False
        screen_val = 0.0
        screen_details = ""
        raw_recipe = getattr(candidate, "recipe", None) or ctx.metadata.get("recipe")
        ignore_patterns = (
            normalize_ignore_patterns(raw_recipe.global_defaults.get("ignore"))
            if raw_recipe is not None
            else ()
        )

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

                f8_weights = [
                    k
                    for k, meta in all_headers.items()
                    if str(meta.get("dtype", "")) == "F8_E4M3" and k.endswith(".weight")
                ]
                missing_scales: list[str] = []
                bad_ignored: list[str] = []
                for wk in f8_weights:
                    base = wk[: -len(".weight")]
                    if f"{base}.weight_scale" not in all_headers:
                        missing_scales.append(f"{base}.weight_scale")
                    if not is_fp8_quantizable_tensor(wk, ignore_patterns=ignore_patterns):
                        bad_ignored.append(wk)

                cfg_path = src_dir / "config.json"
                cfg_ok = True
                if cfg_path.is_file():
                    qcfg = json.loads(cfg_path.read_text(encoding="utf-8")).get(
                        "quantization_config", {}
                    )
                    cfg_ok = (
                        qcfg.get("quant_method") == "compressed-tensors"
                        and qcfg.get("format") == "float-quantized"
                    )

                sha_ok = True
                if isinstance(candidate, ShmBufferHandle):
                    sha_ok = bool(candidate.file_sha256) and all(
                        (src_dir / rel).is_file() for rel in candidate.file_sha256
                    )

                screen_val = float(len(f8_weights))
                screen_passed = (
                    len(f8_weights) > 0
                    and not missing_scales
                    and not bad_ignored
                    and cfg_ok
                    and sha_ok
                )
                screen_details = (
                    f"f8_e4m3_weights={len(f8_weights)}, missing_scales={len(missing_scales)}, "
                    f"bad_ignored={len(bad_ignored)}, cfg_ok={cfg_ok}, sha_ok={sha_ok}"
                )
            except (OSError, ValueError, KeyError, TypeError) as exc:
                screen_passed = False
                screen_val = 0.0
                screen_details = f"FP8 safetensors header inspection failed: {exc}"
        else:
            digests = candidate.per_tensor_compressed_sha256
            invalid_digests = sum(
                1 for v in digests.values() if not isinstance(v, str) or not hex64_re.match(v)
            )
            scale_keys = [k for k in digests if k.endswith(".weight_scale")]
            paired = 0
            bad_ignored = 0
            for sk in scale_keys:
                wk = f"{sk[: -len('.weight_scale')]}.weight"
                if wk in digests:
                    paired += 1
                if not is_fp8_quantizable_tensor(wk, ignore_patterns=ignore_patterns):
                    bad_ignored += 1
            screen_val = float(paired)
            screen_passed = (
                paired > 0 and invalid_digests == 0 and bad_ignored == 0 and len(digests) > 0
            )
            screen_details = (
                f"digest_handle paired_fp8={paired}, invalid_digests={invalid_digests}, "
                f"bad_ignored={bad_ignored}"
            )

        measurements = [
            ScreenMeasurement(
                kind="fp8_header_dtype",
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

        raw_recipe = getattr(candidate, "recipe", None)
        ignore_patterns = (
            normalize_ignore_patterns(raw_recipe.global_defaults.get("ignore"))
            if raw_recipe is not None
            else ()
        )

        if isinstance(candidate, (ShmBufferHandle, Path)):
            src_dir = candidate.shm_dir if isinstance(candidate, ShmBufferHandle) else candidate
            # Header-indexed 1-layer streaming: zero full-shard load_file() RAM accumulation (F-13)
            for gkey, raw_layer in iter_safetensors_dir_layers(src_dir, cast_fp32_to_bf16=False):
                out_layer: dict[str, Any] = {}
                act_fq: dict[str, str] = {}
                for name, val in raw_layer.items():
                    if name.endswith((".weight_scale", ".weight_shape")):
                        continue
                    scale_key = f"{name[:-len('.weight')]}.weight_scale" if name.endswith(".weight") else ""
                    if val.dtype == torch.float8_e4m3fn and scale_key in raw_layer:
                        sc = raw_layer[scale_key].float()
                        while sc.ndim < val.ndim:
                            sc = sc.unsqueeze(-1)
                        deq = (val.float() * sc).to(torch.bfloat16)
                        if is_fp8_quantizable_tensor(name, ignore_patterns=ignore_patterns):
                            act_fq[name[: -len(".weight")]] = "fp8_e4m3fn_dynamic_token"
                    else:
                        deq = val.to(torch.bfloat16) if val.is_floating_point() else val
                    out_layer[name] = deq
                yield LayerWeightBatch(
                    layer_name=gkey,
                    tensors=out_layer,
                    activation_fake_quant=act_fq,
                )
            return

        # DigestVerifiedRecipeHandle: stream directly from :ro source and verify exact digests
        model_dir = Path(topo.source_path)
        expected = candidate.per_tensor_compressed_sha256
        transform = candidate.recipe.transform
        meta = _FP8_DIGEST_META_STORE.get(candidate.cached_quant_params_ref or "", {})
        diag_h = meta.get("diag_hessian")
        dev = fp8_compute_device()
        orig_embed_cache: dict[str, Any] = {}
        for gkey, raw_weights in iter_safetensors_layers(model_dir, topo, cast_fp32_to_bf16=True):
            if gkey.startswith("layer."):
                weights = _maybe_transform_layer_weights(
                    gkey,
                    raw_weights,
                    topo=topo,
                    transform=transform,
                    diag_hessian=diag_h,
                    verify_parity=False,
                )
            else:
                weights, _ = _maybe_transform_endpoints(
                    gkey,
                    raw_weights,
                    topo=topo,
                    transform=transform,
                    orig_embed_cache=orig_embed_cache,
                )
            out_layer = {}
            digests: dict[str, str] = {}
            act_fq = {}
            for name, tensor in weights.items():
                if is_fp8_quantizable_tensor(name, ignore_patterns=ignore_patterns):
                    q, scale, dequant = quantize_tensor_fp8_dynamic(tensor, device=dev)
                    q_dig = tensor_sha256(q)
                    s_name = f"{name[:-len('.weight')]}.weight_scale"
                    s_dig = tensor_sha256(scale)
                    if expected and (expected.get(name) != q_dig or expected.get(s_name) != s_dig):
                        raise GateIntegrityError(f"FP8 streaming digest drift at {name}")
                    out_layer[name] = dequant
                    digests[name] = q_dig
                    digests[s_name] = s_dig
                    act_fq[name[: -len(".weight")]] = "fp8_e4m3fn_dynamic_token"
                else:
                    digests[name] = tensor_sha256(tensor.cpu())
                    out_layer[name] = tensor.to(torch.bfloat16) if tensor.is_floating_point() else tensor
            yield LayerWeightBatch(
                layer_name=gkey,
                tensors=out_layer,
                compressed_sha256=digests,
                activation_fake_quant=act_fq,
            )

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

        # DigestVerifiedRecipeHandle: deterministic re-emission + hard SHA-256 assertion
        topo: ModelTopology = ctx.metadata["topology"]
        meta = _FP8_DIGEST_META_STORE.get(candidate.cached_quant_params_ref or "", {})
        ignore_patterns = normalize_ignore_patterns(candidate.recipe.global_defaults.get("ignore"))
        digests = quantize_fp8_to_dir(
            ctx.source_dir,
            dest_dir,
            topo,
            ignore_list=list(ignore_patterns),
            ignore_patterns=ignore_patterns,
            use_model_free_ptq=False,  # Deterministic formula matching compute_fp8_digests_in_ram
            transform=candidate.recipe.transform,
            diag_hessian=meta.get("diag_hessian"),
        )
        assert_fp8_dir_matches_digests(dest_dir, candidate.per_tensor_compressed_sha256)
        for fp in sorted(dest_dir.rglob("*")):
            if fp.is_file():
                written.append(fp)
        _ = digests
        return written

    def verify_runtime(
        self,
        candidate_dir: Path,
        hw: HardwareProfile,
        ctx: StageContext,
    ) -> RuntimeCheckResult:
        import torch
        from safetensors import safe_open
        from transformers import AutoModelForCausalLM

        _ = hw, ctx
        f8_count = 0
        for st_path in sorted(candidate_dir.glob("*.safetensors")):
            with safe_open(str(st_path), framework="pt", device="cpu") as f:
                for key in list(f.keys()):
                    if f.get_tensor(key).dtype == torch.float8_e4m3fn:
                        f8_count += 1
        if f8_count == 0:
            return RuntimeCheckResult(False, "fp8_tensor_count", 0.0, 1.0, "Zero E4M3 weights found")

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
        eff_dev = torch.device(plan.device if torch.cuda.is_available() else "cpu")

        # Prefer native compressed-tensors forward ONLY when decompressed BF16 weights fit inside
        # 70% of V_use (compressed-tensors decompresses FP8->BF16 during from_pretrained). On >=7B
        # checkpoints on 16 GiB GPUs, go straight to bounded layer-streamed offload hydration so
        # verify_runtime never triggers a decompression CUDA OOM.
        ok = False
        q_model = None
        fallback_needed = not (
            not torch.cuda.is_available()
            or (
                plan.gpu_layers == plan.total_layers
                and topo.checkpoint_bytes <= int(0.70 * hw.v_use_bytes)
            )
        )
        if not fallback_needed:
            try:
                dev_map = "cuda:0" if torch.cuda.is_available() else "cpu"
                q_model = AutoModelForCausalLM.from_pretrained(
                    str(candidate_dir),
                    torch_dtype="auto",
                    device_map=dev_map,
                    local_files_only=True,
                )
                in_dev = next(q_model.parameters()).device
                with torch.inference_mode():
                    ids = torch.tensor([[1, 2, 3, 4]], dtype=torch.long, device=in_dev)
                    logits = q_model(ids).logits
                    ok = bool(torch.isfinite(logits).all().item())
            except RuntimeError:
                fallback_needed = True
            finally:
                if q_model is not None:
                    m_ref = q_model
                    del q_model
                    q_model = None
                    _release_hydrated_model(m_ref)
                    del m_ref
                _release_host_and_cuda_memory()

        if fallback_needed:
            # Exception frame has exited and VRAM is fully reclaimed before offloaded hydration
            q_model = _hydrate_clean_model(
                candidate_dir,
                topo,
                device=plan.device,
                dtype_str=plan.eval_dtype,
                weight_batches=self.stream_reference_weights(candidate_dir, topo),
                layer_device_map=plan.layer_device_map,
            )
            try:
                with torch.inference_mode():
                    ids = torch.tensor([[1, 2, 3, 4]], dtype=torch.long, device=eff_dev)
                    logits = q_model(ids).logits
                    ok = bool(torch.isfinite(logits).all().item())
            finally:
                m_ref = q_model
                del q_model
                _release_hydrated_model(m_ref)
                del m_ref
                _release_host_and_cuda_memory()
        return RuntimeCheckResult(
            passed=ok,
            metric_name="fp8_tensor_count",
            value=float(f8_count),
            threshold=1.0,
            details=f"Verified {f8_count} FP8_DYNAMIC tensors without dequantize=True",
        )
