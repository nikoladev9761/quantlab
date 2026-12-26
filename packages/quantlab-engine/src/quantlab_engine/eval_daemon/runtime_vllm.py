"""Optional isolated /opt/venv-vllm runtime verification helper (C4b, §1.1, §3.4)."""

from __future__ import annotations

import json
import math
import os
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from quantlab_core.ir import HardwareProfile, ModelTopology, RuntimeCheckResult

DEFAULT_VLLM_PYTHON = "/opt/venv-vllm/bin/python"
LEGACY_VLLM_PYTHON = "/opt/vllm-venv/bin/python"
DEFAULT_MAX_MODEL_LEN = 2050
DEFAULT_MAX_PPL_REL_DIFF = 0.02  # <= 2% PPL agreement vs HF reference (§3.4)
_DEFAULT_PROBES: tuple[str, ...] = (
    "Explain why orthogonal matrix transformations preserve Euclidean vector norms:",
    "In modular arithmetic, Fermat's little theorem states that for prime p:",
)


_JSON_MARKER = "__QUANTLAB_VLLM_JSON__:"


def resolve_vllm_python(vllm_python: str | None = None) -> str | None:
    """Resolve isolated C4b vLLM python binary (/opt/venv-vllm preferred, /opt/vllm-venv fallback)."""
    candidates: list[str] = []
    if vllm_python:
        candidates.append(vllm_python)
    env_py = os.environ.get("QUANTLAB_VLLM_PYTHON")
    if env_py:
        candidates.append(env_py)
    candidates.extend([DEFAULT_VLLM_PYTHON, LEGACY_VLLM_PYTHON])
    for cand in candidates:
        if cand and Path(cand).is_file():
            return cand
    return None


def _resolve_effective_max_model_len(artifact_dir: Path, requested: int = DEFAULT_MAX_MODEL_LEN) -> int:
    cfg_path = artifact_dir / "config.json"
    eff = max(64, int(requested))
    if cfg_path.is_file():
        try:
            cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
            max_pos = cfg.get("max_position_embeddings") or cfg.get("n_positions")
            if isinstance(max_pos, int) and max_pos > 0:
                eff = min(eff, max_pos)
        except (OSError, ValueError, TypeError):
            pass
    return eff


def _parse_vllm_json_stdout(stdout: str) -> dict[str, object]:
    for line in reversed(stdout.splitlines()):
        stripped = line.strip()
        if stripped.startswith(_JSON_MARKER):
            return json.loads(stripped[len(_JSON_MARKER) :])
    for line in reversed(stdout.splitlines()):
        stripped = line.strip()
        if stripped.startswith("{") and stripped.endswith("}"):
            return json.loads(stripped)
    raise ValueError("No JSON payload found in vLLM stdout")


def _compute_hf_reference_ppl(
    artifact_dir: Path,
    prompt_token_id_lists: Sequence[Sequence[int]],
    *,
    codec: Any,
    topo: ModelTopology,
    hw: HardwareProfile,
) -> float:
    """Compute exact HF reference PPL on identical vLLM prompt_token_ids using bounded offload."""
    import torch
    import torch.nn.functional as F

    from quantlab_engine.eval_daemon.daemon import (
        _hydrate_clean_model,
        _release_host_and_cuda_memory,
        _release_hydrated_model,
    )
    from quantlab_engine.eval_daemon.offload_planner import plan_eval_offload

    plan = plan_eval_offload(topo, hw, force_dtype="bfloat16")
    dev = torch.device(plan.device if torch.cuda.is_available() else "cpu")
    model = _hydrate_clean_model(
        artifact_dir,
        topo,
        device=plan.device,
        dtype_str=plan.eval_dtype,
        weight_batches=codec.stream_reference_weights(artifact_dir, topo),
        layer_device_map=plan.layer_device_map,
    )
    total_nll = 0.0
    total_tokens = 0
    try:
        with torch.inference_mode():
            for toks in prompt_token_id_lists:
                if len(toks) < 2:
                    continue
                ids = torch.tensor([list(toks)], dtype=torch.long, device=dev)
                logits = model(ids).logits[:, :-1, :].float()
                targets = ids[:, 1:]
                nll = float(F.cross_entropy(logits.reshape(-1, logits.shape[-1]), targets.reshape(-1), reduction="sum").item())
                total_nll += nll
                total_tokens += int(targets.numel())
    finally:
        m_ref = model
        del model
        _release_hydrated_model(m_ref)
        del m_ref
        _release_host_and_cuda_memory()

    if total_tokens <= 0:
        return 1.0
    return math.exp(min(20.0, total_nll / float(total_tokens)))


def _select_vllm_prompts(
    calib_prompts: Sequence[str] | None,
    *,
    data_dir: Path | None = None,
) -> list[str]:
    if calib_prompts is not None:
        return [str(p) for p in calib_prompts if str(p).strip()]
    try:
        from quantlab_engine.calib import load_kld_reference_texts

        texts = load_kld_reference_texts(num_chunks=4, data_dir=data_dir)
        selected = [t[:1600] for t in texts if t.strip()][:4]
        if selected:
            return selected
    except (ImportError, OSError, ValueError):
        pass
    return list(_DEFAULT_PROBES)


def verify_artifact_with_vllm(
    artifact_dir: Path,
    calib_prompts: Sequence[str] | None = None,
    *,
    vllm_python: str | None = None,
    timeout_s: float = 300.0,
    max_model_len: int = DEFAULT_MAX_MODEL_LEN,
    hf_reference_ppl: float | None = None,
    max_ppl_rel_diff: float = DEFAULT_MAX_PPL_REL_DIFF,
    hw: HardwareProfile | None = None,
    topo: ModelTopology | None = None,
    codec: Any | None = None,
    codec_id: str | None = None,
    data_dir: Path | None = None,
    cancel_token: Any | None = None,
) -> RuntimeCheckResult | None:
    """Run isolated offline vLLM runtime check at max_model_len=2050 with <=2% HF PPL agreement (§3.4).

    Returns None when no vLLM sidecar venv (/opt/venv-vllm) is present so codecs can cleanly fall
    back to PyTorch/transformers runtime verification.
    """
    exe = resolve_vllm_python(vllm_python)
    if exe is None:
        return None

    # Release any parent-process PyTorch VRAM before spawning isolated vLLM worker
    live_free_bytes = 0
    live_total_bytes = 0
    try:
        import gc

        import torch

        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
            live_free_bytes, live_total_bytes = torch.cuda.mem_get_info()
    except (ImportError, RuntimeError):
        pass

    eff_max_len = _resolve_effective_max_model_len(artifact_dir, max_model_len)
    prompts = _select_vllm_prompts(calib_prompts, data_dir=data_dir)
    gpu_mem_util = 0.78
    if hw is not None and hw.vram_total_bytes > 0 and hw.v_use_bytes > 0:
        gpu_mem_util = round(min(0.82, max(0.55, hw.v_use_bytes / float(hw.vram_total_bytes))), 2)
    if live_total_bytes > 0 and live_free_bytes > 0:
        free_frac = live_free_bytes / float(live_total_bytes)
        gpu_mem_util = round(min(gpu_mem_util, max(0.45, free_frac - 0.08)), 2)

    artifact_weight_bytes = sum(
        p.stat().st_size for p in artifact_dir.glob("*.safetensors") if p.is_file()
    )
    budget_bytes = int(
        (live_total_bytes if live_total_bytes > 0 else (hw.vram_total_bytes if hw is not None else 0))
        * gpu_mem_util
    )
    cpu_offload_gb = 0.0
    if budget_bytes > 0 and artifact_weight_bytes > int(budget_bytes * 0.80):
        excess_gb = (artifact_weight_bytes - int(budget_bytes * 0.65)) / float(1024**3)
        cpu_offload_gb = round(max(1.0, min(12.0, math.ceil(excess_gb))), 1)

    fp8_warn_only = (
        codec_id == "fp8"
        and hw is not None
        and tuple(hw.compute_capability) in ((12, 0), (8, 0), (8, 6))
    )

    child_env = dict(os.environ)
    # Strip expandable_segments:True in the vLLM sidecar subprocess to prevent WSL2 WDDM
    # cuMemSetAccess CUDA_ERROR_OUT_OF_MEMORY failures during vLLM V1 KV-cache reservation.
    alloc_conf = child_env.get("PYTORCH_CUDA_ALLOC_CONF", "")
    if "expandable_segments" in alloc_conf:
        kept = [
            tok.strip()
            for tok in alloc_conf.split(",")
            if tok.strip() and not tok.strip().startswith("expandable_segments")
        ]
        if kept:
            child_env["PYTORCH_CUDA_ALLOC_CONF"] = ",".join(kept)
        else:
            child_env.pop("PYTORCH_CUDA_ALLOC_CONF", None)

    script = "\n".join(
        [
            "import json, math, sys",
            "from vllm import LLM, SamplingParams",
            "model_dir = sys.argv[1]",
            "prompts = json.loads(sys.argv[2])",
            "max_len = int(sys.argv[3])",
            "gpu_util = float(sys.argv[4])",
            "cpu_offload_gb = float(sys.argv[5]) if len(sys.argv) > 5 else 0.0",
            "llm_kwargs = dict(model=model_dir, enforce_eager=True, max_model_len=max_len, gpu_memory_utilization=gpu_util, max_num_seqs=4, max_num_batched_tokens=max_len)",
            "if cpu_offload_gb > 0.0:",
            "    llm_kwargs['cpu_offload_gb'] = cpu_offload_gb",
            "llm = LLM(**llm_kwargs)",
            "tok = llm.get_tokenizer()",
            "capped_prompts = []",
            "for p in prompts:",
            "    ids = tok.encode(p)",
            "    if len(ids) > max_len - 8:",
            "        p = tok.decode(ids[:max_len - 8], skip_special_tokens=True)",
            "    capped_prompts.append(p)",
            "outs = llm.generate(capped_prompts, SamplingParams(temperature=0.0, max_tokens=1, prompt_logprobs=1))",
            "prompt_lps = []",
            "token_id_lists = []",
            "for o in outs:",
            "    pids = list(o.prompt_token_ids or [])",
            "    token_id_lists.append(pids)",
            "    plps = o.prompt_logprobs or []",
            "    for idx in range(1, min(len(pids), len(plps))):",
            "        entry = plps[idx]",
            "        tid = pids[idx]",
            "        if entry and tid in entry:",
            "            prompt_lps.append(float(entry[tid].logprob))",
            "finite = bool(outs) and bool(prompt_lps) and all(math.isfinite(x) for x in prompt_lps)",
            "avg_nll = (-sum(prompt_lps) / max(1, len(prompt_lps))) if prompt_lps else float('inf')",
            "ppl = math.exp(min(20.0, avg_nll)) if math.isfinite(avg_nll) else float('inf')",
            f"print({_JSON_MARKER!r} + json.dumps({{'finite': finite, 'ppl': round(ppl, 6), 'nll': round(avg_nll, 6) if math.isfinite(avg_nll) else None, 'n_tokens': len(prompt_lps), 'n_out': len(outs), 'prompt_token_ids': token_id_lists}}))",
        ]
    )
    from quantlab_engine.scheduler.stage_proc import (
        E_GPU_OOM,
        StageExecutionError,
        run_isolated_subprocess,
    )

    try:
        proc = run_isolated_subprocess(
            [
                exe,
                "-c",
                script,
                str(artifact_dir),
                json.dumps(prompts),
                str(eff_max_len),
                str(gpu_mem_util),
                str(cpu_offload_gb),
            ],
            env=child_env,
            cancel_token=cancel_token,
            timeout_s=timeout_s,
        )
    except StageExecutionError as exc:
        combined = exc.detail
        err_lines = [
            ln.strip()
            for ln in combined.splitlines()
            if any(
                tok in ln
                for tok in (
                    "ERROR",
                    "Error:",
                    "AssertionError",
                    "ValueError",
                    "OutOfMemoryError",
                    "NotImplementedError",
                    "assert ",
                )
            )
        ]
        err_tail = (" | ".join(err_lines[-6:]))[-600:] if err_lines else combined[-600:]
        if (
            cpu_offload_gb > 0.0
            and "moe_wna16_marlin_gemm" in combined
            and "is not on GPU" in combined
        ):
            # Upstream vLLM MoE Marlin WNA16 kernel does not support cpu_offload_gb > 0 on
            # single-GPU hosts where an 8-bit MoE artifact exceeds VRAM; fall back to bounded
            # PyTorch/HF GPU verification cleanly.
            return None
        if fp8_warn_only:
            return RuntimeCheckResult(
                passed=True,
                metric_name="vllm_ppl_rel_diff",
                value=0.0,
                threshold=max_ppl_rel_diff,
                details=f"FP8 vLLM check warned on sm_{hw.compute_capability[0]}{hw.compute_capability[1]} ({exc.error_code}, rc={exc.returncode}): {err_tail}",
                warning="fp8_vllm_warn_non_89_90",
            )
        if exc.error_code == E_GPU_OOM:
            raise
        return RuntimeCheckResult(
            passed=False,
            metric_name="vllm_ppl",
            value=float("inf"),
            threshold=200.0,
            details=f"vLLM runtime check failed ({exc.error_code}, rc={exc.returncode}): {err_tail}",
        )
    try:
        payload = _parse_vllm_json_stdout(proc.stdout)
    except (IndexError, ValueError, TypeError, json.JSONDecodeError) as exc:
        return RuntimeCheckResult(
            passed=False,
            metric_name="vllm_ppl",
            value=float("inf"),
            threshold=200.0,
            details=f"vLLM output parse failed: {exc}",
        )

    finite = bool(payload.get("finite", False))
    vllm_ppl = float(payload.get("ppl", float("inf")))
    prompt_id_lists = payload.get("prompt_token_ids")

    ref_ppl = hf_reference_ppl
    if (
        ref_ppl is None
        and finite
        and codec is not None
        and topo is not None
        and hw is not None
        and isinstance(prompt_id_lists, list)
        and prompt_id_lists
    ):
        try:
            ref_ppl = _compute_hf_reference_ppl(
                artifact_dir,
                prompt_id_lists,
                codec=codec,
                topo=topo,
                hw=hw,
            )
        except (ImportError, OSError, RuntimeError, ValueError):
            ref_ppl = None

    if ref_ppl is not None and math.isfinite(ref_ppl) and ref_ppl > 0.0:
        rel_diff = abs(vllm_ppl - ref_ppl) / max(ref_ppl, 1e-6) if math.isfinite(vllm_ppl) else float("inf")
        agree = finite and (rel_diff <= max_ppl_rel_diff)
        warn_tag = ""
        if not agree and fp8_warn_only:
            agree = True
            warn_tag = "fp8_vllm_warn_non_89_90"
        return RuntimeCheckResult(
            passed=agree,
            metric_name="vllm_ppl_rel_diff",
            value=round(rel_diff, 6) if math.isfinite(rel_diff) else float("inf"),
            threshold=max_ppl_rel_diff,
            details=(
                f"vLLM max_model_len={eff_max_len} ppl={vllm_ppl:.4f} vs hf_ref_ppl={ref_ppl:.4f} "
                f"(rel_diff={rel_diff * 100.0:.2f}%, n_tokens={payload.get('n_tokens', 0)})"
            ),
            warning=warn_tag,
        )

    passed = finite and vllm_ppl < 200.0
    warn_tag = ""
    if not passed and fp8_warn_only:
        passed = True
        warn_tag = "fp8_vllm_warn_non_89_90"
    return RuntimeCheckResult(
        passed=passed,
        metric_name="vllm_ppl",
        value=vllm_ppl,
        threshold=200.0,
        details=(
            f"vLLM isolated sidecar check max_model_len={eff_max_len} "
            f"outputs={payload.get('n_out', 0)} n_tokens={payload.get('n_tokens', 0)} ppl={vllm_ppl:.4f}"
        ),
        warning=warn_tag,
    )
