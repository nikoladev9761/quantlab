"""GGUF wiki.test.raw per-token ΔNLL & llama-bench runtime verification (§3.4)."""

from __future__ import annotations

import json
import math
import os
import re
import shutil
from pathlib import Path
from typing import Any

from quantlab_core.ir import HardwareProfile, ModelTopology, RuntimeCheckResult

_PPL_RE = re.compile(r"Final estimate:\s*PPL\s*=\s*([0-9]+(?:\.[0-9]+)?)", re.IGNORECASE)
DEFAULT_MAX_DELTA_NLL = 0.25


def compute_gguf_ngl_cap(topo: ModelTopology, hw: HardwareProfile, gguf_bytes: int) -> int:
    """Compute explicit -ngl cap keeping llama.cpp VRAM allocation within V_use (§6.1)."""
    n_layers = max(1, topo.arch.num_hidden_layers)
    v_use = max(256 * 1024**2, int(hw.v_use_bytes * 0.80))
    if gguf_bytes <= v_use:
        return n_layers + 1
    per_layer = max(1, gguf_bytes // n_layers)
    return max(0, min(n_layers, v_use // per_layer))


def _resolve_llama_binary(name: str) -> Path | None:
    llama_dir = Path(os.environ.get("QUANTLAB_LLAMA_DIR", "/opt/llama.cpp"))
    found = shutil.which(name)
    if found and Path(found).is_file():
        return Path(found)
    for rel in (llama_dir / "bin" / name, llama_dir / name):
        if rel.is_file():
            return rel
    return None


def load_gguf_probe_text(
    *,
    data_dir: Path | None = None,
    min_chars: int = 12_000,
) -> str:
    """Load real wiki.test.raw text for llama-perplexity per-token ΔNLL screening (§3.4)."""
    from quantlab_engine.calib import load_kld_reference_texts

    texts = load_kld_reference_texts(num_chunks=8, data_dir=data_dir)
    parts: list[str] = []
    total = 0
    for t in texts:
        cleaned = t.strip()
        if not cleaned:
            continue
        parts.append(cleaned)
        total += len(cleaned)
        if total >= min_chars:
            break
    if not parts:
        raise ValueError("Unable to load wiki.test.raw texts for GGUF runtime verification")
    return "\n\n".join(parts)


def run_llama_bench(
    gguf_path: Path,
    hw: HardwareProfile,
    topo: ModelTopology,
    *,
    n_prompt: int = 128,
    n_gen: int = 32,
    repetitions: int = 1,
    timeout_s: int = 120,
    cancel_token: Any | None = None,
) -> dict[str, Any]:
    """Run llama-bench speed check with V_use-bounded -ngl and parse pp/tg throughput."""
    from quantlab_engine.scheduler.stage_proc import StageExecutionError, run_isolated_subprocess

    bench_bin = _resolve_llama_binary("llama-bench")
    if bench_bin is None:
        return {"available": False, "passed": True, "pp_tps": None, "tg_tps": None, "details": "llama-bench absent"}

    ngl = compute_gguf_ngl_cap(topo, hw, gguf_path.stat().st_size)
    cmd = [
        str(bench_bin),
        "-m",
        str(gguf_path),
        "-p",
        str(n_prompt),
        "-n",
        str(n_gen),
        "-r",
        str(repetitions),
        "-ngl",
        str(ngl),
        "-o",
        "json",
    ]
    try:
        proc = run_isolated_subprocess(cmd, cancel_token=cancel_token, timeout_s=float(timeout_s))
    except StageExecutionError as exc:
        return {
            "available": True,
            "passed": False,
            "pp_tps": None,
            "tg_tps": None,
            "details": f"llama-bench failed ({exc.error_code}, rc={exc.returncode}): {exc.detail[-240:]}",
        }
    pp_tps: float | None = None
    tg_tps: float | None = None
    try:
        rows = json.loads(proc.stdout)
        if isinstance(rows, list):
            for row in rows:
                if not isinstance(row, dict):
                    continue
                avg_ts = float(row.get("avg_ts", 0.0))
                if int(row.get("n_prompt", 0)) > 0 and int(row.get("n_gen", 0)) == 0:
                    pp_tps = avg_ts
                elif int(row.get("n_gen", 0)) > 0 and int(row.get("n_prompt", 0)) == 0:
                    tg_tps = avg_ts
    except (ValueError, TypeError, json.JSONDecodeError) as exc:
        return {
            "available": True,
            "passed": False,
            "pp_tps": None,
            "tg_tps": None,
            "details": f"llama-bench JSON parse error: {exc}",
        }
    ok = (tg_tps is not None and math.isfinite(tg_tps) and tg_tps > 0.0) or (
        pp_tps is not None and math.isfinite(pp_tps) and pp_tps > 0.0
    )
    return {
        "available": True,
        "passed": ok,
        "pp_tps": round(pp_tps, 2) if pp_tps is not None else None,
        "tg_tps": round(tg_tps, 2) if tg_tps is not None else None,
        "details": f"pp{n_prompt}={pp_tps:.1f} tok/s, tg{n_gen}={tg_tps:.1f} tok/s"
        if (pp_tps is not None and tg_tps is not None)
        else f"pp={pp_tps}, tg={tg_tps}",
    }


def run_llama_perplexity(
    gguf_path: Path,
    prompt_text: str | None,
    hw: HardwareProfile,
    topo: ModelTopology,
    *,
    ctx_size: int = 512,
    chunks: int = 4,
    timeout_s: int = 240,
    data_dir: Path | None = None,
    reference_nll: float | None = None,
    max_delta_nll: float = DEFAULT_MAX_DELTA_NLL,
    run_bench: bool = True,
    cancel_token: Any | None = None,
) -> RuntimeCheckResult:
    """Run llama.cpp llama-perplexity (fail-closed) on wiki.test.raw + ΔNLL + llama-bench (§3.4)."""
    from quantlab_engine.scheduler.stage_proc import (
        E_GPU_OOM,
        StageExecutionError,
        run_isolated_subprocess,
    )

    ppl_bin = _resolve_llama_binary("llama-perplexity")
    if ppl_bin is None:
        return RuntimeCheckResult(
            passed=False,
            metric_name="llama_perplexity_missing",
            value=float("inf"),
            threshold=max_delta_nll,
            details="Fail-closed: llama-perplexity binary not found in PATH or QUANTLAB_LLAMA_DIR",
        )

    eff_text = prompt_text if (prompt_text and prompt_text.strip()) else load_gguf_probe_text(data_dir=data_dir)
    tmp_prompt = gguf_path.parent / ".ppl_probe.txt"
    tmp_prompt.write_text(eff_text, encoding="utf-8")
    try:
        ngl = compute_gguf_ngl_cap(topo, hw, gguf_path.stat().st_size)
        cmd = [
            str(ppl_bin),
            "-m",
            str(gguf_path),
            "-f",
            str(tmp_prompt),
            "-c",
            str(ctx_size),
            "--chunks",
            str(chunks),
            "-ngl",
            str(ngl),
        ]
        try:
            proc = run_isolated_subprocess(cmd, cancel_token=cancel_token, timeout_s=float(timeout_s))
        except StageExecutionError as exc:
            if exc.error_code == E_GPU_OOM:
                raise
            return RuntimeCheckResult(
                passed=False,
                metric_name="llama_perplexity_exit",
                value=float(exc.returncode if exc.returncode is not None else -1),
                threshold=0.0,
                details=f"llama-perplexity failed ({exc.error_code}, rc={exc.returncode}, ngl={ngl}): {exc.detail[-400:]}",
            )
        combined = proc.stdout + "\n" + proc.stderr
        m = _PPL_RE.search(combined)
        if m is None:
            return RuntimeCheckResult(
                passed=False,
                metric_name="llama_perplexity_exit",
                value=-1.0,
                threshold=0.0,
                details=f"llama-perplexity failed (rc={proc.returncode}, ngl={ngl}): {combined[-400:]}",
            )
        ppl_val = float(m.group(1))
        if not math.isfinite(ppl_val) or ppl_val <= 0.0 or ppl_val >= 10_000.0:
            return RuntimeCheckResult(
                passed=False,
                metric_name="llama_perplexity",
                value=ppl_val,
                threshold=10_000.0,
                details=f"Out-of-range llama-perplexity: ppl={ppl_val} (ngl={ngl})",
            )

        llama_nll = math.log(ppl_val)
        delta_nll: float | None = None
        delta_ok = True
        if reference_nll is not None and math.isfinite(reference_nll):
            delta_nll = abs(llama_nll - reference_nll)
            delta_ok = delta_nll <= max_delta_nll

        bench_info: dict[str, Any] = {"available": False, "passed": True, "details": "skipped"}
        if run_bench:
            bench_info = run_llama_bench(
                gguf_path,
                hw,
                topo,
                timeout_s=min(120, timeout_s),
                cancel_token=cancel_token,
            )

        passed = delta_ok and bool(bench_info["passed"])
        if delta_nll is not None:
            return RuntimeCheckResult(
                passed=passed,
                metric_name="llama_delta_nll",
                value=round(delta_nll, 6),
                threshold=max_delta_nll,
                details=(
                    f"ngl={ngl}, ppl={ppl_val:.4f}, llama_nll={llama_nll:.4f}, "
                    f"ref_nll={reference_nll:.4f}, delta_nll={delta_nll:.4f}, "
                    f"bench=[{bench_info['details']}]"
                ),
            )
        return RuntimeCheckResult(
            passed=passed,
            metric_name="llama_perplexity",
            value=round(ppl_val, 4),
            threshold=10_000.0,
            details=f"ngl={ngl}, ppl={ppl_val:.4f}, nll={llama_nll:.4f}, bench=[{bench_info['details']}]",
        )
    finally:
        tmp_prompt.unlink(missing_ok=True)
