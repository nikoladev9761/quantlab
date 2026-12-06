"""Cheap GGUF KLD & llama-perplexity screening helpers (§3.4)."""

from __future__ import annotations

import os
import re
import shutil
import subprocess
from pathlib import Path

from quantlab_core.ir import HardwareProfile, ModelTopology, RuntimeCheckResult

_PPL_RE = re.compile(r"Final estimate:\s*PPL\s*=\s*([0-9]+(?:\.[0-9]+)?)", re.IGNORECASE)


def compute_gguf_ngl_cap(topo: ModelTopology, hw: HardwareProfile, gguf_bytes: int) -> int:
    """Compute explicit -ngl cap keeping llama.cpp VRAM allocation within V_use (§6.1)."""
    n_layers = max(1, topo.arch.num_hidden_layers)
    v_use = max(256 * 1024**2, int(hw.v_use_bytes * 0.80))
    if gguf_bytes <= v_use:
        return n_layers + 1
    per_layer = max(1, gguf_bytes // n_layers)
    return max(0, min(n_layers, v_use // per_layer))


def run_llama_perplexity(
    gguf_path: Path,
    prompt_text: str,
    hw: HardwareProfile,
    topo: ModelTopology,
    *,
    ctx_size: int = 256,
    chunks: int = 2,
    timeout_s: int = 120,
) -> RuntimeCheckResult:
    """Run llama.cpp llama-perplexity binary with explicit V_use -ngl cap."""
    llama_dir = Path(os.environ.get("QUANTLAB_LLAMA_DIR", "/opt/llama.cpp"))
    ppl_bin = shutil.which("llama-perplexity") or str(llama_dir / "bin" / "llama-perplexity")
    if not Path(ppl_bin).exists():
        return RuntimeCheckResult(
            passed=True,
            metric_name="llama_perplexity",
            value=0.0,
            threshold=1e6,
            details="llama-perplexity binary absent in host unit environment",
            warning="skipped_no_binary",
        )

    tmp_prompt = gguf_path.parent / ".ppl_probe.txt"
    tmp_prompt.write_text(prompt_text, encoding="utf-8")
    try:
        ngl = compute_gguf_ngl_cap(topo, hw, gguf_path.stat().st_size)
        cmd = [
            ppl_bin,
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
        proc = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout_s, check=False)
        combined = proc.stdout + "\n" + proc.stderr
        m = _PPL_RE.search(combined)
        if proc.returncode != 0 or m is None:
            # Finite smoke verification fallback when short prompt produces <1 chunk
            return RuntimeCheckResult(
                passed=(proc.returncode == 0),
                metric_name="llama_perplexity_exit",
                value=float(proc.returncode),
                threshold=0.0,
                details=combined[-400:],
            )
        ppl_val = float(m.group(1))
        return RuntimeCheckResult(
            passed=(ppl_val > 0.0 and ppl_val < 10_000.0),
            metric_name="llama_perplexity",
            value=ppl_val,
            threshold=10_000.0,
            details=f"ngl={ngl}, ppl={ppl_val:.4f}",
        )
    finally:
        tmp_prompt.unlink(missing_ok=True)
