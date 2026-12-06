"""Optional isolated /opt/vllm-venv runtime verification helper (C4b, F-16)."""

from __future__ import annotations

import json
import os
import subprocess
from collections.abc import Sequence
from pathlib import Path

from quantlab_core.ir import RuntimeCheckResult

DEFAULT_VLLM_PYTHON = "/opt/vllm-venv/bin/python"
_DEFAULT_PROBES: tuple[str, ...] = (
    "Explain why orthogonal matrix transformations preserve Euclidean vector norms:",
    "In modular arithmetic, Fermat's little theorem states that for prime p:",
)


_JSON_MARKER = "__QUANTLAB_VLLM_JSON__:"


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


def verify_artifact_with_vllm(
    artifact_dir: Path,
    calib_prompts: Sequence[str] = _DEFAULT_PROBES,
    *,
    vllm_python: str | None = None,
    timeout_s: float = 180.0,
) -> RuntimeCheckResult | None:
    """Run an isolated offline vLLM smoke/generation check when /opt/vllm-venv is installed.

    Returns None when no vLLM sidecar venv is present on the host/container so codecs can
    cleanly fall back to PyTorch/transformers runtime verification.
    """
    exe = vllm_python or os.environ.get("QUANTLAB_VLLM_PYTHON", DEFAULT_VLLM_PYTHON)
    if not Path(exe).is_file():
        return None

    script = (
        "import json, math, sys; "
        "from vllm import LLM, SamplingParams; "
        "model_dir = sys.argv[1]; prompts = json.loads(sys.argv[2]); "
        "llm = LLM(model=model_dir, enforce_eager=True, max_model_len=256, gpu_memory_utilization=0.75); "
        "outs = llm.generate(prompts, SamplingParams(temperature=0.0, max_tokens=16, logprobs=1)); "
        "lps = []; "
        "[lps.extend([next(iter(d.values())).logprob for d in o.outputs[0].logprobs]) "
        "for o in outs if o.outputs and o.outputs[0].logprobs]; "
        "finite = bool(outs) and all(math.isfinite(x) for x in lps); "
        "avg_lp = sum(lps) / max(1, len(lps)) if lps else 0.0; "
        "ppl = math.exp(min(20.0, -avg_lp)) if lps else 1.0; "
        f"print({ _JSON_MARKER!r } + json.dumps({{'finite': finite, 'ppl': round(ppl, 4), 'n_out': len(outs)}}))"
    )
    proc = subprocess.run(
        [exe, "-c", script, str(artifact_dir), json.dumps(list(calib_prompts))],
        capture_output=True,
        text=True,
        timeout=timeout_s,
        check=False,
    )
    if proc.returncode != 0:
        return RuntimeCheckResult(
            passed=False,
            metric_name="vllm_ppl",
            value=float("inf"),
            threshold=200.0,
            details=f"vLLM runtime check failed (rc={proc.returncode}): {proc.stderr.strip()[:400]}",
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
    ppl = float(payload.get("ppl", float("inf")))
    passed = finite and ppl < 200.0
    return RuntimeCheckResult(
        passed=passed,
        metric_name="vllm_ppl",
        value=ppl,
        threshold=200.0,
        details=f"vLLM isolated sidecar check outputs={payload.get('n_out', 0)} ppl={ppl:.4f}",
    )
