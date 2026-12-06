"""REPRODUCE.md generator using `quantlab eval-candidate` and `hf-ref-v2` parity settings."""

from __future__ import annotations

from quantlab_core.ir.recipe import CodecId


def build_reproduce_command(
    *,
    model_source: str,
    artifact_dir: str,
    codec_id: CodecId,
    suite: str = "core-v2",
    tasks: tuple[str, ...] = (),
) -> str:
    """Build exact CLI invocation matching PersistentEvalDaemon's hf-ref-v2 graph."""
    task_flag = f" --tasks {','.join(tasks)}" if tasks else ""
    return (
        f"quantlab eval-candidate --model {model_source} "
        f"--artifact {artifact_dir} --codec {codec_id} --suite {suite}{task_flag}"
    )


def render_reproduce_markdown(
    *,
    job_id: str,
    artifact_id: str,
    model_id: str,
    model_source: str,
    artifact_dir: str,
    codec_id: CodecId,
    variant_id: str,
    suite: str,
    reproduce_cmd: str,
) -> str:
    """Render standalone REPRODUCE.md enabling <0.1 pt verification against hf-ref-v2."""
    return "\n".join(
        [
            f"# Reproducing `{artifact_id}` ({codec_id} / {variant_id})",
            "",
            f"- **Job ID**: `{job_id}`",
            f"- **Source Model**: `{model_id}` (`{model_source}`)",
            f"- **Suite**: `{suite}` (`split-v1`, `allow_tf32=False`, `hf-ref-v2` prefix KV)",
            "",
            "## Exact Evaluation Command",
            "",
            "```bash",
            reproduce_cmd,
            "```",
            "",
            "QuantLab executes `REPRODUCE.md` via `quantlab eval-candidate`, running the",
            "identical `PersistentEvalDaemon` `hf-ref-v2` prefix-cache graph and deterministic",
            "`split-v1` bootstrap verification without re-quantizing or mutating artifacts.",
            "",
        ]
    )
