"""Golden parser fixture tests for llama-perplexity, llama-bench, quantlab-gguf-streamer, and vLLM (§1.4, §3.4)."""

from __future__ import annotations

import json
import math
import subprocess
from pathlib import Path
from unittest.mock import patch

import pytest
from quantlab_core.ir import (
    ArchitectureSpec,
    HardwareProfile,
    ModelTopology,
    TensorMetadata,
)
from quantlab_engine.codecs.gguf.kld_screen import run_llama_bench, run_llama_perplexity
from quantlab_engine.codecs.gguf.streamer_client import stream_quantize_gguf
from quantlab_engine.eval_daemon.runtime_vllm import (
    _parse_vllm_json_stdout,
    verify_artifact_with_vllm,
)


def _dummy_hw() -> HardwareProfile:
    return HardwareProfile(
        gpu_name="Test GPU",
        gpu_uuid="GPU-GOLDEN",
        compute_capability=(8, 9),
        vram_total_bytes=24 * 1024**3,
        vram_free_bytes=22 * 1024**3,
        ram_total_bytes=64 * 1024**3,
        ram_available_bytes=56 * 1024**3,
        shm_bytes=16 * 1024**3,
        scratch_free_bytes=100 * 1024**3,
        export_free_bytes=100 * 1024**3,
        logical_cores=16,
        is_wsl2=False,
        driver_version="570.00",
    )


def _dummy_topo(src: Path) -> ModelTopology:
    return ModelTopology(
        model_id="test/golden-model",
        source_path=str(src),
        arch=ArchitectureSpec(
            model_type="llama",
            arch_family="llama",
            gguf_arch="llama",
            norm_kind="rmsnorm",
            num_hidden_layers=2,
            hidden_size=256,
            intermediate_size=512,
            num_attention_heads=4,
            num_key_value_heads=4,
            head_dim=64,
            vocab_size=1024,
            tie_word_embeddings=False,
        ),
        tensors=(
            TensorMetadata("model.embed_tokens.weight", "BF16", (1024, 256), 524288, "model.safetensors"),
        ),
        shard_files=("model.safetensors",),
        dtypes=("BF16",),
        param_count=1_000_000,
        checkpoint_bytes=2_000_000,
        max_layer_bytes=500_000,
        non_layer_bytes=524_288,
        behavior_fingerprint="golden-fp",
    )


# ---------------------------------------------------------------------------
# 1. Golden fixture: llama-bench -o json output
# ---------------------------------------------------------------------------

GOLDEN_LLAMA_BENCH_JSON = json.dumps(
    [
        {
            "build_commit": "abcd1234",
            "model_filename": "/tmp/model-Q4_K_M.gguf",
            "model_type": "qwen2 7B Q4_K - Medium",
            "n_prompt": 128,
            "n_gen": 0,
            "avg_ts": 1482.735,
            "stddev_ts": 12.1,
        },
        {
            "build_commit": "abcd1234",
            "model_filename": "/tmp/model-Q4_K_M.gguf",
            "model_type": "qwen2 7B Q4_K - Medium",
            "n_prompt": 0,
            "n_gen": 32,
            "avg_ts": 96.482,
            "stddev_ts": 0.9,
        },
    ]
)


def test_golden_llama_bench_parser(tmp_path: Path) -> None:
    gguf_file = tmp_path / "model.gguf"
    gguf_file.write_bytes(b"GGUF" + b"\x00" * 64)
    fake_bin = tmp_path / "llama-bench"
    fake_bin.write_text("#!/bin/sh\n", encoding="utf-8")

    ok_proc = subprocess.CompletedProcess(
        args=[str(fake_bin)], returncode=0, stdout=GOLDEN_LLAMA_BENCH_JSON, stderr=""
    )
    with (
        patch("quantlab_engine.codecs.gguf.kld_screen._resolve_llama_binary", return_value=fake_bin),
        patch("quantlab_engine.scheduler.stage_proc.run_isolated_subprocess", return_value=ok_proc),
    ):
        res = run_llama_bench(gguf_file, _dummy_hw(), _dummy_topo(tmp_path))

    assert res["available"] is True
    assert res["passed"] is True
    assert res["pp_tps"] == pytest.approx(1482.74, abs=0.01)
    assert res["tg_tps"] == pytest.approx(96.48, abs=0.01)

    # Malformed JSON must fail closed
    bad_proc = subprocess.CompletedProcess(
        args=[str(fake_bin)], returncode=0, stdout="{not-valid-json", stderr=""
    )
    with (
        patch("quantlab_engine.codecs.gguf.kld_screen._resolve_llama_binary", return_value=fake_bin),
        patch("quantlab_engine.scheduler.stage_proc.run_isolated_subprocess", return_value=bad_proc),
    ):
        bad = run_llama_bench(gguf_file, _dummy_hw(), _dummy_topo(tmp_path))
    assert bad["passed"] is False


# ---------------------------------------------------------------------------
# 2. Golden fixture: llama-perplexity stdout/stderr output
# ---------------------------------------------------------------------------

GOLDEN_LLAMA_PERPLEXITY_STDERR = """
perplexity: tokenizing the input ..
perplexity: tokenization took 18.42 ms
perplexity: calculating perplexity over 4 chunks, n_ctx=512, batch_size=512, n_seq=1
[1]7.4210,[2]7.3885,[3]7.4102,[4]7.4050,
Final estimate: PPL = 7.4050 +/- 0.11240
"""


def test_golden_llama_perplexity_parser(tmp_path: Path) -> None:
    gguf_file = tmp_path / "model.gguf"
    gguf_file.write_bytes(b"GGUF" + b"\x00" * 64)
    fake_bin = tmp_path / "llama-perplexity"
    fake_bin.write_text("#!/bin/sh\n", encoding="utf-8")

    ok_proc = subprocess.CompletedProcess(
        args=[str(fake_bin)],
        returncode=0,
        stdout="",
        stderr=GOLDEN_LLAMA_PERPLEXITY_STDERR,
    )
    ref_nll = math.log(7.35)  # delta_nll = ln(7.4050) - ln(7.35) ~= 0.00745 <= 0.25
    with (
        patch("quantlab_engine.codecs.gguf.kld_screen._resolve_llama_binary", return_value=fake_bin),
        patch("quantlab_engine.scheduler.stage_proc.run_isolated_subprocess", return_value=ok_proc),
    ):
        res = run_llama_perplexity(
            gguf_file,
            "wiki test raw golden passage",
            _dummy_hw(),
            _dummy_topo(tmp_path),
            reference_nll=ref_nll,
            max_delta_nll=0.25,
            run_bench=False,
        )

    assert res.passed is True
    assert res.value == pytest.approx(abs(math.log(7.4050) - ref_nll), abs=1e-4)

    # Large ΔNLL drift must fail closed
    with (
        patch("quantlab_engine.codecs.gguf.kld_screen._resolve_llama_binary", return_value=fake_bin),
        patch("quantlab_engine.scheduler.stage_proc.run_isolated_subprocess", return_value=ok_proc),
    ):
        drift = run_llama_perplexity(
            gguf_file,
            "wiki test raw golden passage",
            _dummy_hw(),
            _dummy_topo(tmp_path),
            reference_nll=0.5,  # |ln(7.4050) - 0.5| ~= 1.50 > 0.25
            max_delta_nll=0.25,
            run_bench=False,
        )
    assert drift.passed is False


# ---------------------------------------------------------------------------
# 3. Golden fixture: quantlab-gguf-streamer CLI invocation & output verification
# ---------------------------------------------------------------------------

GOLDEN_STREAMER_STDOUT = (
    "quantlab-gguf-streamer: ftype=Q4_K_M threads=8 tensors=194\n"
    "quantlab-gguf-streamer: wrote 4682194944 bytes (0 B base-bf16.gguf)\n"
)


def test_golden_gguf_streamer_client_invocation(tmp_path: Path) -> None:
    model_dir = tmp_path / "hf_model"
    model_dir.mkdir()
    out_gguf = tmp_path / "out.gguf"
    fake_bin = tmp_path / "quantlab-gguf-streamer"
    fake_bin.write_text("#!/bin/sh\n", encoding="utf-8")

    captured_cmds: list[list[str]] = []

    def _fake_iso_subproc(cmd: list[str], **_kw):
        captured_cmds.append(list(cmd))
        out_idx = cmd.index("--output") + 1
        Path(cmd[out_idx]).write_bytes(b"GGUF\x03\x00\x00\x00" + b"\x00" * 64)
        return subprocess.CompletedProcess(
            args=cmd, returncode=0, stdout=GOLDEN_STREAMER_STDOUT, stderr=""
        )

    def _fake_build_inputs(_model_dir: Path, header_path: Path, manifest_path: Path, **_kw):
        header_path.write_bytes(b"GGUF\x03\x00\x00\x00")
        manifest_path.write_text(json.dumps({"tensors": []}), encoding="utf-8")
        return {"tensor_count": 0}

    with (
        patch("quantlab_engine.codecs.gguf.streamer_client.shutil.which", return_value=str(fake_bin)),
        patch(
            "quantlab_engine.codecs.gguf.streamer_client.build_header_and_manifest",
            side_effect=_fake_build_inputs,
        ),
        patch(
            "quantlab_engine.scheduler.stage_proc.run_isolated_subprocess",
            side_effect=_fake_iso_subproc,
        ),
    ):
        res_path = stream_quantize_gguf(
            model_dir,
            out_gguf,
            ftype="Q4_K_M",
            tensor_types=["^blk\\.0\\.attn_v\\.weight$=Q6_K"],
            threads=8,
        )

    assert res_path == out_gguf
    assert out_gguf.is_file()
    assert len(captured_cmds) == 1
    cmd = captured_cmds[0]
    assert "--ftype" in cmd and cmd[cmd.index("--ftype") + 1] == "Q4_K_M"
    assert "--tensor-type" in cmd
    assert "--allow-sub4-test-only" not in cmd


# ---------------------------------------------------------------------------
# 4. Golden fixture: vLLM sidecar runtime output
# ---------------------------------------------------------------------------

GOLDEN_VLLM_STDOUT = (
    "INFO 12-25 12:00:01 llm_engine.py:210] Initializing vLLM engine (max_model_len=2050)\n"
    "Processed prompts: 100%|██████████| 2/2 [00:00<00:00, 14.20it/s]\n"
    '__QUANTLAB_VLLM_JSON__:{"finite": true, "ppl": 6.842, "nll": 1.92308, "n_tokens": 128, '
    '"n_out": 2, "prompt_token_ids": [[1, 2, 3], [4, 5, 6]]}'
)


def test_golden_vllm_runtime_parser_and_ppl_gate(tmp_path: Path) -> None:
    parsed = _parse_vllm_json_stdout(GOLDEN_VLLM_STDOUT)
    assert parsed["finite"] is True
    assert parsed["ppl"] == pytest.approx(6.842)
    assert parsed["n_tokens"] == 128

    art_dir = tmp_path / "fp8_art"
    art_dir.mkdir()
    (art_dir / "config.json").write_text(json.dumps({"max_position_embeddings": 4096}), encoding="utf-8")
    fake_py = tmp_path / "python"
    fake_py.write_text("", encoding="utf-8")

    ok_proc = subprocess.CompletedProcess(
        args=[str(fake_py)], returncode=0, stdout=GOLDEN_VLLM_STDOUT, stderr=""
    )
    with patch("quantlab_engine.scheduler.stage_proc.run_isolated_subprocess", return_value=ok_proc):
        res_pass = verify_artifact_with_vllm(
            art_dir,
            calib_prompts=["golden prompt"],
            vllm_python=str(fake_py),
            hf_reference_ppl=6.80,  # rel_diff = |6.842 - 6.80| / 6.80 ~= 0.00618 <= 0.02
            max_ppl_rel_diff=0.02,
            codec_id="awq",
        )
        res_fail = verify_artifact_with_vllm(
            art_dir,
            calib_prompts=["golden prompt"],
            vllm_python=str(fake_py),
            hf_reference_ppl=6.20,  # rel_diff ~= 10.35% > 2%
            max_ppl_rel_diff=0.02,
            codec_id="awq",
        )

    assert res_pass is not None and res_pass.passed is True
    assert res_fail is not None and res_fail.passed is False
