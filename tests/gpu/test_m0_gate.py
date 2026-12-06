"""Milestone M0 GPU acceptance gate tests (run inside quantlab-worker:dev)."""

from __future__ import annotations

import hashlib
import os
import subprocess
import sys
from pathlib import Path

import lm_eval  # type: ignore[import-not-found]
import pytest
import torch
from huggingface_hub import snapshot_download
from lm_eval.models.huggingface import HFLM  # type: ignore[import-not-found]
from quantlab_engine.codecs.gguf.libggml_bridge import verify_libggml_loaded
from quantlab_engine.codecs.gguf.streamer_client import stream_quantize_gguf
from quantlab_engine.eval_daemon.prefix_hflm import PrefixHFLM, enforce_no_tf32
from quantlab_engine.hardware.probe import (
    check_fp8_dynamic_fake_quant,
    check_sysmem_fallback,
    check_vram_fraction_cap,
    probe_hardware,
)

MODEL_ID = "Qwen/Qwen2.5-0.5B-Instruct"


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while chunk := f.read(8 * 1024 * 1024):
            h.update(chunk)
    return h.hexdigest()


@pytest.fixture(scope="session")
def qwen_snapshot() -> Path:
    return Path(snapshot_download(MODEL_ID))


def test_blackwell_sm120_and_cuda13() -> None:
    hw = probe_hardware()
    assert hw["cuda_available"] is True
    assert any("120" in a for a in hw["cuda_arch_list"]), f"Missing sm_120 in {hw['cuda_arch_list']}"
    major_minor = tuple(int(x) for x in str(hw["torch_cuda_version"]).split(".")[:2])
    assert major_minor >= (13, 0), f"Expected CUDA >= 13.0, got {hw['torch_cuda_version']}"
    a = torch.randn((64, 64), dtype=torch.bfloat16, device="cuda:0")
    b = torch.randn((64, 64), dtype=torch.bfloat16, device="cuda:0")
    c = a @ b
    assert torch.isfinite(c).all()


def test_vram_fraction_cap() -> None:
    res = check_vram_fraction_cap()
    assert res.passed, res.detail


def test_sysmem_fallback_disabled() -> None:
    res = check_sysmem_fallback()
    assert res.passed, res.detail


def test_fp8_dynamic_fake_quant() -> None:
    qt_tmp = Path("/tmp/quantlab")
    tmp_root = qt_tmp if (qt_tmp.exists() and os.access(qt_tmp, os.W_OK)) else None
    res = check_fp8_dynamic_fake_quant(tmp_root=tmp_root)
    assert res.passed, res.detail


def test_libggml_cffi_bridge() -> None:
    info = verify_libggml_loaded()
    assert info["q4_k_256_bytes"] > 0


def test_no_private_pareto_in_public_image() -> None:
    with pytest.raises(ModuleNotFoundError):
        __import__("quantlab_pareto_core")
    with pytest.raises(ModuleNotFoundError):
        __import__("quantlab_pareto")


def test_gguf_streamer_bit_for_bit_parity(qwen_snapshot: Path, tmp_path: Path) -> None:
    # 1. Production floor rejects sub-4-bit
    with pytest.raises(ValueError, match="Precision floor violated"):
        stream_quantize_gguf(qwen_snapshot, tmp_path / "bad.gguf", "Q2_K", test_mode=False)

    # 2. Stream directly from safetensors -> Q4_K_M (0 B base-bf16.gguf)
    streamed_gguf = tmp_path / "streamed-q4_k_m.gguf"
    stream_quantize_gguf(qwen_snapshot, streamed_gguf, "Q4_K_M", threads=4)
    assert streamed_gguf.exists() and streamed_gguf.stat().st_size > 100_000_000
    assert not list(tmp_path.glob("*bf16*.gguf")), "Streamer must not emit base-bf16.gguf"

    # 3. Reference path: convert_hf_to_gguf.py --outtype bf16 -> llama-quantize Q4_K_M
    llama_dir = Path(os.environ.get("QUANTLAB_LLAMA_DIR", "/opt/llama.cpp"))
    ref_bf16 = tmp_path / "ref-bf16.gguf"
    ref_q4km = tmp_path / "ref-q4_k_m.gguf"
    subprocess.run(
        [sys.executable, str(llama_dir / "convert_hf_to_gguf.py"), str(qwen_snapshot), "--outtype", "bf16", "--outfile", str(ref_bf16)],
        check=True,
    )
    subprocess.run(
        [str(llama_dir / "bin" / "llama-quantize"), str(ref_bf16), str(ref_q4km), "Q4_K_M", "4"],
        check=True,
    )

    assert _sha256_file(streamed_gguf) == _sha256_file(ref_q4km), "Streamed GGUF must match llama-quantize bit-for-bit"


def test_shared_token_ids_parity(qwen_snapshot: Path, tmp_path: Path) -> None:
    from transformers import AutoTokenizer

    llama_dir = Path(os.environ.get("QUANTLAB_LLAMA_DIR", "/opt/llama.cpp"))
    # Ensure a tiny GGUF vocab file exists via convert_hf_to_gguf.py --vocab-only (no weights)
    vocab_gguf = tmp_path / "vocab.gguf"
    subprocess.run(
        [sys.executable, str(llama_dir / "convert_hf_to_gguf.py"), str(qwen_snapshot), "--vocab-only", "--outfile", str(vocab_gguf)],
        check=True,
    )
    sample = "The quick brown fox jumps over the lazy dog.\ndef solve(x): return x * x + 1\n"
    prompt_file = tmp_path / "prompt.txt"
    prompt_file.write_text(sample, encoding="utf-8")

    proc = subprocess.run(
        [str(llama_dir / "bin" / "llama-tokenize"), "-m", str(vocab_gguf), "-f", str(prompt_file), "--ids", "--no-bos"],
        capture_output=True,
        text=True,
        check=True,
    )
    raw = proc.stdout.strip().strip("[]")
    llama_ids = [int(tok.strip()) for tok in raw.split(",") if tok.strip()]

    tok = AutoTokenizer.from_pretrained(str(qwen_snapshot))
    hf_ids = tok.encode(sample, add_special_tokens=False)
    assert llama_ids == hf_ids, f"Tokenizer mismatch:\nllama={llama_ids}\nhf={hf_ids}"


def test_hf_ref_v2_prefix_cache_parity(qwen_snapshot: Path) -> None:
    enforce_no_tf32()
    tasks = ["mmlu_abstract_algebra", "arc_challenge", "hellaswag"]
    limit = 32

    ref_lm = HFLM(
        pretrained=str(qwen_snapshot),
        dtype="float32",
        softmax_dtype="float32",
        device="cuda:0",
        batch_size=1,
        attn_implementation="eager",
    )
    ref_out = lm_eval.simple_evaluate(
        model=ref_lm,
        tasks=tasks,
        limit=limit,
        log_samples=True,
        confirm_run_unsafe_code=True,
    )
    del ref_lm
    torch.cuda.empty_cache()

    v2_lm = PrefixHFLM(
        pretrained=str(qwen_snapshot),
        dtype="float32",
        softmax_dtype="float32",
        device="cuda:0",
        batch_size=4,
        attn_implementation="eager",
    )
    v2_out = lm_eval.simple_evaluate(
        model=v2_lm,
        tasks=tasks,
        limit=limit,
        log_samples=True,
        confirm_run_unsafe_code=True,
    )
    del v2_lm
    torch.cuda.empty_cache()

    max_lp_delta = 0.0
    for t in tasks:
        ref_acc = ref_out["results"][t].get("acc,none", ref_out["results"][t].get("acc_norm,none"))
        v2_acc = v2_out["results"][t].get("acc,none", v2_out["results"][t].get("acc_norm,none"))
        assert abs(float(v2_acc) - float(ref_acc)) < 0.001, f"Score delta >= 0.1% on {t}: ref={ref_acc}, v2={v2_acc}"

        for r_s, v_s in zip(ref_out["samples"][t], v2_out["samples"][t]):
            for r_resp, v_resp in zip(r_s["resps"], v_s["resps"]):
                lp_ref = float(r_resp[0][0])
                lp_v2 = float(v_resp[0][0])
                max_lp_delta = max(max_lp_delta, abs(lp_v2 - lp_ref))

    assert max_lp_delta < 5e-3, f"Max logprob delta {max_lp_delta:.6f} >= 5e-3"
