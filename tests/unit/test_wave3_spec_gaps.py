"""Wave 3 (L-Q6) unit tests: profiler exact Q999 & multi-chunk KLD, arch-aware transforms & chained parity, 64 MiB fadvise."""

from __future__ import annotations

import hashlib
import json
import struct
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from quantlab_core.ir.recipe import TransformSpec
from quantlab_engine.codecs import base_helpers
from quantlab_engine.codecs.base_helpers import (
    ShardedSafetensorsWriter,
    read_exact_chunked_dontneed,
)
from quantlab_engine.profiler import unified_profiler
from quantlab_engine.transforms import (
    HadamardRotateTransform,
    SmoothScaleTransform,
    TransformParityError,
    build_calib_sample_activations,
    fold_residual_endpoints,
    resolve_endpoint_keys,
    resolve_layer_prefix,
    verify_transform_logit_parity,
)


class _MiniTopDesc:
    """NumPy-backed stand-in for a torch.Tensor accepted by _finalize_exact_q999."""

    def __init__(self, arr: np.ndarray) -> None:
        self._arr = np.asarray(arr, dtype=np.float32)

    @property
    def shape(self) -> tuple[int, ...]:
        return self._arr.shape

    def __getitem__(self, idx: Any) -> _MiniTopDesc:
        return _MiniTopDesc(self._arr[idx])

    def detach(self) -> _MiniTopDesc:
        return self

    def float(self) -> _MiniTopDesc:
        return self

    def cpu(self) -> _MiniTopDesc:
        return self

    def numpy(self) -> np.ndarray:
        return self._arr

    def __add__(self, other: Any) -> _MiniTopDesc:
        val = other._arr if isinstance(other, _MiniTopDesc) else other
        return _MiniTopDesc(self._arr + val)

    def __sub__(self, other: Any) -> _MiniTopDesc:
        val = other._arr if isinstance(other, _MiniTopDesc) else other
        return _MiniTopDesc(self._arr - val)

    def __rmul__(self, other: float) -> _MiniTopDesc:
        return _MiniTopDesc(other * self._arr)


def test_exact_global_q999_matches_true_quantile_across_skewed_chunks(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Streaming top-K Q_0.999 matches exact global quantile even when outliers cluster in chunk 1."""
    import sys
    import types

    # Provide minimal torch stub if torch is absent on CPU-only test host
    if "torch" not in sys.modules:
        monkeypatch.setitem(sys.modules, "torch", types.ModuleType("torch"))

    rng = np.random.default_rng(42)
    # 4000 tokens x 16 channels: first 3990 tokens small, last 10 tokens huge outliers in chunk 2
    chunk1 = np.abs(rng.normal(0.0, 1.0, size=(2000, 16))).astype(np.float32)
    chunk2 = np.abs(rng.normal(0.0, 1.0, size=(2000, 16))).astype(np.float32)
    chunk2[-10:, :] = np.linspace(50.0, 120.0, 10, dtype=np.float32)[:, None]

    all_x = np.concatenate([chunk1, chunk2], axis=0)
    expected = np.quantile(all_x, 0.999, axis=0, method="linear").astype(np.float32)

    # Naive batch-quantile averaging is badly wrong (>25 error)
    naive_avg = 0.5 * (
        np.quantile(chunk1, 0.999, axis=0) + np.quantile(chunk2, 0.999, axis=0)
    )
    assert float(np.max(np.abs(naive_avg - expected))) > 10.0

    # Exact top-K merge across chunks matches true global quantile to float32 precision
    k_keep = int(np.ceil(0.001 * (all_x.shape[0] - 1))) + 2
    top1 = np.sort(chunk1, axis=0)[::-1][:k_keep]
    top2 = np.sort(chunk2, axis=0)[::-1][:k_keep]
    merged = np.sort(np.concatenate([top1, top2], axis=0), axis=0)[::-1][:k_keep]
    actual = unified_profiler._finalize_exact_q999(_MiniTopDesc(merged), all_x.shape[0])
    np.testing.assert_allclose(actual, expected, rtol=1e-5, atol=1e-5)


def _make_layer_weights(
    prefix: str, *, dim: int = 32, hidden: int = 64, seed: int = 7
) -> dict[str, np.ndarray]:
    rng = np.random.default_rng(seed)
    return {
        f"{prefix}input_layernorm.weight": (1.0 + 0.1 * rng.standard_normal(dim)).astype(np.float32),
        f"{prefix}self_attn.q_proj.weight": (0.1 * rng.standard_normal((dim, dim))).astype(np.float32),
        f"{prefix}self_attn.k_proj.weight": (0.1 * rng.standard_normal((dim, dim))).astype(np.float32),
        f"{prefix}self_attn.v_proj.weight": (0.1 * rng.standard_normal((dim, dim))).astype(np.float32),
        f"{prefix}self_attn.o_proj.weight": (0.1 * rng.standard_normal((dim, dim))).astype(np.float32),
        f"{prefix}post_attention_layernorm.weight": (1.0 + 0.1 * rng.standard_normal(dim)).astype(
            np.float32
        ),
        f"{prefix}mlp.gate_proj.weight": (0.1 * rng.standard_normal((hidden, dim))).astype(np.float32),
        f"{prefix}mlp.up_proj.weight": (0.1 * rng.standard_normal((hidden, dim))).astype(np.float32),
        f"{prefix}mlp.down_proj.weight": (0.1 * rng.standard_normal((dim, hidden))).astype(np.float32),
    }


@pytest.mark.parametrize(
    "prefix",
    [
        "model.layers.0.",
        "language_model.model.layers.0.",
        "transformer.h.0.",
    ],
)
def test_transforms_arch_aware_prefixes_and_chained_calib_logit_parity(prefix: str) -> None:
    """SmoothScale & Hadamard fold VLM/GPT/CausalLM prefixes and pass chained calib-token logit parity."""
    dim = 32
    hidden = 64
    vocab = 48
    rng = np.random.default_rng(123)
    orig = _make_layer_weights(prefix, dim=dim, hidden=hidden)
    assert resolve_layer_prefix(0, orig) == prefix

    embed_w = (0.2 * rng.standard_normal((vocab, dim))).astype(np.float32)
    final_norm_w = (1.0 + 0.05 * rng.standard_normal(dim)).astype(np.float32)
    lm_head_w = (0.1 * rng.standard_normal((vocab, dim))).astype(np.float32)
    calib_tokens = [[1, 5, 9, 12, 3, 7]]
    sample_acts = build_calib_sample_activations(embed_w, calib_tokens, hidden_size=dim)
    assert sample_acts.shape == (6, dim)

    hess = {
        k: np.full((dim,), 2.0, dtype=np.float32)
        for k in orig
        if k.endswith(("q_proj.weight", "k_proj.weight", "v_proj.weight", "gate_proj.weight", "up_proj.weight"))
    }

    # 1. SmoothScale folding & chained logit parity (< 1e-3)
    smooth = SmoothScaleTransform()
    s_spec = TransformSpec(kind="smooth_scale", params={"alpha": 0.65})
    s_folded, _s_hess = smooth.fold_layer(0, orig, hess, s_spec)
    assert not np.allclose(s_folded[f"{prefix}input_layernorm.weight"], orig[f"{prefix}input_layernorm.weight"])
    s_delta = verify_transform_logit_parity(
        orig,
        s_folded,
        layer_idx=0,
        norm_kind="rmsnorm",
        embed_weight=embed_w,
        calib_token_ids=calib_tokens,
        final_norm_weight=final_norm_w,
        lm_head_weight=lm_head_w,
    )
    assert s_delta < 1e-3

    # 2. Hadamard rotation folding + residual endpoints & chained logit parity (< 1e-3)
    had = HadamardRotateTransform()
    h_spec = TransformSpec(kind="hadamard_rotate", params={"block_size": 16, "rotate_residual": True})
    h_folded, _h_hess = had.fold_layer(0, orig, hess, h_spec)
    _emb_rot, lm_rot, fn_rot = fold_residual_endpoints(
        embed_w, lm_head_w, final_norm_w, block_size=16
    )
    h_delta = verify_transform_logit_parity(
        orig,
        h_folded,
        layer_idx=0,
        norm_kind="rmsnorm",
        rotated_input_block_size=16,
        embed_weight=embed_w,
        calib_token_ids=calib_tokens,
        final_norm_weight=final_norm_w,
        folded_final_norm_weight=fn_rot,
        lm_head_weight=lm_head_w,
        folded_lm_head_weight=lm_rot,
    )
    assert h_delta < 1e-3

    # 3. Perturbing a folded weight MUST fail the parity gate
    corrupted = dict(s_folded)
    corrupted[f"{prefix}mlp.down_proj.weight"] = corrupted[f"{prefix}mlp.down_proj.weight"] + 0.5
    with pytest.raises(TransformParityError):
        verify_transform_logit_parity(
            orig,
            corrupted,
            layer_idx=0,
            norm_kind="rmsnorm",
            embed_weight=embed_w,
            calib_token_ids=calib_tokens,
            final_norm_weight=final_norm_w,
            lm_head_weight=lm_head_w,
        )


def test_resolve_endpoint_keys_handles_vlm_and_gpt_layouts() -> None:
    vlm = {
        "language_model.model.embed_tokens.weight": np.zeros((4, 4)),
        "language_model.model.norm.weight": np.ones((4,)),
        "language_model.lm_head.weight": np.zeros((4, 4)),
    }
    assert resolve_endpoint_keys(vlm) == (
        "language_model.model.embed_tokens.weight",
        "language_model.model.norm.weight",
        "language_model.lm_head.weight",
    )
    gpt = {
        "transformer.wte.weight": np.zeros((4, 4)),
        "transformer.ln_f.weight": np.ones((4,)),
    }
    assert resolve_endpoint_keys(gpt) == ("transformer.wte.weight", "transformer.ln_f.weight", None)


def test_chunked_safetensors_read_and_write_invoke_posix_fadvise_per_chunk(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify both ShardedSafetensorsWriter and read_exact_chunked_dontneed evict per chunk."""
    calls: list[tuple[int, int]] = []

    def _rec_fadv(_fd: int, offset: int, length: int) -> None:
        calls.append((offset, length))

    monkeypatch.setattr(base_helpers, "posix_fadvise_dontneed", _rec_fadv)

    # Write a ~20 KiB shard using chunk_bytes=4096 -> must emit >= 5 chunk evictions
    t1 = np.arange(2048, dtype=np.float32).reshape(64, 32)  # 8192 bytes
    t2 = (np.arange(3072, dtype=np.float32) * -0.5).reshape(96, 32)  # 12288 bytes
    writer = ShardedSafetensorsWriter(tmp_path, max_shard_bytes=1024 * 1024, chunk_bytes=4096)
    writer.add_tensor("model.embed_tokens.weight", t1)
    writer.add_tensor("lm_head.weight", t2)
    shards = writer.finalize()
    assert len(shards) == 1
    shard = shards[0]
    assert len(calls) >= 5
    assert sum(length for _off, length in calls) == shard.stat().st_size

    # Verify streamed SHA-256 matches actual file SHA-256
    assert writer.file_sha256[shard.name] == hashlib.sha256(shard.read_bytes()).hexdigest()

    # Verify safetensors header & chunked read back are bit-exact
    calls.clear()
    with shard.open("rb") as fh:
        (hlen,) = struct.unpack("<Q", fh.read(8))
        header = json.loads(fh.read(hlen).decode("utf-8"))
        data_base = 8 + hlen
        off0, off1 = header["lm_head.weight"]["data_offsets"]
        raw = read_exact_chunked_dontneed(fh, data_base + off0, off1 - off0, chunk_bytes=4096)

    assert len(calls) == 3  # 12288 / 4096 = 3 chunks
    assert all(length == 4096 for _off, length in calls)
    restored = np.frombuffer(raw, dtype=np.float32).reshape(96, 32)
    np.testing.assert_array_equal(restored, t2)


def test_gguf_streamer_cpp_evicts_64mib_read_and_write_chunks() -> None:
    """Verify quantlab_gguf_streamer.cpp implements 64 MiB chunked POSIX_FADV_DONTNEED on reads and writes."""
    cpp = Path(__file__).resolve().parents[2] / "docker" / "gguf_streamer" / "quantlab_gguf_streamer.cpp"
    text = cpp.read_text(encoding="utf-8")
    assert "kChunkReadBytes = 64ull * 1024 * 1024" in text
    assert "kChunkWriteBytes = 64ull * 1024 * 1024" in text
    assert "OutputCacheEvictor" in text
    assert "poll_and_evict_chunks" in text
    assert "finalize_output_eviction" in text
    assert "POSIX_FADV_DONTNEED" in text


def test_unified_profiler_and_dag_runner_source_wire_multi_chunk_kld_and_llama_tokenizer() -> None:
    """Verify dag_runner forwards llama_tokenizer_gguf and unified_profiler loops all kld_chunk_ranges."""
    prof_src = (
        Path(__file__).resolve().parents[2]
        / "packages"
        / "quantlab-engine"
        / "src"
        / "quantlab_engine"
        / "profiler"
        / "unified_profiler.py"
    ).read_text(encoding="utf-8")
    assert "kld_chunk_ranges" in prof_src
    assert "kld_token_ids=kld_ids_t.tolist()" in prof_src
    assert "kld_ids_t[:max_slab_seqs]" not in prof_src

    dag_src = (
        Path(__file__).resolve().parents[2]
        / "packages"
        / "quantlab-engine"
        / "src"
        / "quantlab_engine"
        / "scheduler"
        / "dag_runner.py"
    ).read_text(encoding="utf-8")
    assert "llama_tokenizer_gguf" in dag_src


def test_hadamard_fold_rescales_hessian_by_inv_g_squared_preserving_jacobian_distortion() -> None:
    """Audit P0-4/P1-1: HadamardRotateTransform rescales diag_hessian by 1/g^2 (not g^2)."""
    dim = 16
    rng = np.random.default_rng(77)
    g = np.linspace(0.25, 4.0, dim, dtype=np.float32)
    w_q = (0.1 * rng.standard_normal((dim, dim))).astype(np.float32)
    orig = {
        "model.layers.0.input_layernorm.weight": g,
        "model.layers.0.self_attn.q_proj.weight": w_q,
    }
    # Uniform pre-norm variance E[x_tilde^2] = 1 -> linear input variance h = g^2
    hess = {"model.layers.0.self_attn.q_proj.weight": (g * g).copy()}
    had = HadamardRotateTransform()
    spec = TransformSpec(kind="hadamard_rotate", params={"block_size": 16, "rotate_residual": False})
    _folded, folded_hess = had.fold_layer(0, orig, hess, spec)
    # After dividing h = g^2 by g^2 and block-averaging, every channel must equal 1.0!
    np.testing.assert_allclose(
        folded_hess["model.layers.0.self_attn.q_proj.weight"],
        np.ones((dim,), dtype=np.float32),
        rtol=1e-5,
        atol=1e-5,
    )


def test_transform_parity_gate_rejects_nan_and_supports_gpt2_fused_qkv_and_gqa() -> None:
    """Audit P0-5 & P1-10: NaN weights fail parity gate; GQA & GPT-2 fused c_attn pass."""
    dim = 32
    orig = _make_layer_weights("model.layers.0.", dim=dim, hidden=64, seed=19)
    nan_folded = dict(orig)
    nan_w = nan_folded["model.layers.0.self_attn.q_proj.weight"].copy()
    nan_w[0, 0] = float("nan")
    nan_folded["model.layers.0.self_attn.q_proj.weight"] = nan_w
    with pytest.raises(TransformParityError):
        verify_transform_logit_parity(orig, nan_folded, layer_idx=0, norm_kind="rmsnorm")

    # Real GPT-2 layout with fused c_attn & ln_1/ln_2
    rng = np.random.default_rng(88)
    gpt_orig = {
        "transformer.h.0.ln_1.weight": (1.0 + 0.1 * rng.standard_normal(dim)).astype(np.float32),
        "transformer.h.0.ln_1.bias": (0.05 * rng.standard_normal(dim)).astype(np.float32),
        "transformer.h.0.attn.c_attn.weight": (0.1 * rng.standard_normal((3 * dim, dim))).astype(np.float32),
        "transformer.h.0.attn.c_proj.weight": (0.1 * rng.standard_normal((dim, dim))).astype(np.float32),
        "transformer.h.0.ln_2.weight": (1.0 + 0.1 * rng.standard_normal(dim)).astype(np.float32),
        "transformer.h.0.ln_2.bias": (0.05 * rng.standard_normal(dim)).astype(np.float32),
        "transformer.h.0.mlp.c_fc.weight": (0.1 * rng.standard_normal((64, dim))).astype(np.float32),
        "transformer.h.0.mlp.c_proj.weight": (0.1 * rng.standard_normal((dim, 64))).astype(np.float32),
    }
    smooth = SmoothScaleTransform()
    gpt_folded, _ = smooth.fold_layer(
        0, gpt_orig, {}, TransformSpec(kind="smooth_scale", params={"alpha": 0.5})
    )
    delta = verify_transform_logit_parity(gpt_orig, gpt_folded, layer_idx=0, norm_kind="layernorm")
    assert delta < 1e-3


def test_core_validators_reject_nan_and_infinity_unconditionally() -> None:
    """Completeness audit: TensorQuantOption & GatePolicy reject NaN/Infinity even in test_mode."""
    from quantlab_core.ir.recipe import TensorQuantOption
    from quantlab_core.ir.topology import GatePolicy

    for bad_val in (float("nan"), float("inf"), float("-inf"), 0.0, -4.0):
        with pytest.raises(ValueError):
            TensorQuantOption("Q4_K_M", bad_val, None, True).validate(test_mode=False)
        with pytest.raises(ValueError):
            TensorQuantOption("Q4_K_M", bad_val, None, True).validate(test_mode=True)

    with pytest.raises(ValueError):
        GatePolicy(min_bits_per_weight=float("nan")).validate()
    with pytest.raises(ValueError):
        GatePolicy(threshold_avg=float("inf"), test_mode=True).validate()
    with pytest.raises(ValueError):
        GatePolicy(floor_task=float("nan"), test_mode=True).validate()
    with pytest.raises(ValueError):
        GatePolicy(alpha_schedule=(float("nan"),)).validate()
