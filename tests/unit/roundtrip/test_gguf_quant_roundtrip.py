"""CPU bit-exact GGUF Q4_K, Q5_K, Q6_K, and Q8_0 quantize -> dequantize roundtrip tests (§1.4, §3.4)."""

from __future__ import annotations

import hashlib
import struct
from pathlib import Path

import numpy as np
import pytest
from quantlab_core.ir import GateIntegrityError
from quantlab_engine.codecs.gguf.dequant_stream import (
    audit_and_cast_bf16,
    ensure_gguf_py,
    permute_llama_qk,
    read_gguf_imatrix,
    unpermute_llama_qk,
    write_gguf_imatrix,
)
from quantlab_engine.codecs.gguf.libggml_bridge import load_libggml

# Canonical GGML block byte sizes (matching ggml-common.h)
BLOCK_BYTES_Q8_0 = 34   # 32 elems: fp16 d (2) + 32 int8 qs (32)
BLOCK_BYTES_Q4_K = 144  # 256 elems: fp16 d (2) + fp16 dmin (2) + 12 scales + 128 qs
BLOCK_BYTES_Q5_K = 176  # 256 elems: fp16 d (2) + fp16 dmin (2) + 12 scales + 32 qh + 128 qs
BLOCK_BYTES_Q6_K = 210  # 256 elems: 128 ql + 64 qh + 16 scales + fp16 d (2)


def _pack_k_scales_mins(scales: np.ndarray, mins: np.ndarray) -> bytes:
    """Pack 8 x 6-bit scales and 8 x 6-bit mins into GGML's 12-byte K-quant layout."""
    sc = np.clip(scales, 0, 63).astype(np.uint8)
    mn = np.clip(mins, 0, 63).astype(np.uint8)
    out = bytearray(12)
    for j in range(4):
        out[j] = int((sc[j] & 63) | ((sc[j + 4] >> 4) << 6))
        out[j + 4] = int((mn[j] & 63) | ((mn[j + 4] >> 4) << 6))
        out[j + 8] = int((sc[j + 4] & 0x0F) | ((mn[j + 4] & 0x0F) << 4))
    return bytes(out)


def _unpack_k_scales_mins(raw12: bytes) -> tuple[np.ndarray, np.ndarray]:
    """Unpack GGML's 12-byte K-quant scale/min encoding back into 8 scales & 8 mins."""
    b = np.frombuffer(raw12, dtype=np.uint8)
    sc = np.zeros(8, dtype=np.uint8)
    mn = np.zeros(8, dtype=np.uint8)
    for j in range(4):
        sc[j] = b[j] & 63
        mn[j] = b[j + 4] & 63
        sc[j + 4] = (b[j + 8] & 0x0F) | ((b[j] >> 6) << 4)
        mn[j + 4] = (b[j + 8] >> 4) | ((b[j + 4] >> 6) << 4)
    return sc, mn


def _quantize_q8_0(x: np.ndarray) -> bytes:
    arr = np.ascontiguousarray(x, dtype=np.float32).reshape(-1, 32)
    out = bytearray()
    for blk in arr:
        amax = float(np.max(np.abs(blk)))
        d = np.float16(amax / 127.0 if amax > 0.0 else 0.0)
        df = float(d)
        qs = np.clip(np.round(blk / df), -127, 127).astype(np.int8) if df > 0.0 else np.zeros(32, dtype=np.int8)
        out += struct.pack("<e", df)
        out += qs.tobytes()
    return bytes(out)


def _dequantize_q8_0(raw: bytes, n_elems: int) -> np.ndarray:
    n_blocks = n_elems // 32
    assert len(raw) == n_blocks * BLOCK_BYTES_Q8_0
    out = np.empty((n_blocks, 32), dtype=np.float32)
    for b in range(n_blocks):
        off = b * BLOCK_BYTES_Q8_0
        (d,) = struct.unpack_from("<e", raw, off)
        qs = np.frombuffer(raw, dtype=np.int8, count=32, offset=off + 2)
        out[b] = float(d) * qs.astype(np.float32)
    return out.reshape(n_elems)


def _quantize_q4_k(x: np.ndarray) -> bytes:
    arr = np.ascontiguousarray(x, dtype=np.float32).reshape(-1, 256)
    out = bytearray()
    for sb in arr:
        sub = sb.reshape(8, 32)
        mins_f = np.maximum(0.0, -np.min(sub, axis=1))
        spans = np.max(sub, axis=1) + mins_f
        scales_f = spans / 15.0
        d = np.float16(float(np.max(scales_f)) / 63.0 if float(np.max(scales_f)) > 0 else 0.0)
        dmin = np.float16(float(np.max(mins_f)) / 63.0 if float(np.max(mins_f)) > 0 else 0.0)
        df, mf = float(d), float(dmin)
        q_sc = np.clip(np.round(scales_f / df), 0, 63).astype(np.uint8) if df > 0 else np.zeros(8, dtype=np.uint8)
        q_mn = np.clip(np.round(mins_f / mf), 0, 63).astype(np.uint8) if mf > 0 else np.zeros(8, dtype=np.uint8)
        qs = bytearray(128)
        for j in range(0, 8, 2):
            s0, m0 = df * float(q_sc[j]), mf * float(q_mn[j])
            s1, m1 = df * float(q_sc[j + 1]), mf * float(q_mn[j + 1])
            q0 = np.clip(np.round((sub[j] + m0) / s0), 0, 15).astype(np.uint8) if s0 > 0 else np.zeros(32, dtype=np.uint8)
            q1 = np.clip(np.round((sub[j + 1] + m1) / s1), 0, 15).astype(np.uint8) if s1 > 0 else np.zeros(32, dtype=np.uint8)
            base = (j // 2) * 32
            qs[base : base + 32] = (q0 | (q1 << 4)).tobytes()
        out += struct.pack("<ee", df, mf)
        out += _pack_k_scales_mins(q_sc, q_mn)
        out += qs
    return bytes(out)


def _dequantize_q4_k(raw: bytes, n_elems: int) -> np.ndarray:
    n_blocks = n_elems // 256
    assert len(raw) == n_blocks * BLOCK_BYTES_Q4_K
    out = np.empty((n_blocks, 8, 32), dtype=np.float32)
    for b in range(n_blocks):
        off = b * BLOCK_BYTES_Q4_K
        df, mf = struct.unpack_from("<ee", raw, off)
        q_sc, q_mn = _unpack_k_scales_mins(raw[off + 4 : off + 16])
        qs = np.frombuffer(raw, dtype=np.uint8, count=128, offset=off + 16)
        for j in range(0, 8, 2):
            packed = qs[(j // 2) * 32 : (j // 2 + 1) * 32]
            out[b, j] = float(df) * float(q_sc[j]) * (packed & 0x0F).astype(np.float32) - float(mf) * float(q_mn[j])
            out[b, j + 1] = float(df) * float(q_sc[j + 1]) * (packed >> 4).astype(np.float32) - float(mf) * float(q_mn[j + 1])
    return out.reshape(n_elems)


def _quantize_q5_k(x: np.ndarray) -> bytes:
    arr = np.ascontiguousarray(x, dtype=np.float32).reshape(-1, 256)
    out = bytearray()
    for sb in arr:
        sub = sb.reshape(8, 32)
        mins_f = np.maximum(0.0, -np.min(sub, axis=1))
        spans = np.max(sub, axis=1) + mins_f
        scales_f = spans / 31.0
        d = np.float16(float(np.max(scales_f)) / 63.0 if float(np.max(scales_f)) > 0 else 0.0)
        dmin = np.float16(float(np.max(mins_f)) / 63.0 if float(np.max(mins_f)) > 0 else 0.0)
        df, mf = float(d), float(dmin)
        q_sc = np.clip(np.round(scales_f / df), 0, 63).astype(np.uint8) if df > 0 else np.zeros(8, dtype=np.uint8)
        q_mn = np.clip(np.round(mins_f / mf), 0, 63).astype(np.uint8) if mf > 0 else np.zeros(8, dtype=np.uint8)
        qh = np.zeros(32, dtype=np.uint8)
        qs = bytearray(128)
        for j in range(0, 8, 2):
            s0, m0 = df * float(q_sc[j]), mf * float(q_mn[j])
            s1, m1 = df * float(q_sc[j + 1]), mf * float(q_mn[j + 1])
            q0 = np.clip(np.round((sub[j] + m0) / s0), 0, 31).astype(np.uint8) if s0 > 0 else np.zeros(32, dtype=np.uint8)
            q1 = np.clip(np.round((sub[j + 1] + m1) / s1), 0, 31).astype(np.uint8) if s1 > 0 else np.zeros(32, dtype=np.uint8)
            qh |= ((q0 >> 4) & 1) << j
            qh |= ((q1 >> 4) & 1) << (j + 1)
            base = (j // 2) * 32
            qs[base : base + 32] = ((q0 & 0x0F) | ((q1 & 0x0F) << 4)).tobytes()
        out += struct.pack("<ee", df, mf)
        out += _pack_k_scales_mins(q_sc, q_mn)
        out += qh.tobytes()
        out += qs
    return bytes(out)


def _dequantize_q5_k(raw: bytes, n_elems: int) -> np.ndarray:
    n_blocks = n_elems // 256
    assert len(raw) == n_blocks * BLOCK_BYTES_Q5_K
    out = np.empty((n_blocks, 8, 32), dtype=np.float32)
    for b in range(n_blocks):
        off = b * BLOCK_BYTES_Q5_K
        df, mf = struct.unpack_from("<ee", raw, off)
        q_sc, q_mn = _unpack_k_scales_mins(raw[off + 4 : off + 16])
        qh = np.frombuffer(raw, dtype=np.uint8, count=32, offset=off + 16)
        qs = np.frombuffer(raw, dtype=np.uint8, count=128, offset=off + 48)
        for j in range(0, 8, 2):
            packed = qs[(j // 2) * 32 : (j // 2 + 1) * 32]
            hi0 = ((qh >> j) & 1) << 4
            hi1 = ((qh >> (j + 1)) & 1) << 4
            v0 = ((packed & 0x0F) | hi0).astype(np.float32)
            v1 = ((packed >> 4) | hi1).astype(np.float32)
            out[b, j] = float(df) * float(q_sc[j]) * v0 - float(mf) * float(q_mn[j])
            out[b, j + 1] = float(df) * float(q_sc[j + 1]) * v1 - float(mf) * float(q_mn[j + 1])
    return out.reshape(n_elems)


def _quantize_q6_k(x: np.ndarray) -> bytes:
    """Encode into GGML's canonical two-half 32-stride block_q6_K binary layout (ggml-quants.c)."""
    arr = np.ascontiguousarray(x, dtype=np.float32).reshape(-1, 256)
    out = bytearray()
    for sb in arr:
        sub = sb.reshape(16, 16)
        sub_amax = np.max(np.abs(sub), axis=1)
        scales_f = sub_amax / 31.0
        d = np.float16(float(np.max(scales_f)) / 127.0 if float(np.max(scales_f)) > 0 else 0.0)
        df = float(d)
        sc_i8 = np.clip(np.round(scales_f / df), -127, 127).astype(np.int8) if df > 0 else np.zeros(16, dtype=np.int8)
        q_all = np.zeros(256, dtype=np.uint8)
        for j in range(16):
            s = df * float(sc_i8[j])
            vals = np.clip(np.round(sub[j] / s) + 32, 0, 63).astype(np.uint8) if s != 0 else np.full(16, 32, dtype=np.uint8)
            q_all[j * 16 : (j + 1) * 16] = vals

        ql = np.zeros(128, dtype=np.uint8)
        qh = np.zeros(64, dtype=np.uint8)
        for half in range(2):
            h_q = q_all[half * 128 : (half + 1) * 128]
            q1, q2, q3, q4 = h_q[0:32], h_q[32:64], h_q[64:96], h_q[96:128]
            ql[half * 64 : half * 64 + 32] = (q1 & 0x0F) | ((q3 & 0x0F) << 4)
            ql[half * 64 + 32 : half * 64 + 64] = (q2 & 0x0F) | ((q4 & 0x0F) << 4)
            qh[half * 32 : (half + 1) * 32] = (
                ((q1 >> 4) & 3)
                | (((q2 >> 4) & 3) << 2)
                | (((q3 >> 4) & 3) << 4)
                | (((q4 >> 4) & 3) << 6)
            )
        out += ql.tobytes()
        out += qh.tobytes()
        out += sc_i8.tobytes()
        out += struct.pack("<e", df)
    return bytes(out)


def _dequantize_q6_k(raw: bytes, n_elems: int) -> np.ndarray:
    """Decode GGML's canonical two-half 32-stride block_q6_K binary layout (ggml-quants.c)."""
    n_blocks = n_elems // 256
    assert len(raw) == n_blocks * BLOCK_BYTES_Q6_K
    out = np.empty((n_blocks, 256), dtype=np.float32)
    for b in range(n_blocks):
        off = b * BLOCK_BYTES_Q6_K
        ql = np.frombuffer(raw, dtype=np.uint8, count=128, offset=off)
        qh = np.frombuffer(raw, dtype=np.uint8, count=64, offset=off + 128)
        sc_i8 = np.frombuffer(raw, dtype=np.int8, count=16, offset=off + 192).astype(np.float32)
        (df,) = struct.unpack_from("<e", raw, off + 208)
        for half in range(2):
            ql_h = ql[half * 64 : (half + 1) * 64]
            qh_h = qh[half * 32 : (half + 1) * 32]
            sc_h = sc_i8[half * 8 : (half + 1) * 8]
            q1 = ((ql_h[0:32] & 0x0F) | (((qh_h >> 0) & 3) << 4)).astype(np.int32) - 32
            q2 = ((ql_h[32:64] & 0x0F) | (((qh_h >> 2) & 3) << 4)).astype(np.int32) - 32
            q3 = ((ql_h[0:32] >> 4) | (((qh_h >> 4) & 3) << 4)).astype(np.int32) - 32
            q4 = ((ql_h[32:64] >> 4) | (((qh_h >> 6) & 3) << 4)).astype(np.int32) - 32
            is_idx = np.arange(32) // 16
            y = out[b, half * 128 : (half + 1) * 128]
            y[0:32] = float(df) * sc_h[is_idx + 0] * q1.astype(np.float32)
            y[32:64] = float(df) * sc_h[is_idx + 2] * q2.astype(np.float32)
            y[64:96] = float(df) * sc_h[is_idx + 4] * q3.astype(np.float32)
            y[96:128] = float(df) * sc_h[is_idx + 6] * q4.astype(np.float32)
    return out.reshape(n_elems)


@pytest.mark.parametrize(
    ("qtype", "quant_fn", "dequant_fn", "block_bytes", "max_rmse"),
    [
        ("Q4_K", _quantize_q4_k, _dequantize_q4_k, BLOCK_BYTES_Q4_K, 0.06),
        ("Q5_K", _quantize_q5_k, _dequantize_q5_k, BLOCK_BYTES_Q5_K, 0.03),
        ("Q6_K", _quantize_q6_k, _dequantize_q6_k, BLOCK_BYTES_Q6_K, 0.015),
        ("Q8_0", _quantize_q8_0, _dequantize_q8_0, BLOCK_BYTES_Q8_0, 0.005),
    ],
)
def test_gguf_cpu_quantize_dequantize_bit_exact_roundtrip(
    qtype: str,
    quant_fn,
    dequant_fn,
    block_bytes: int,
    max_rmse: float,
) -> None:
    """Verify bit-exact determinism, GGML block layout, RMSE bounds, and gguf/libggml parity."""
    rng = np.random.default_rng(20261226)
    w = (rng.standard_normal((8, 256)) * 0.4).astype(np.float32)
    flat = w.reshape(-1)

    q1 = quant_fn(flat)
    q2 = quant_fn(flat)
    # 1. Bit-exact deterministic re-emission (required by DigestVerifiedRecipeHandle §4.2)
    assert q1 == q2
    assert hashlib.sha256(q1).hexdigest() == hashlib.sha256(q2).hexdigest()

    # 2. Exact GGML binary block byte size
    elems_per_block = 32 if qtype == "Q8_0" else 256
    expected_bytes = (flat.size // elems_per_block) * block_bytes
    assert len(q1) == expected_bytes

    # 3. Dequantize roundtrip accuracy & zero NaN/Inf
    deq = dequant_fn(q1, flat.size).reshape(w.shape)
    assert np.all(np.isfinite(deq))
    rmse = float(np.sqrt(np.mean((w - deq) ** 2)))
    assert rmse < max_rmse, f"{qtype} RMSE {rmse:.6f} exceeded {max_rmse}"

    # 4. Cross-verify binary layout against production gguf.quants.dequantize when gguf is installed
    try:
        gguf_mod = ensure_gguf_py()
    except ImportError:
        gguf_mod = None
    if gguf_mod is not None:
        qenum = getattr(gguf_mod.GGMLQuantizationType, qtype)
        raw_u8 = np.frombuffer(q1, dtype=np.uint8)
        gguf_deq = gguf_mod.quants.dequantize(raw_u8, qenum).reshape(w.shape).astype(np.float32)
        np.testing.assert_allclose(deq, gguf_deq, rtol=1e-5, atol=1e-5)

    # 5. Live libggml.so roundtrip byte-size, determinism & gguf dequant accuracy when installed
    try:
        bridge = load_libggml()
    except FileNotFoundError:
        bridge = None
    if bridge is not None:
        lib_q1 = bridge.quantize_row_f32(qtype, w)
        lib_q2 = bridge.quantize_row_f32(qtype, w)
        assert lib_q1 == lib_q2
        assert len(lib_q1) == expected_bytes
        if gguf_mod is not None:
            qenum = getattr(gguf_mod.GGMLQuantizationType, qtype)
            lib_deq = gguf_mod.quants.dequantize(
                np.frombuffer(lib_q1, dtype=np.uint8), qenum
            ).reshape(w.shape)
            lib_rmse = float(np.sqrt(np.mean((w - lib_deq.astype(np.float32)) ** 2)))
            assert lib_rmse < max_rmse


def test_gguf_roundtrip_error_decreases_monotonically_with_precision() -> None:
    """Higher bit-width GGUF formats (Q4_K -> Q5_K -> Q6_K -> Q8_0) strictly reduce reconstruction RMSE."""
    rng = np.random.default_rng(99)
    w = (rng.standard_normal(2048) * 0.5).astype(np.float32)
    rmse_q4 = float(np.sqrt(np.mean((w - _dequantize_q4_k(_quantize_q4_k(w), w.size)) ** 2)))
    rmse_q5 = float(np.sqrt(np.mean((w - _dequantize_q5_k(_quantize_q5_k(w), w.size)) ** 2)))
    rmse_q6 = float(np.sqrt(np.mean((w - _dequantize_q6_k(_quantize_q6_k(w), w.size)) ** 2)))
    rmse_q8 = float(np.sqrt(np.mean((w - _dequantize_q8_0(_quantize_q8_0(w), w.size)) ** 2)))
    assert rmse_q8 < rmse_q6 < rmse_q5 < rmse_q4


def test_gguf_audit_and_cast_bf16_rejects_non_finite_values() -> None:
    """audit_and_cast_bf16 must fail closed on NaN/Inf dequantized tensors."""
    pytest.importorskip("torch")
    bad = np.array([1.0, float("nan"), -0.5, 0.25], dtype=np.float32)
    with pytest.raises(GateIntegrityError):
        audit_and_cast_bf16("blk.0.attn_q.weight", bad)


def test_gguf_imatrix_and_llama_qk_permutation_bit_exact_roundtrips(tmp_path: Path) -> None:
    """Verify legacy .dat imatrix serialization and Llama QK RoPE permutation roundtrip bit-for-bit."""
    rng = np.random.default_rng(314)
    hess = {
        "model.layers.0.self_attn.q_proj.weight": np.abs(rng.standard_normal(64)).astype(np.float32) + 0.01,
        "model.layers.0.mlp.down_proj.weight": np.abs(rng.standard_normal(128)).astype(np.float32) + 0.01,
    }
    imat_path = write_gguf_imatrix(hess, tmp_path / "imatrix.dat")
    loaded = read_gguf_imatrix(imat_path)
    np.testing.assert_array_equal(loaded["blk.0.attn_q.weight"], hess["model.layers.0.self_attn.q_proj.weight"])
    np.testing.assert_array_equal(loaded["blk.0.ffn_down.weight"], hess["model.layers.0.mlp.down_proj.weight"])

    w_q = rng.standard_normal((32, 64)).astype(np.float32)
    perm = permute_llama_qk(w_q, n_heads=4, head_dim=8)
    unperm = unpermute_llama_qk(perm, n_heads=4, head_dim=8)
    np.testing.assert_array_equal(unperm, w_q)
