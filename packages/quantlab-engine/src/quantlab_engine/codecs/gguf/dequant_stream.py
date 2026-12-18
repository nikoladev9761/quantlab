"""Streaming GGUF dequantization and SHA-256 verification utilities (§3.4, §4.2)."""

from __future__ import annotations

import hashlib
import os
import re
import struct
import sys
from collections.abc import Iterator, Mapping
from pathlib import Path
from typing import Any

import numpy as np
from quantlab_core.ir import GateIntegrityError, ModelTopology
from quantlab_core.ports import LayerWeightBatch

_BLK_RE = re.compile(r"^blk\.(\d+)\.(.+)$")

_GGUF_TO_HF_LAYER: dict[str, str] = {
    "attn_q.weight": "self_attn.q_proj.weight",
    "attn_q.bias": "self_attn.q_proj.bias",
    "attn_q_norm.weight": "self_attn.q_norm.weight",
    "attn_q_norm.bias": "self_attn.q_norm.bias",
    "attn_k.weight": "self_attn.k_proj.weight",
    "attn_k.bias": "self_attn.k_proj.bias",
    "attn_k_norm.weight": "self_attn.k_norm.weight",
    "attn_k_norm.bias": "self_attn.k_norm.bias",
    "attn_v.weight": "self_attn.v_proj.weight",
    "attn_v.bias": "self_attn.v_proj.bias",
    "attn_output.weight": "self_attn.o_proj.weight",
    "attn_output.bias": "self_attn.o_proj.bias",
    "attn_norm.weight": "input_layernorm.weight",
    "attn_norm.bias": "input_layernorm.bias",
    "ffn_gate.weight": "mlp.gate_proj.weight",
    "ffn_up.weight": "mlp.up_proj.weight",
    "ffn_down.weight": "mlp.down_proj.weight",
    "ffn_norm.weight": "post_attention_layernorm.weight",
}
_HF_TO_GGUF_LAYER: dict[str, str] = {v: k for k, v in _GGUF_TO_HF_LAYER.items()}

_GGUF_TO_HF_GLOBAL: dict[str, str] = {
    "token_embd.weight": "model.embed_tokens.weight",
    "output_norm.weight": "model.norm.weight",
    "output.weight": "lm_head.weight",
}


def hf_to_gguf_tensor_name(hf_name: str, tie_word_embeddings: bool = False) -> str | None:
    """Map HF safetensors tensor name to canonical GGUF tensor name."""
    if hf_name == "model.embed_tokens.weight":
        return "token_embd.weight"
    if hf_name == "model.norm.weight":
        return "output_norm.weight"
    if hf_name == "lm_head.weight":
        return None if tie_word_embeddings else "output.weight"
    m = re.match(r"^(?:model\.)?(?:language_model\.(?:model\.)?)?layers\.(\d+)\.(.+)$", hf_name)
    if m:
        lid, rest = m.group(1), m.group(2)
        mapped = _HF_TO_GGUF_LAYER.get(rest)
        if mapped:
            return f"blk.{lid}.{mapped}"
    return None


def write_gguf_imatrix(
    diag_hessian: Mapping[str, Any],
    out_path: Path,
    *,
    tie_word_embeddings: bool = False,
    hf_to_gguf: Mapping[str, str] | None = None,
    dataset_name: str = "quantlab-calibration",
) -> Path:
    """Serialize profiler diag_hessian into llama.cpp legacy .dat imatrix binary format (F-11)."""
    entries: list[tuple[bytes, np.ndarray]] = []
    seen_names: set[str] = set()
    for raw_name in sorted(diag_hessian.keys()):
        gname = (hf_to_gguf or {}).get(raw_name) or hf_to_gguf_tensor_name(
            raw_name, tie_word_embeddings=tie_word_embeddings
        )
        if not gname or gname in seen_names:
            continue
        arr = np.asarray(diag_hessian[raw_name], dtype=np.float32).reshape(-1)
        if arr.size == 0:
            continue
        arr = np.nan_to_num(arr, nan=1.0, posinf=1e6, neginf=1e-8)
        arr = np.clip(arr, 1e-8, None).astype(np.float32, copy=False)
        name_bytes = gname.encode("utf-8")
        if len(name_bytes) > 512:
            continue
        seen_names.add(gname)
        entries.append((name_bytes, arr))

    out_path.parent.mkdir(parents=True, exist_ok=True)
    part_path = out_path.with_name(f".{out_path.name}.part")
    ds_bytes = dataset_name.encode("utf-8")[:256]
    with part_path.open("wb") as fh:
        fh.write(struct.pack("<i", len(entries)))
        for name_bytes, arr in entries:
            fh.write(struct.pack("<i", len(name_bytes)))
            fh.write(name_bytes)
            fh.write(struct.pack("<ii", 1, int(arr.size)))
            fh.write(arr.tobytes())
        fh.write(struct.pack("<ii", 1, len(ds_bytes)))
        fh.write(ds_bytes)
        fh.flush()
        os.fsync(fh.fileno())
    part_path.replace(out_path)
    return out_path


def read_gguf_imatrix(imatrix_path: Path) -> dict[str, np.ndarray]:
    """Read entries from a legacy .dat imatrix binary written by write_gguf_imatrix."""
    raw = imatrix_path.read_bytes()
    off = 0
    (n_entries,) = struct.unpack_from("<i", raw, off)
    off += 4
    out: dict[str, np.ndarray] = {}
    for _ in range(max(0, n_entries)):
        (nlen,) = struct.unpack_from("<i", raw, off)
        off += 4
        name = raw[off : off + nlen].decode("utf-8")
        off += nlen
        _ncall, nval = struct.unpack_from("<ii", raw, off)
        off += 8
        vals = np.frombuffer(raw, dtype=np.float32, count=nval, offset=off).copy()
        off += 4 * nval
        out[name] = vals
    return out


def ensure_gguf_py() -> Any:
    """Import gguf-py bundled in QUANTLAB_LLAMA_DIR or installed environment."""
    llama_dir = Path(os.environ.get("QUANTLAB_LLAMA_DIR", "/opt/llama.cpp"))
    gguf_py = llama_dir / "gguf-py"
    if gguf_py.exists() and str(gguf_py) not in sys.path:
        sys.path.insert(0, str(gguf_py))
    import gguf  # type: ignore[import-not-found]

    return gguf


def gguf_tensor_name_to_hf(gguf_name: str) -> tuple[str, str]:
    """Map GGUF tensor name to (group_key, hf_tensor_name)."""
    if gguf_name in _GGUF_TO_HF_GLOBAL:
        hf_name = _GGUF_TO_HF_GLOBAL[gguf_name]
        gkey = "embed" if gguf_name == "token_embd.weight" else "tail"
        return gkey, hf_name
    m = _BLK_RE.match(gguf_name)
    if m:
        layer_idx = int(m.group(1))
        suffix = m.group(2)
        hf_suffix = _GGUF_TO_HF_LAYER.get(suffix, suffix)
        return f"layer.{layer_idx:04d}", f"model.layers.{layer_idx}.{hf_suffix}"
    return "other", gguf_name


def unpermute_llama_qk(arr: np.ndarray, n_heads: int, head_dim: int) -> np.ndarray:
    """Inverse LlamaModel.permute for non-NeoX GGUF models (llama/mistral/mixtral)."""
    orig_shape = arr.shape
    return (
        arr.reshape(n_heads, head_dim // 2, 2, *orig_shape[1:])
        .swapaxes(1, 2)
        .reshape(orig_shape)
    )


def permute_llama_qk(arr: np.ndarray, n_heads: int, head_dim: int) -> np.ndarray:
    """Forward LlamaModel.permute matching convert_hf_to_gguf.py."""
    orig_shape = arr.shape
    return (
        arr.reshape(n_heads, 2, head_dim // 2, *orig_shape[1:])
        .swapaxes(1, 2)
        .reshape(orig_shape)
    )


def audit_and_cast_bf16(name: str, arr: np.ndarray) -> Any:
    """Assert finite dequantized weights (zero NaN/Inf/bad ULP) and convert to torch.bfloat16."""
    import torch

    if not np.isfinite(arr).all():
        raise GateIntegrityError(f"Non-finite values in dequantized GGUF tensor '{name}'")
    return torch.from_numpy(np.ascontiguousarray(arr, dtype=np.float32)).to(torch.bfloat16)


def inspect_gguf_tensor_digests(gguf_path: Path) -> tuple[dict[str, str], dict[str, str]]:
    """Read compressed tensor SHA-256 digests and GGML tensor type names from a GGUF file."""
    gguf = ensure_gguf_py()
    reader = gguf.GGUFReader(str(gguf_path), "r")
    digests: dict[str, str] = {}
    qtypes: dict[str, str] = {}
    for t in reader.tensors:
        raw_bytes = bytes(t.data)
        h = hashlib.sha256()
        t_shape = tuple(int(x) for x in t.shape)
        h.update(f"{t.tensor_type.name}:{t_shape}:".encode())
        h.update(raw_bytes)
        digests[t.name] = h.hexdigest()
        qtypes[t.name] = t.tensor_type.name
    return digests, qtypes


def assert_gguf_matches_digests(gguf_path: Path, expected_digests: dict[str, str]) -> None:
    """Assert every tensor in gguf_path matches expected per-tensor compressed SHA-256 digests."""
    actual_digests, _ = inspect_gguf_tensor_digests(gguf_path)
    for name, exp in expected_digests.items():
        act = actual_digests.get(name)
        if act != exp:
            raise GateIntegrityError(
                f"GGUF compressed tensor digest drift on '{name}': expected {exp[:16]}, got {str(act)[:16]}"
            )


def stream_gguf_dequant_layers(
    gguf_path: Path,
    topo: ModelTopology,
) -> Iterator[LayerWeightBatch]:
    """Stream dequantized working-dtype BF16 layers 1 layer at a time from GGUF (0 whole-model RAM buffer)."""
    import torch

    gguf = ensure_gguf_py()
    reader = gguf.GGUFReader(str(gguf_path), "r")
    needs_unpermute = topo.arch.arch_family in ("llama", "mistral", "mixtral")

    # Pass 1: group lightweight tensor metadata handles only (zero dequantization / zero RAM bloat)
    grouped_refs: dict[str, list[tuple[str, Any]]] = {}
    for t in reader.tensors:
        gkey, hf_name = gguf_tensor_name_to_hf(t.name)
        grouped_refs.setdefault(gkey, []).append((hf_name, t))

    ordered_keys = (
        (["embed"] if "embed" in grouped_refs else [])
        + sorted(k for k in grouped_refs if k.startswith("layer."))
        + (["tail"] if "tail" in grouped_refs else [])
        + (["other"] if "other" in grouped_refs else [])
    )

    # Pass 2: dequantize and yield strictly ONE layer group at a time (~400 MiB peak on 13B vs ~26 GiB)
    for gkey in ordered_keys:
        layer_tensors: dict[str, Any] = {}
        layer_sha: dict[str, str] = {}
        for hf_name, t in grouped_refs[gkey]:
            if t.tensor_type in (
                gguf.GGMLQuantizationType.F32,
                gguf.GGMLQuantizationType.F16,
                gguf.GGMLQuantizationType.BF16,
            ):
                if t.tensor_type == gguf.GGMLQuantizationType.BF16:
                    arr = (
                        torch.from_numpy(np.array(t.data, copy=True))
                        .view(torch.bfloat16)
                        .float()
                        .numpy()
                    )
                else:
                    arr = np.array(t.data, dtype=np.float32, copy=True)
            else:
                arr = gguf.quants.dequantize(t.data, t.tensor_type).astype(np.float32, copy=False)

            if needs_unpermute:
                if hf_name.endswith(("q_proj.weight", "q_proj.bias")):
                    arr = unpermute_llama_qk(arr, topo.arch.num_attention_heads, topo.arch.head_dim)
                elif hf_name.endswith(("k_proj.weight", "k_proj.bias")):
                    arr = unpermute_llama_qk(arr, topo.arch.num_key_value_heads, topo.arch.head_dim)

            h = hashlib.sha256()
            t_shape = tuple(int(x) for x in t.shape)
            h.update(f"{t.tensor_type.name}:{t_shape}:".encode())
            h.update(bytes(t.data))

            layer_tensors[hf_name] = audit_and_cast_bf16(hf_name, arr)
            layer_sha[t.name] = h.hexdigest()
            del arr

        yield LayerWeightBatch(
            layer_name=gkey,
            tensors=layer_tensors,
            compressed_sha256=layer_sha,
        )
