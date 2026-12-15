"""Client wrapper for in-tree quantlab-gguf-streamer (0 B base-bf16.gguf on disk)."""

from __future__ import annotations

import base64
import json
import os
import shutil
import struct
import subprocess
import sys
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
from quantlab_core.ir.recipe import assert_min_bits_per_weight

_DTYPE_SIZE_MAP = {
    "F64": 8,
    "F32": 4,
    "BF16": 2,
    "F16": 2,
    "F8_E4M3": 1,
    "F8_E5M2": 1,
    "U8": 1,
    "I8": 1,
}


@dataclass(frozen=True)
class SafetensorsTensorSlice:
    shard: str
    data_offset: int
    byte_length: int
    src_dtype: str
    shape: tuple[int, ...]


def _index_safetensors_headers(model_dir: Path) -> dict[str, SafetensorsTensorSlice]:
    """Read only 8-byte header lengths + JSON headers from safetensors shards (0 B weights loaded)."""
    index: dict[str, SafetensorsTensorSlice] = {}
    for st_path in sorted(model_dir.glob("*.safetensors")):
        with st_path.open("rb") as f:
            header_len_bytes = f.read(8)
            if len(header_len_bytes) != 8:
                continue
            header_len = struct.unpack("<Q", header_len_bytes)[0]
            header = json.loads(f.read(header_len).decode("utf-8"))
        data_base = 8 + header_len
        for name, meta in header.items():
            if name == "__metadata__":
                continue
            start, end = meta["data_offsets"]
            index[name] = SafetensorsTensorSlice(
                shard=str(st_path),
                data_offset=data_base + int(start),
                byte_length=int(end) - int(start),
                src_dtype=str(meta["dtype"]),
                shape=tuple(int(d) for d in meta["shape"]),
            )
    return index


def _llama_dir() -> Path:
    return Path(os.environ.get("QUANTLAB_LLAMA_DIR", "/opt/llama.cpp"))


def _ensure_llama_python_imports() -> tuple[Any, Any, Any, Any]:
    llama_dir = _llama_dir()
    gguf_py = llama_dir / "gguf-py"
    for p in (str(gguf_py), str(llama_dir)):
        if p not in sys.path:
            sys.path.insert(0, p)

    import gguf  # type: ignore[import-not-found]
    from conversion import (  # type: ignore[import-not-found]
        ModelBase,
        ModelType,
        get_model_architecture,
        get_model_class,
    )

    return gguf, ModelBase, ModelType, (get_model_architecture, get_model_class)


def _ggml_qtype_to_manifest_dtype(qtype: Any, gguf: Any) -> str:
    mapping = {
        gguf.GGMLQuantizationType.F32: "F32",
        gguf.GGMLQuantizationType.BF16: "BF16",
        gguf.GGMLQuantizationType.F16: "F16",
        gguf.GGMLQuantizationType.F8_E4M3: "F8_E4M3",
    }
    if qtype not in mapping:
        raise ValueError(f"Unsupported base GGUF tensor dtype for streaming: {qtype}")
    return mapping[qtype]


def build_header_and_manifest(
    model_dir: Path,
    out_header_gguf: Path,
    out_manifest_json: Path,
    *,
    outtype: str = "bf16",
) -> dict[str, Any]:
    """Generate a metadata-only header.gguf + safetensors shard manifest without writing weights."""
    gguf, ModelBase, ModelType, (get_model_architecture, get_model_class) = _ensure_llama_python_imports()

    ftype_map = {
        "bf16": gguf.LlamaFileType.MOSTLY_BF16,
        "f16": gguf.LlamaFileType.MOSTLY_F16,
        "f32": gguf.LlamaFileType.ALL_F32,
        "auto": gguf.LlamaFileType.GUESSED,
    }
    if outtype not in ftype_map:
        raise ValueError(f"Unsupported base outtype: {outtype}")

    st_index = _index_safetensors_headers(model_dir)
    if not st_index:
        raise FileNotFoundError(f"No .safetensors files found in {model_dir}")

    hparams = ModelBase.load_hparams(model_dir, is_mistral_format=False)
    model_arch = get_model_architecture(hparams, ModelType.TEXT)
    model_class = get_model_class(model_arch, mmproj=False)

    instance = model_class(
        model_dir,
        ftype_map[outtype],
        out_header_gguf,
        dry_run=False,
        eager=False,
    )

    # Track HF tensor -> GGUF tensor mapping and any Q/K RoPE permutation via modify_tensors
    gguf_to_hf: dict[str, dict[str, Any]] = {}
    orig_modify = instance.modify_tensors
    undo_permute = bool(getattr(instance, "undo_permute", False))
    n_head = None
    n_kv_head = None
    if undo_permute:
        n_head = instance.find_hparam(["n_heads", "num_attention_heads"], optional=True)
        n_kv_head = instance.find_hparam(["n_kv_heads", "num_key_value_heads"], optional=True)

    inline_candidates: dict[str, Any] = {}

    def tracked_modify_tensors(data_torch: Any, name: str, bid: int | None):
        results = list(orig_modify(data_torch, name, bid))
        for new_name, out_tensor in results:
            if name in st_index:
                st = st_index[name]
                expected_elems = 1
                for d in st.shape:
                    expected_elems *= d
                actual_elems = int(out_tensor.numel())
                if actual_elems == expected_elems:
                    transform = "none"
                    perm_heads = 0
                    if undo_permute and name.endswith(("q_proj.weight", "q_proj.bias")) and n_head:
                        transform = "rope_qk"
                        perm_heads = int(n_head)
                    elif undo_permute and name.endswith(("k_proj.weight", "k_proj.bias")) and (n_kv_head or n_head):
                        transform = "rope_qk"
                        perm_heads = int(n_kv_head or n_head)
                    gguf_to_hf[new_name] = {
                        "hf_name": name,
                        "st": st,
                        "transform": transform,
                        "n_head": perm_heads,
                    }
                    continue
            inline_candidates[new_name] = out_tensor
        return results

    instance.modify_tensors = tracked_modify_tensors
    orig_extra = instance.generate_extra_tensors

    def tracked_extra_tensors():
        for new_name, out_tensor in orig_extra():
            inline_candidates[new_name] = out_tensor
            yield (new_name, out_tensor)

    instance.generate_extra_tensors = tracked_extra_tensors

    # Header-only metadata stub: avoids eagerly materializing 14–140 GiB of weights inside
    # llama.cpp's prepare_tensors() / gguf.quants.quantize() / gguf_writer.tensors!
    class _MetaTensorStub:
        __slots__ = ("dtype", "nbytes", "shape")

        def __init__(self, shape: tuple[int, ...], dtype: np.dtype[Any], nbytes: int) -> None:
            self.shape = shape
            self.dtype = dtype
            self.nbytes = nbytes

        def byteswap(self, inplace: bool = False) -> _MetaTensorStub:
            _ = inplace
            return self

    orig_add_tensor = instance.gguf_writer.add_tensor

    def header_only_add_tensor(
        name: str,
        tensor: Any,
        raw_shape: Any = None,
        raw_dtype: Any = None,
        tensor_endianess: Any = None,
    ) -> None:
        _ = tensor_endianess
        if instance.gguf_writer.tensor_filter is not None and not instance.gguf_writer.tensor_filter(name):
            return
        shape = raw_shape if raw_shape is not None else tensor.shape
        instance.gguf_writer.add_tensor_info(name, shape, tensor.dtype, int(tensor.nbytes), raw_dtype=raw_dtype)

    orig_gguf_quantize = gguf.quants.quantize

    def lazy_meta_quantize(data: Any, qtype: Any) -> Any:
        raw_shape = tuple(int(d) for d in data.shape)
        n_elems = 1
        for d in raw_shape:
            n_elems *= d
        if qtype == gguf.GGMLQuantizationType.F32:
            return _MetaTensorStub(raw_shape, np.dtype(np.float32), n_elems * 4)
        if qtype == gguf.GGMLQuantizationType.F16:
            return _MetaTensorStub(raw_shape, np.dtype(np.float16), n_elems * 2)
        if qtype == gguf.GGMLQuantizationType.BF16:
            byte_shape = (*raw_shape[:-1], raw_shape[-1] * 2) if raw_shape else (2,)
            return _MetaTensorStub(byte_shape, np.dtype(np.uint8), n_elems * 2)
        if qtype == gguf.GGMLQuantizationType.F8_E4M3:
            return _MetaTensorStub(raw_shape, np.dtype(np.uint8), n_elems)
        return orig_gguf_quantize(data, qtype)

    instance.gguf_writer.add_tensor = header_only_add_tensor
    gguf.quants.quantize = lazy_meta_quantize
    try:
        # Prepare tensors & metadata purely lazily (0 B weight payload loaded or retained in RAM)
        instance.prepare_tensors()
    finally:
        gguf.quants.quantize = orig_gguf_quantize
        instance.gguf_writer.add_tensor = orig_add_tensor
    instance.prepare_metadata(vocab_only=False)

    out_header_gguf.parent.mkdir(parents=True, exist_ok=True)
    instance.gguf_writer.write_header_to_file(path=out_header_gguf)
    instance.gguf_writer.write_kv_data_to_file()
    instance.gguf_writer.write_ti_data_to_file()
    for fout in instance.gguf_writer.fout or ():
        instance.gguf_writer.write_padding(fout, fout.tell())
    instance.gguf_writer.close()

    manifest_tensors: list[dict[str, Any]] = []
    for shard_dict in instance.gguf_writer.tensors:
        for gguf_name, ti in shard_dict.items():
            dst_dtype = _ggml_qtype_to_manifest_dtype(ti.dtype, gguf)
            if gguf_name in gguf_to_hf:
                rec = gguf_to_hf[gguf_name]
                st: SafetensorsTensorSlice = rec["st"]
                manifest_tensors.append(
                    {
                        "gguf_name": gguf_name,
                        "kind": "safetensors",
                        "shard": st.shard,
                        "data_offset": st.data_offset,
                        "byte_length": st.byte_length,
                        "src_dtype": st.src_dtype,
                        "dst_dtype": dst_dtype,
                        "shape": list(st.shape),
                        "transform": rec["transform"],
                        "n_head": rec["n_head"],
                    }
                )
            elif gguf_name in inline_candidates:
                tensor_obj = inline_candidates[gguf_name]
                # Evaluate tiny generated tensors (e.g. rope_freqs.weight) directly in RAM
                from conversion.base import LazyTorchTensor  # type: ignore[import-not-found]
                eager_t = LazyTorchTensor.to_eager(tensor_obj)
                if dst_dtype == "F32":
                    arr = eager_t.to(dtype=eager_t.dtype if str(eager_t.dtype) == "torch.float32" else __import__("torch").float32).contiguous().cpu().numpy().astype(np.float32, copy=False)
                    raw_bytes = arr.tobytes()
                elif dst_dtype == "BF16":
                    import torch
                    raw_bytes = eager_t.to(dtype=torch.bfloat16).contiguous().view(torch.uint16).cpu().numpy().tobytes()
                elif dst_dtype == "F16":
                    import torch
                    raw_bytes = eager_t.to(dtype=torch.float16).contiguous().cpu().numpy().tobytes()
                else:
                    raise ValueError(f"Unsupported inline dst_dtype {dst_dtype} for {gguf_name}")
                if len(raw_bytes) > 8 * 1024 * 1024:
                    raise RuntimeError(f"Refusing to inline large tensor {gguf_name} ({len(raw_bytes)} bytes)")
                manifest_tensors.append(
                    {
                        "gguf_name": gguf_name,
                        "kind": "inline_b64",
                        "dst_dtype": dst_dtype,
                        "data_b64": base64.b64encode(raw_bytes).decode("ascii"),
                    }
                )
            else:
                raise RuntimeError(f"GGUF tensor '{gguf_name}' has no safetensors or inline mapping")

    manifest_payload = {
        "model_dir": str(model_dir),
        "arch": model_arch,
        "tensors": manifest_tensors,
    }
    out_manifest_json.parent.mkdir(parents=True, exist_ok=True)
    out_manifest_json.write_text(json.dumps(manifest_payload), encoding="utf-8")
    hf_to_gguf = {rec["hf_name"]: gname for gname, rec in gguf_to_hf.items()}
    return {
        "header_bytes": out_header_gguf.stat().st_size,
        "tensor_count": len(manifest_tensors),
        "arch": model_arch,
        "hf_to_gguf": hf_to_gguf,
    }


_GGML_TENSOR_TYPE_TO_OPTION: dict[str, str] = {
    "Q4_K": "Q4_K_S",
    "Q5_K": "Q5_K_S",
    "Q6_K": "Q6_K",
    "Q8_0": "Q8_0",
    "Q4_0": "Q4_K_S",
    "Q4_1": "Q4_K_S",
    "Q5_0": "Q5_K_S",
    "Q5_1": "Q5_K_S",
    "IQ4_NL": "Q4_K_S",
    "IQ4_XS": "Q4_K_S",
    "F16": "Q8_0",
    "BF16": "Q8_0",
    "F32": "Q8_0",
}


def _assert_ggml_tensor_type_floor(ttype: str, *, test_mode: bool = False) -> None:
    mapped = _GGML_TENSOR_TYPE_TO_OPTION.get(ttype.strip().upper(), ttype)
    assert_min_bits_per_weight(mapped, test_mode=test_mode)


def stream_quantize_gguf(
    model_dir: Path,
    out_gguf: Path,
    ftype: str,
    *,
    imatrix: Path | None = None,
    tensor_types: list[str] | None = None,
    output_tensor_type: str | None = None,
    token_embedding_type: str | None = None,
    threads: int | None = None,
    test_mode: bool = False,
) -> Path:
    """Stream HF safetensors directly into a quantized GGUF via quantlab-gguf-streamer (0 B base-bf16.gguf)."""
    assert_min_bits_per_weight(ftype, test_mode=test_mode)
    if output_tensor_type:
        _assert_ggml_tensor_type_floor(output_tensor_type, test_mode=test_mode)
    if token_embedding_type:
        _assert_ggml_tensor_type_floor(token_embedding_type, test_mode=test_mode)
    for spec in tensor_types or []:
        if "=" in spec:
            _, ttype = spec.split("=", 1)
            _assert_ggml_tensor_type_floor(ttype, test_mode=test_mode)

    streamer_bin = shutil.which("quantlab-gguf-streamer") or str(_llama_dir() / "bin" / "quantlab-gguf-streamer")
    if not Path(streamer_bin).exists():
        raise FileNotFoundError(f"quantlab-gguf-streamer binary not found at {streamer_bin}")

    qt_tmp = Path("/tmp/quantlab")
    tmp_root = qt_tmp if (qt_tmp.exists() and os.access(qt_tmp, os.W_OK)) else Path(tempfile.gettempdir())
    with tempfile.TemporaryDirectory(prefix="ql-gguf-", dir=str(tmp_root)) as tmpdir_str:
        tmpdir = Path(tmpdir_str)
        header_path = tmpdir / "header.gguf"
        manifest_path = tmpdir / "manifest.json"
        build_header_and_manifest(model_dir, header_path, manifest_path, outtype="bf16")

        out_gguf.parent.mkdir(parents=True, exist_ok=True)
        cmd = [
            streamer_bin,
            "--header",
            str(header_path),
            "--manifest",
            str(manifest_path),
            "--output",
            str(out_gguf),
            "--ftype",
            ftype,
        ]
        if imatrix is not None:
            cmd.extend(["--imatrix", str(imatrix)])
        if output_tensor_type:
            cmd.extend(["--output-tensor-type", output_tensor_type])
        if token_embedding_type:
            cmd.extend(["--token-embedding-type", token_embedding_type])
        if threads is not None:
            cmd.extend(["--threads", str(threads)])
        for tt in tensor_types or []:
            cmd.extend(["--tensor-type", tt])
        if test_mode:
            cmd.append("--allow-sub4-test-only")

        proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
        if proc.returncode != 0:
            raise RuntimeError(
                f"quantlab-gguf-streamer failed (rc={proc.returncode}):\n{proc.stderr}\n{proc.stdout}"
            )
    return out_gguf
