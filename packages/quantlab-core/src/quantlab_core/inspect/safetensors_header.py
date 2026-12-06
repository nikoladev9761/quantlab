"""Header-only safetensors parser (zero torch, zero tensor mmap faults)."""

from __future__ import annotations

import json
import math
import re
import struct
from pathlib import Path

from quantlab_core.ir.topology import TensorMetadata

DTYPE_SIZE_BYTES: dict[str, int] = {
    "BOOL": 1,
    "U8": 1,
    "I8": 1,
    "F8_E4M3": 1,
    "F8_E5M2": 1,
    "I16": 2,
    "U16": 2,
    "F16": 2,
    "BF16": 2,
    "I32": 4,
    "U32": 4,
    "F32": 4,
    "I64": 8,
    "U64": 8,
    "F64": 8,
}

_LAYER_INDEX_RE = re.compile(r"(?:^|\.)(?:layers|h|blocks)\.(\d+)\.")


def read_single_safetensors_header(path: Path) -> dict[str, dict[str, object]]:
    """Read ONLY the 8-byte uint64 header length and JSON header from one safetensors file."""
    with path.open("rb") as fh:
        raw_len = fh.read(8)
        if len(raw_len) != 8:
            raise ValueError(f"Invalid safetensors header in {path}")
        (header_len,) = struct.unpack("<Q", raw_len)
        if header_len <= 0 or header_len > 256 * 1024 * 1024:
            raise ValueError(f"Suspicious safetensors header length {header_len} in {path}")
        header_bytes = fh.read(header_len)
        if len(header_bytes) != header_len:
            raise ValueError(f"Truncated safetensors header in {path}")
    parsed = json.loads(header_bytes.decode("utf-8"))
    if not isinstance(parsed, dict):
        raise TypeError(f"Malformed safetensors JSON header in {path}")
    return {k: v for k, v in parsed.items() if k != "__metadata__"}


def list_safetensors_shards(model_dir: Path) -> list[Path]:
    """Resolve safetensors shards using index.json when present or sorted *.safetensors."""
    index_path = model_dir / "model.safetensors.index.json"
    if index_path.exists():
        index_data = json.loads(index_path.read_text(encoding="utf-8"))
        weight_map = index_data.get("weight_map", {})
        shard_names = sorted(set(weight_map.values()))
        shards = [model_dir / name for name in shard_names]
        missing = [str(s) for s in shards if not s.exists()]
        if missing:
            raise FileNotFoundError(f"Missing safetensors shards referenced in index: {missing}")
        return shards

    single = model_dir / "model.safetensors"
    if single.exists():
        return [single]

    shards = sorted(p for p in model_dir.glob("*.safetensors") if p.is_file())
    if not shards:
        raise FileNotFoundError(f"No .safetensors files found in {model_dir}")
    return shards


def parse_safetensors_headers(
    model_dir: Path,
) -> tuple[tuple[TensorMetadata, ...], tuple[str, ...], int, int, tuple[str, ...], int, int]:
    """Parse all safetensors headers in model_dir without loading tensor weights.

    Returns: (tensors, shard_names, checkpoint_bytes, param_count, dtypes, max_layer_bytes, non_layer_bytes)
    """
    shards = list_safetensors_shards(model_dir)
    tensors: list[TensorMetadata] = []
    dtypes_seen: set[str] = set()
    layer_bytes: dict[int, int] = {}
    non_layer_bytes = 0
    total_bytes = 0
    total_params = 0

    for shard in shards:
        header = read_single_safetensors_header(shard)
        for name, meta in header.items():
            dtype = str(meta["dtype"])
            shape = tuple(int(dim) for dim in meta["shape"])  # type: ignore[union-attr]
            offsets = meta.get("data_offsets")
            if isinstance(offsets, list) and len(offsets) == 2:
                num_bytes = int(offsets[1]) - int(offsets[0])
            else:
                num_bytes = math.prod(shape) * DTYPE_SIZE_BYTES.get(dtype, 2)
            numel = math.prod(shape) if shape else 1

            tensors.append(
                TensorMetadata(
                    name=name,
                    dtype=dtype,
                    shape=shape,
                    num_bytes=num_bytes,
                    shard_file=shard.name,
                )
            )
            dtypes_seen.add(dtype)
            total_bytes += num_bytes
            total_params += numel

            match = _LAYER_INDEX_RE.search(name)
            if match:
                idx = int(match.group(1))
                layer_bytes[idx] = layer_bytes.get(idx, 0) + num_bytes
            else:
                non_layer_bytes += num_bytes

    max_layer = max(layer_bytes.values(), default=0)
    return (
        tuple(sorted(tensors, key=lambda t: t.name)),
        tuple(s.name for s in shards),
        total_bytes,
        total_params,
        tuple(sorted(dtypes_seen)),
        max_layer,
        non_layer_bytes,
    )
