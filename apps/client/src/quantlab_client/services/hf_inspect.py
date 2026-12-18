"""Header-only Hugging Face Hub safetensors inspector (HTTP Range requests, 0 weight downloads)."""

from __future__ import annotations

import hashlib
import json
import math
import os
import re
import struct
from typing import Any

import httpx
from quantlab_core.inspect.arch_registry import resolve_architecture
from quantlab_core.inspect.safetensors_header import DTYPE_SIZE_BYTES
from quantlab_core.ir.topology import ModelTopology, TensorMetadata

_LAYER_INDEX_RE = re.compile(r"(?:^|\.)(?:layers|h|blocks)\.(\d+)\.")
DEFAULT_HF_ENDPOINT = "https://huggingface.co"


def _hf_headers(token: str | None = None) -> dict[str, str]:
    tok = (token or os.environ.get("HF_TOKEN") or "").strip()
    hdrs = {"User-Agent": "quantlab-client/0.1.5"}
    if tok:
        hdrs["Authorization"] = f"Bearer {tok}"
    return hdrs


def _fetch_remote_safetensors_header(
    client: httpx.Client,
    base_url: str,
    shard_name: str,
    headers: dict[str, str],
) -> dict[str, dict[str, object]]:
    """Download ONLY the 8-byte length prefix + JSON header of a remote safetensors shard."""
    url = f"{base_url}/{shard_name}"
    r_len = client.get(url, headers={**headers, "Range": "bytes=0-7"}, follow_redirects=True)
    if r_len.status_code not in (200, 206) or len(r_len.content) < 8:
        raise ValueError(f"Failed to read safetensors header length for {shard_name} (HTTP {r_len.status_code})")
    (header_len,) = struct.unpack("<Q", r_len.content[:8])
    if header_len <= 0 or header_len > 256 * 1024 * 1024:
        raise ValueError(f"Suspicious remote safetensors header length {header_len} in {shard_name}")

    end_byte = 8 + header_len - 1
    r_hdr = client.get(
        url,
        headers={**headers, "Range": f"bytes=8-{end_byte}"},
        follow_redirects=True,
    )
    if r_hdr.status_code not in (200, 206):
        raise ValueError(f"Failed to fetch safetensors header for {shard_name} (HTTP {r_hdr.status_code})")
    raw_hdr = r_hdr.content[8 : 8 + header_len] if r_hdr.status_code == 200 else r_hdr.content[:header_len]
    if len(raw_hdr) < header_len:
        raise ValueError(f"Truncated remote safetensors header in {shard_name}")
    parsed = json.loads(raw_hdr.decode("utf-8"))
    if not isinstance(parsed, dict):
        raise TypeError(f"Malformed safetensors JSON header in {shard_name}")
    return {k: v for k, v in parsed.items() if k != "__metadata__"}


def inspect_hf_repo_headers(
    repo_id: str,
    *,
    revision: str = "main",
    token: str | None = None,
    timeout_s: float = 20.0,
    hf_endpoint: str | None = None,
    http_client: httpx.Client | None = None,
) -> ModelTopology:
    """Inspect a Hugging Face Hub repository strictly via config + HTTP Range safetensors headers."""
    clean_repo = repo_id.strip()
    endpoint = (hf_endpoint or os.environ.get("HF_ENDPOINT") or DEFAULT_HF_ENDPOINT).rstrip("/")
    base_url = f"{endpoint}/{clean_repo}/resolve/{revision}"
    headers = _hf_headers(token)

    own_client = http_client is None
    client = http_client if http_client is not None else httpx.Client(timeout=timeout_s)
    try:
        cfg_resp = client.get(f"{base_url}/config.json", headers=headers, follow_redirects=True)
        if cfg_resp.status_code == 401 or cfg_resp.status_code == 403:
            raise PermissionError(
                f"Access denied for HF repo '{clean_repo}' (HTTP {cfg_resp.status_code}). "
                "Set HF_TOKEN if this is a gated/private repository."
            )
        if cfg_resp.status_code != 200:
            raise FileNotFoundError(
                f"Missing config.json in HF repo '{clean_repo}' (HTTP {cfg_resp.status_code})"
            )
        config = cfg_resp.json()
        arch = resolve_architecture(config)

        # Resolve shard list from model.safetensors.index.json or single model.safetensors
        idx_resp = client.get(
            f"{base_url}/model.safetensors.index.json",
            headers=headers,
            follow_redirects=True,
        )
        if idx_resp.status_code == 200:
            weight_map = idx_resp.json().get("weight_map", {})
            shard_names = sorted({str(v) for v in weight_map.values()})
        else:
            shard_names = ["model.safetensors"]

        tensors: list[TensorMetadata] = []
        dtypes_seen: set[str] = set()
        layer_bytes: dict[int, int] = {}
        non_layer_bytes = 0
        total_bytes = 0
        total_params = 0

        for shard_name in shard_names:
            hdr = _fetch_remote_safetensors_header(client, base_url, shard_name, headers)
            for name, meta in hdr.items():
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
                        shard_file=shard_name,
                    )
                )
                dtypes_seen.add(dtype)
                total_bytes += num_bytes
                total_params += numel
                m = _LAYER_INDEX_RE.search(name)
                if m:
                    lid = int(m.group(1))
                    layer_bytes[lid] = layer_bytes.get(lid, 0) + num_bytes
                else:
                    non_layer_bytes += num_bytes

        tensors.sort(key=lambda t: t.name)
        max_layer_bytes = max(layer_bytes.values()) if layer_bytes else 0

        # Compute identical behavior fingerprint formula as inspect_model_dir
        hasher = hashlib.sha256()
        cfg_payload: dict[str, Any] = {
            "model_type": config.get("model_type"),
            "architectures": config.get("architectures"),
            "hidden_size": config.get("hidden_size"),
            "num_hidden_layers": config.get("num_hidden_layers"),
            "intermediate_size": config.get("intermediate_size"),
            "num_attention_heads": config.get("num_attention_heads"),
            "num_key_value_heads": config.get("num_key_value_heads"),
            "vocab_size": config.get("vocab_size"),
            "tie_word_embeddings": bool(config.get("tie_word_embeddings", False)),
            "tokenizer_vocab_size": arch.vocab_size,
        }
        hasher.update(json.dumps(cfg_payload, sort_keys=True, separators=(",", ":")).encode("utf-8"))
        for t in tensors:
            hasher.update(f"|{t.name}:{t.dtype}:{list(t.shape)}".encode())

        return ModelTopology(
            model_id=clean_repo,
            source_path=clean_repo,
            behavior_fingerprint=hasher.hexdigest(),
            arch=arch,
            checkpoint_bytes=total_bytes,
            param_count=total_params,
            dtypes=tuple(sorted(dtypes_seen)),
            max_layer_bytes=max_layer_bytes,
            non_layer_bytes=non_layer_bytes,
            tensors=tuple(tensors),
            shard_files=tuple(shard_names),
            has_fp32_weights=("F32" in dtypes_seen),
            tokenizer_vocab_size=arch.vocab_size,
        )
    finally:
        if own_client:
            client.close()
