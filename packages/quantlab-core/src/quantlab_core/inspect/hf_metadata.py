"""Header-only Hugging Face checkpoint inspector producing ModelTopology."""

from __future__ import annotations

import hashlib
import json
import re
from contextlib import suppress
from pathlib import Path
from typing import Any

from quantlab_core.inspect.arch_registry import resolve_architecture
from quantlab_core.inspect.safetensors_header import parse_safetensors_headers
from quantlab_core.ir.topology import ModelTopology

_HF_REPO_ID_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]*/[A-Za-z0-9][A-Za-z0-9._-]*$")


def is_hf_repo_id(source: str) -> bool:
    """Return True if source looks like a Hugging Face Hub repo ID (`org/model`) rather than a local path."""
    text = source.strip()
    if not text or "\\" in text or ":" in text or text.startswith((".", "/", "~")):
        return False
    if Path(text).exists():
        return False
    return bool(_HF_REPO_ID_RE.match(text))


def _read_tokenizer_vocab_size(model_dir: Path, fallback_vocab_size: int) -> int:
    tok_json = model_dir / "tokenizer.json"
    if tok_json.exists():
        with suppress(OSError, UnicodeDecodeError, json.JSONDecodeError, TypeError, KeyError):
            data = json.loads(tok_json.read_text(encoding="utf-8"))
            vocab = data.get("model", {}).get("vocab")
            added = data.get("added_tokens", [])
            if isinstance(vocab, dict):
                extra_added = 0
                if isinstance(added, list):
                    for entry in added:
                        if isinstance(entry, dict) and entry.get("content") not in vocab:
                            extra_added += 1
                return max(len(vocab) + extra_added, fallback_vocab_size)
    return fallback_vocab_size


def _compute_behavior_fingerprint(
    config: dict[str, Any],
    tensors: tuple[Any, ...],
    tokenizer_vocab_size: int,
) -> str:
    """Compute a deterministic SHA-256 fingerprint from structural headers & config."""
    hasher = hashlib.sha256()
    cfg_payload = {
        "model_type": config.get("model_type"),
        "architectures": config.get("architectures"),
        "hidden_size": config.get("hidden_size"),
        "num_hidden_layers": config.get("num_hidden_layers"),
        "intermediate_size": config.get("intermediate_size"),
        "num_attention_heads": config.get("num_attention_heads"),
        "num_key_value_heads": config.get("num_key_value_heads"),
        "vocab_size": config.get("vocab_size"),
        "tie_word_embeddings": bool(config.get("tie_word_embeddings", False)),
        "tokenizer_vocab_size": tokenizer_vocab_size,
    }
    hasher.update(json.dumps(cfg_payload, sort_keys=True, separators=(",", ":")).encode("utf-8"))
    for t in tensors:
        hasher.update(f"|{t.name}:{t.dtype}:{list(t.shape)}".encode())
    return hasher.hexdigest()


def inspect_model_dir(model_dir: Path, model_id: str | None = None) -> ModelTopology:
    """Inspect a local HF model directory using headers only (zero weight loading)."""
    resolved = model_dir.resolve()
    config_path = resolved / "config.json"
    if not config_path.exists():
        raise FileNotFoundError(f"Missing config.json in {resolved}")

    config = json.loads(config_path.read_text(encoding="utf-8"))
    arch = resolve_architecture(config)
    (
        tensors,
        shard_files,
        checkpoint_bytes,
        param_count,
        dtypes,
        max_layer_bytes,
        non_layer_bytes,
    ) = parse_safetensors_headers(resolved)
    tok_vocab = _read_tokenizer_vocab_size(resolved, arch.vocab_size)
    fingerprint = _compute_behavior_fingerprint(config, tensors, tok_vocab)

    return ModelTopology(
        model_id=model_id or resolved.name,
        source_path=str(resolved),
        behavior_fingerprint=fingerprint,
        arch=arch,
        checkpoint_bytes=checkpoint_bytes,
        param_count=param_count,
        dtypes=dtypes,
        max_layer_bytes=max_layer_bytes,
        non_layer_bytes=non_layer_bytes,
        tensors=tensors,
        shard_files=shard_files,
        has_fp32_weights=("F32" in dtypes),
        tokenizer_vocab_size=tok_vocab,
    )
