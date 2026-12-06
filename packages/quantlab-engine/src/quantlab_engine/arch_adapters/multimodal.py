"""Multimodal VLM architecture inspection & bit-exact vision/projector preservation (M8)."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from quantlab_core.ir.topology import ModelTopology

from quantlab_engine.codecs.base_helpers import tensor_sha256

VISION_PREFIXES: tuple[str, ...] = (
    "vision_tower.",
    "vision_model.",
    "visual.",
    "multi_modal_projector.",
    "mm_projector.",
    "vision_proj.",
    "image_newline",
    "vision_resampler.",
)


def is_vision_or_projector_tensor(name: str) -> bool:
    """Return True if tensor belongs to a vision encoder or multimodal projector."""
    low = name.lower()
    return any(low.startswith(pref) or f".{pref}" in low for pref in VISION_PREFIXES)


@dataclass(frozen=True)
class MultimodalTopologyInfo:
    """Summary of vision/projector vs language-backbone tensors in a VLM checkpoint."""

    is_multimodal: bool
    vision_prefixes: tuple[str, ...]
    language_prefix: str
    vision_tensor_count: int
    language_tensor_count: int
    vision_bytes: int
    language_bytes: int


def inspect_multimodal_topology(
    model_dir: Path,
    topo: ModelTopology,
) -> MultimodalTopologyInfo:
    """Inspect config.json and header tensors to classify multimodal VLM components."""
    cfg_has_vision = False
    cfg_path = model_dir / "config.json"
    if cfg_path.is_file():
        try:
            cfg: dict[str, Any] = json.loads(cfg_path.read_text(encoding="utf-8"))
            cfg_has_vision = any(
                k in cfg for k in ("vision_config", "visual", "mm_projector_type", "image_token_index")
            )
            if not cfg_has_vision:
                archs = " ".join(str(a) for a in (cfg.get("architectures") or ())).lower()
                cfg_has_vision = any(tok in archs for tok in ("vl", "vision", "llava", "multimodal"))
        except (OSError, ValueError):
            cfg_has_vision = False

    found_prefixes: set[str] = set()
    vision_count = 0
    lang_count = 0
    vision_bytes = 0
    lang_bytes = 0
    lang_prefix = ""

    for t in topo.tensors:
        if is_vision_or_projector_tensor(t.name):
            vision_count += 1
            vision_bytes += int(t.num_bytes)
            for pref in VISION_PREFIXES:
                if t.name.lower().startswith(pref):
                    found_prefixes.add(pref.rstrip("."))
        else:
            lang_count += 1
            lang_bytes += int(t.num_bytes)
            if not lang_prefix and t.name.startswith("language_model."):
                lang_prefix = "language_model."

    is_mm = cfg_has_vision or vision_count > 0
    return MultimodalTopologyInfo(
        is_multimodal=is_mm,
        vision_prefixes=tuple(sorted(found_prefixes)),
        language_prefix=lang_prefix or "model.",
        vision_tensor_count=vision_count,
        language_tensor_count=lang_count,
        vision_bytes=vision_bytes,
        language_bytes=lang_bytes,
    )


def verify_vision_weights_unchanged(
    src_dir: Path,
    artifact_dir: Path,
) -> tuple[bool, int]:
    """Verify every vision/projector tensor in src_dir matches artifact_dir bit-for-bit."""
    from safetensors import safe_open

    src_vision: dict[str, str] = {}
    for st in sorted(src_dir.glob("*.safetensors")):
        with safe_open(str(st), framework="pt", device="cpu") as fh:
            for key in sorted(fh.keys()):
                if is_vision_or_projector_tensor(key):
                    src_vision[key] = tensor_sha256(fh.get_tensor(key))

    if not src_vision:
        return True, 0

    art_vision: dict[str, str] = {}
    for st in sorted(artifact_dir.glob("*.safetensors")):
        with safe_open(str(st), framework="pt", device="cpu") as fh:
            for key in sorted(fh.keys()):
                if is_vision_or_projector_tensor(key):
                    art_vision[key] = tensor_sha256(fh.get_tensor(key))

    for key, expected_sha in src_vision.items():
        if art_vision.get(key) != expected_sha:
            return False, len(src_vision)
    return True, len(src_vision)
