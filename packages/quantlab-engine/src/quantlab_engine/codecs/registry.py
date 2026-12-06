"""Codec plugin discovery registry supporting entry-point & drop-in codecs (Invariant 3, M8)."""

from __future__ import annotations

import importlib
import pkgutil
from importlib import metadata

from quantlab_core.ir import CodecId
from quantlab_core.ports import QuantCodec


def discover_codecs() -> dict[CodecId, QuantCodec]:
    """Discover codecs via `quantlab.codecs` entry points and drop-in `codecs.*` plugins."""
    registry: dict[CodecId, QuantCodec] = {}

    # 1. External / editable package entry points
    for ep in metadata.entry_points(group="quantlab.codecs"):
        cls = ep.load()
        instance = cls()
        registry[instance.codec_id] = instance

    # 2. Drop-in vertical subpackages under quantlab_engine.codecs.*
    import quantlab_engine.codecs as codecs_pkg

    for mod_info in sorted(pkgutil.iter_modules(codecs_pkg.__path__), key=lambda m: m.name):
        if not mod_info.ispkg:
            continue
        mod = importlib.import_module(f"quantlab_engine.codecs.{mod_info.name}")
        for attr_name in dir(mod):
            attr = getattr(mod, attr_name)
            if (
                isinstance(attr, type)
                and attr is not QuantCodec
                and hasattr(attr, "codec_id")
                and hasattr(attr, "quantize")
                and hasattr(attr, "stream_reference_weights")
                and hasattr(attr, "persist_artifact")
            ):
                instance = attr()
                if instance.codec_id not in registry:
                    registry[instance.codec_id] = instance
    return registry
