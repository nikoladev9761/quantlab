"""GGUF vertical codec plugin (libggml bridge + quantlab-gguf-streamer)."""

from quantlab_engine.codecs.gguf.codec import GGUFCodec
from quantlab_engine.codecs.gguf.libggml_bridge import load_libggml, verify_libggml_loaded
from quantlab_engine.codecs.gguf.streamer_client import (
    build_header_and_manifest,
    stream_quantize_gguf,
)

__all__ = [
    "GGUFCodec",
    "build_header_and_manifest",
    "load_libggml",
    "stream_quantize_gguf",
    "verify_libggml_loaded",
]
