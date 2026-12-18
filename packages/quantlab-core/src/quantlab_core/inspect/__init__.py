"""Header-only Hugging Face and safetensors inspection utilities."""

from quantlab_core.inspect.arch_registry import resolve_architecture
from quantlab_core.inspect.hf_metadata import inspect_model_dir, is_hf_repo_id
from quantlab_core.inspect.safetensors_header import (
    list_safetensors_shards,
    parse_safetensors_headers,
    read_single_safetensors_header,
)

__all__ = [
    "inspect_model_dir",
    "is_hf_repo_id",
    "list_safetensors_shards",
    "parse_safetensors_headers",
    "read_single_safetensors_header",
    "resolve_architecture",
]
