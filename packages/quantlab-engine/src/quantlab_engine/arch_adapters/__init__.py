"""Architecture adapters for MoE and multimodal checkpoints (M8)."""

from quantlab_engine.arch_adapters.moe import (
    compute_moe_active_params,
    extract_moe_coupled_groups,
    is_moe_router_tensor,
)
from quantlab_engine.arch_adapters.multimodal import (
    VISION_PREFIXES,
    MultimodalTopologyInfo,
    inspect_multimodal_topology,
    is_vision_or_projector_tensor,
    verify_vision_weights_unchanged,
)

__all__ = [
    "VISION_PREFIXES",
    "MultimodalTopologyInfo",
    "compute_moe_active_params",
    "extract_moe_coupled_groups",
    "inspect_multimodal_topology",
    "is_moe_router_tensor",
    "is_vision_or_projector_tensor",
    "verify_vision_weights_unchanged",
]
