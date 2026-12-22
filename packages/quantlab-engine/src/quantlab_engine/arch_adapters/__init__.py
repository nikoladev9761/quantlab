"""Architecture adapters for MoE and multimodal checkpoints (M8)."""

from quantlab_engine.arch_adapters.moe import (
    compute_moe_active_params,
    extract_moe_coupled_groups,
    is_moe_router_tensor,
    pack_fused_moe_experts_for_state_dict,
)
from quantlab_engine.arch_adapters.multimodal import (
    VISION_PREFIXES,
    MultimodalTopologyInfo,
    build_meta_model_from_config,
    inspect_multimodal_topology,
    is_vision_or_projector_tensor,
    remap_checkpoint_keys_for_model,
    verify_vision_weights_unchanged,
)

__all__ = [
    "VISION_PREFIXES",
    "MultimodalTopologyInfo",
    "build_meta_model_from_config",
    "compute_moe_active_params",
    "extract_moe_coupled_groups",
    "inspect_multimodal_topology",
    "is_moe_router_tensor",
    "is_vision_or_projector_tensor",
    "pack_fused_moe_experts_for_state_dict",
    "remap_checkpoint_keys_for_model",
    "verify_vision_weights_unchanged",
]
