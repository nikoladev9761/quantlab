"""Blackwell sm_120 NVFP4 vertical QuantCodec drop-in plugin (M8)."""

from quantlab_engine.codecs.nvfp4.codec import NVFP4Codec
from quantlab_engine.codecs.nvfp4.quantizer import (
    FP8_E4M3_MAX,
    NVFP4_E2M1_POSITIVE,
    NVFP4_E2M1_TABLE,
    NVFP4_GROUP_SIZE,
    NVFP4_MAX,
    assert_nvfp4_dir_matches_digests,
    build_nvfp4_quant_config,
    compute_nvfp4_digests_in_ram,
    dequantize_tensor_nvfp4,
    is_nvfp4_quantizable_tensor,
    quantize_nvfp4_to_dir,
    quantize_tensor_nvfp4,
)

__all__ = [
    "FP8_E4M3_MAX",
    "NVFP4_E2M1_POSITIVE",
    "NVFP4_E2M1_TABLE",
    "NVFP4_GROUP_SIZE",
    "NVFP4_MAX",
    "NVFP4Codec",
    "assert_nvfp4_dir_matches_digests",
    "build_nvfp4_quant_config",
    "compute_nvfp4_digests_in_ram",
    "dequantize_tensor_nvfp4",
    "is_nvfp4_quantizable_tensor",
    "quantize_nvfp4_to_dir",
    "quantize_tensor_nvfp4",
]
