"""M0 unit tests for quantlab-core invariants and >= 4-bit precision floor."""

from __future__ import annotations

import pytest
from quantlab_core import (
    ALLOWED_QUANT_OPTIONS,
    GATE_CONSTANTS,
    PersistenceProfile,
    ResourceVector,
    TensorQuantOption,
    assert_min_bits_per_weight,
)


def test_allowed_quant_options_all_meet_4bit_floor() -> None:
    assert len(ALLOWED_QUANT_OPTIONS) >= 10
    for opt in ALLOWED_QUANT_OPTIONS.values():
        opt.validate(test_mode=False)
        assert opt.bits_per_weight >= 4.0


@pytest.mark.parametrize("bad_option", ["Q2_K", "IQ2_XS", "Q3_K_M", "IQ3_XXS", "W2", "W3"])
def test_sub4bit_string_rejected_in_production(bad_option: str) -> None:
    with pytest.raises(ValueError, match="Precision floor violated"):
        assert_min_bits_per_weight(bad_option, test_mode=False)
    # Permitted exclusively when test_mode=True
    assert_min_bits_per_weight(bad_option, test_mode=True)


def test_sub4bit_tensor_quant_option_rejected_in_production() -> None:
    sub4 = TensorQuantOption("Q2_K", bits_per_weight=2.5625, group_size=16, symmetric=False)
    with pytest.raises(ValueError, match="Precision floor violated"):
        sub4.validate(test_mode=False)
    sub4.validate(test_mode=True)


def test_gate_constants_and_profiles_match_spec() -> None:
    assert GATE_CONSTANTS["min_bits_per_weight"] == 4.0
    assert GATE_CONSTANTS["bootstrap_resamples"] == 10_000
    assert GATE_CONSTANTS["split_id"] == "split-v1"
    assert GATE_CONSTANTS["futility_blocks"] == (0.15, 0.35, 0.65, 1.00)
    assert PersistenceProfile.SSD_ENDURANCE.value == "ssd_endurance"
    assert PersistenceProfile.SPOT_RESILIENT.value == "spot_resilient"


def test_resource_vector_5d_fields() -> None:
    rv = ResourceVector(
        vram_bytes=1024,
        ram_plus_shm_bytes=2048,
        scratch_disk_bytes=4096,
        export_disk_bytes=8192,
        gpu_tokens=1,
    )
    assert rv.gpu_tokens == 1
    assert rv.export_disk_bytes == 8192
