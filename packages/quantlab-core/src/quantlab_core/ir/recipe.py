"""Core recipe IR, persistence profiles, and hard >= 4-bit precision floor enforcement."""

from __future__ import annotations

import math
from dataclasses import dataclass
from enum import Enum
from typing import Any, Literal

CodecId = str  # Open plugin identifier ("fp8", "gguf", "awq", "nvfp4", ...); never a closed Literal

MIN_PRODUCTION_BITS_PER_WEIGHT: float = 4.0


class PersistenceProfile(str, Enum):
    """Storage persistence mode separating local SSD endurance from cloud Spot resilience."""

    SSD_ENDURANCE = "ssd_endurance"      # Local mode: RAM/shm eval, 0 B failed-rung writes, direct /export staging
    SPOT_RESILIENT = "spot_resilient"    # Server mode: ephemeral Batch SSD, stage checkpoints synced to GCS


class GateIntegrityError(RuntimeError):
    """Raised if persisted artifact tensor digests diverge from the gated candidate weights."""


@dataclass(frozen=True)
class CalibrationSpec:
    """Declarative calibration dataset reference."""

    calib_id: str
    num_samples: int = 128
    seq_len: int = 2048


@dataclass(frozen=True)
class ScreenSpec:
    """Cheap pre-gate screening specification."""

    kind: str
    threshold: float | None = None


@dataclass(frozen=True)
class TensorQuantOption:
    """Quantization configuration for a tensor or coupled module group."""

    option_id: str
    bits_per_weight: float
    group_size: int | None
    symmetric: bool
    vllm_group_family: str | None = None  # Forces coupled QKV / Gate-Up modules to share a compatible layout

    def validate(self, *, test_mode: bool = False) -> None:
        """Enforce finite positive precision and hard >= 4.0-bit floor in all non-test runs."""
        if not math.isfinite(self.bits_per_weight) or self.bits_per_weight <= 0.0:
            raise ValueError(
                f"Invalid non-finite or non-positive bits_per_weight for {self.option_id}: "
                f"{self.bits_per_weight}"
            )
        if self.bits_per_weight < MIN_PRODUCTION_BITS_PER_WEIGHT and not test_mode:
            raise ValueError(
                f"Precision floor violated: {self.option_id} "
                f"({self.bits_per_weight} bpw < {MIN_PRODUCTION_BITS_PER_WEIGHT})"
            )


@dataclass(frozen=True)
class TransformSpec:
    """Strictly algebraically weight-foldable pre-quantization transform."""

    kind: Literal["none", "smooth_scale", "hadamard_rotate"]
    params: dict[str, Any]


@dataclass(frozen=True)
class RecipeIR:
    """Unified declarative quantization recipe shared across codecs, solvers, and reports."""

    codec_id: CodecId
    variant_id: str
    global_defaults: dict[str, Any]
    tensor_assignments: dict[str, TensorQuantOption]
    transform: TransformSpec | None
    calibration: CalibrationSpec | None
    screens: tuple[ScreenSpec, ...]
    task_order: tuple[str, ...] | None
    rationale: str

    def validate(self, *, test_mode: bool = False) -> None:
        """Validate every tensor assignment and global default precision option."""
        for opt in self.tensor_assignments.values():
            opt.validate(test_mode=test_mode)
        default_opt = self.global_defaults.get("option")
        if isinstance(default_opt, TensorQuantOption):
            default_opt.validate(test_mode=test_mode)
        elif isinstance(default_opt, str):
            assert_min_bits_per_weight(default_opt, test_mode=test_mode)


# Canonical >= 4-bit option registry matching architecture_v2.md §2.1 and §3.3
ALLOWED_QUANT_OPTIONS: dict[str, TensorQuantOption] = {
    # GGUF K-quants & 8-bit (>= 4.0 bpw)
    "Q4_K_S": TensorQuantOption("Q4_K_S", 4.5, 32, False, None),
    "Q4_K_M": TensorQuantOption("Q4_K_M", 4.85, 32, False, None),
    "Q5_K_S": TensorQuantOption("Q5_K_S", 5.5, 32, False, None),
    "Q5_K_M": TensorQuantOption("Q5_K_M", 5.7, 32, False, None),
    "Q6_K": TensorQuantOption("Q6_K", 6.5625, 16, False, None),
    "Q8_0": TensorQuantOption("Q8_0", 8.5, 32, True, None),
    # AWQ (>= 4.0 bpw)
    "W4_g128": TensorQuantOption("W4_g128", 4.125, 128, False, "awq_w4a16"),
    "W4_g64": TensorQuantOption("W4_g64", 4.25, 64, False, "awq_w4a16"),
    "W4_g32": TensorQuantOption("W4_g32", 4.5, 32, False, "awq_w4a16"),
    "W8": TensorQuantOption("W8", 8.0, None, True, "awq_w8a16"),
    # FP8 & future NVFP4 (>= 4.0 bpw)
    "FP8_DYNAMIC": TensorQuantOption("FP8_DYNAMIC", 8.0, None, True, "fp8_dynamic"),
    "NVFP4": TensorQuantOption("NVFP4", 4.5, 16, False, "nvfp4"),
}

_SUB4_PREFIXES: tuple[str, ...] = (
    "Q1_",
    "Q2_",
    "Q3_",
    "IQ1_",
    "IQ2_",
    "IQ3_",
    "TQ1_",
    "TQ2_",
    "W1",
    "W2",
    "W3",
)

_SUB4_EXACT_BPW: dict[str, float] = {
    "Q2_K": 2.5625,
    "Q2_K_S": 2.5,
    "IQ2_XXS": 2.06,
    "IQ2_XS": 2.31,
    "IQ2_S": 2.5,
    "IQ2_M": 2.7,
    "Q3_K_S": 3.5,
    "Q3_K_M": 3.91,
    "Q3_K_L": 4.27,  # Still Q3_K_* family banned by architecture_v2.md §1 changelog #1
    "IQ3_XXS": 3.06,
    "IQ3_XS": 3.3,
    "IQ3_S": 3.44,
    "IQ3_M": 3.66,
    "W2": 2.0,
    "W3": 3.0,
}


_ALLOWED_UPPER: dict[str, TensorQuantOption] = {
    k.upper(): v for k, v in ALLOWED_QUANT_OPTIONS.items()
}


def assert_min_bits_per_weight(
    option_or_id: TensorQuantOption | str,
    *,
    test_mode: bool = False,
) -> None:
    """Validate that a TensorQuantOption or option/ftype identifier respects >= 4.0 bpw."""
    if isinstance(option_or_id, TensorQuantOption):
        option_or_id.validate(test_mode=test_mode)
        return

    norm = option_or_id.strip().upper()
    if norm in _ALLOWED_UPPER:
        _ALLOWED_UPPER[norm].validate(test_mode=test_mode)
        return

    if test_mode:
        return

    if norm in _SUB4_EXACT_BPW or any(norm.startswith(p) for p in _SUB4_PREFIXES):
        bpw = _SUB4_EXACT_BPW.get(norm, 3.0)
        raise ValueError(
            f"Precision floor violated: {option_or_id} ({bpw} bpw / sub-4-bit family forbidden in production)"
        )

    raise ValueError(f"Unknown or unverified quantization option '{option_or_id}' (must be in >=4-bit registry)")
