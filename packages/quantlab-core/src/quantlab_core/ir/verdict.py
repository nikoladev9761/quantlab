"""Support verdicts, preflight checks, stage resource estimates, and cheap screens."""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Any

from quantlab_core.ir.resource_vector import ResourceVector


class VerdictSeverity(str, Enum):
    """Hardware compatibility severity."""

    GREEN = "green"
    YELLOW = "yellow"
    RED = "red"


@dataclass(frozen=True)
class SupportVerdict:
    """Result of QuantCodec.check_support()."""

    supported: bool
    reason: str = ""
    warnings: tuple[str, ...] = ()


@dataclass(frozen=True)
class StageCostEstimate:
    """5D ResourceVector cost estimate for a single scheduled DAG stage."""

    stage_id: str
    track_id: str
    resources: ResourceVector
    estimated_seconds: float
    gpu_exclusive: bool = True


@dataclass(frozen=True)
class RuntimeCheckResult:
    """Result of post-quantization runtime verification (llama-perplexity / vLLM / etc.)."""

    passed: bool
    metric_name: str
    value: float
    threshold: float
    details: str = ""
    warning: str = ""


@dataclass(frozen=True)
class ScreenMeasurement:
    """Result of a cheap non-gated pre-gate screen (KLD, llama-perplexity, etc.)."""

    kind: str
    value: float
    threshold: float | None
    passed: bool
    details: str = ""


@dataclass(frozen=True)
class RateDistortionPoint:
    """Tensor-level distortion measurement across >= 4-bit quantization options."""

    tensor_name: str
    option_id: str
    bits_per_weight: float
    bytes_estimated: int
    distortion: float


@dataclass(frozen=True)
class PreflightVerdict:
    """Aggregated 5D hardware preflight verdict and precision time estimate."""

    severity: VerdictSeverity
    reasons: tuple[str, ...] = ()
    estimated_duration_s: float = 0.0
    peak_resources: ResourceVector = field(
        default_factory=lambda: ResourceVector(0, 0, 0, 0, 0)
    )
    time_estimate: Any = None
    stage_estimates: tuple[StageCostEstimate, ...] = ()
    codec_verdicts: dict[str, SupportVerdict] = field(default_factory=dict)
    offload_fraction: float = 0.0
    offloaded_bytes: int = 0
    gpu_resident_bytes: int = 0
    recommended_handle_mode: str = "shm_buffer"
    dimension_utilization: dict[str, float] = field(default_factory=dict)
    warnings: tuple[str, ...] = ()
