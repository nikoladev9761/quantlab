"""Vertical quantization codec plugin protocols and zero-drift candidate handles."""

from __future__ import annotations

from collections.abc import Iterator, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Protocol, runtime_checkable

from quantlab_core.ir.recipe import CodecId, PersistenceProfile, RecipeIR, TensorQuantOption
from quantlab_core.ir.topology import HardwareProfile, ModelTopology
from quantlab_core.ir.verdict import (
    RateDistortionPoint,
    RuntimeCheckResult,
    ScreenMeasurement,
    StageCostEstimate,
    SupportVerdict,
)


@dataclass(frozen=True)
class ShmBufferHandle:
    """Used when S_cand + Eval_RAM <= 0.85 * M_use: single quantize in /dev/shm."""

    codec_id: CodecId
    variant_id: str
    shm_dir: Path
    file_sha256: dict[str, str]
    total_bytes: int = 0
    recipe: RecipeIR | None = None


@dataclass(frozen=True)
class DigestVerifiedRecipeHandle:
    """Used when RAM cannot hold compressed artifact + HFLM simultaneously (e.g. 13B-14B).

    Stores per-tensor compressed digests and optional handle to cached AWQ scale/zero
    tensors (~120 MB) in RAM for deterministic re-emission on PASS.
    """

    codec_id: CodecId
    variant_id: str
    recipe: RecipeIR
    per_tensor_compressed_sha256: dict[str, str]
    cached_quant_params_ref: str | None = None
    estimated_bytes: int = 0


RawCandidateHandle = ShmBufferHandle | DigestVerifiedRecipeHandle | Path


@dataclass(frozen=True)
class LayerWeightBatch:
    """Working-dtype dequantized/unpacked layer weights yielded to PersistentEvalDaemon."""

    layer_name: str
    tensors: dict[str, Any]  # torch.Tensor | numpy.ndarray
    compressed_sha256: dict[str, str] = field(default_factory=dict)
    activation_fake_quant: dict[str, str] = field(default_factory=dict)


@dataclass
class StageContext:
    """Runtime context passed to codecs, stores, and transforms during execution."""

    job_id: str
    candidate_id: str
    work_dir: Path
    source_dir: Path
    hardware: HardwareProfile
    persistence: PersistenceProfile
    test_mode: bool = False
    vram_fraction_cap: float | None = None
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass
class SharedModelAssets:
    """Cached single-pass outputs produced by UnifiedModelProfiler."""

    model_fingerprint: str
    calib_sha256: str
    kld_key: str
    calib_token_ids: list[list[int]] = field(default_factory=list)
    kld_token_ids: list[list[int]] = field(default_factory=list)
    diag_hessian: dict[str, Any] = field(default_factory=dict)
    act_abs_max: dict[str, Any] = field(default_factory=dict)
    act_q999: dict[str, Any] = field(default_factory=dict)
    layer_sensitivity: dict[int, float] = field(default_factory=dict)
    kld_tail_ref_path: Path | None = None
    activation_slab_path: Path | None = None


@runtime_checkable
class QuantCodec(Protocol):
    """Vertical quantization codec plugin contract (§2.3)."""

    codec_id: CodecId
    version: str

    def check_support(self, topo: ModelTopology, hw: HardwareProfile) -> SupportVerdict: ...

    def plan_resources(
        self,
        topo: ModelTopology,
        recipe: RecipeIR,
        hw: HardwareProfile,
        persistence: PersistenceProfile,
    ) -> list[StageCostEstimate]: ...

    def coupled_module_groups(self, topo: ModelTopology) -> list[tuple[str, ...]]: ...

    def score_tensor_distortion(
        self,
        tensor_name: str,
        weight: Any,
        diag_hessian: Any,
        options: Sequence[TensorQuantOption],
    ) -> list[RateDistortionPoint]: ...

    def quantize(
        self,
        recipe: RecipeIR,
        assets: SharedModelAssets,
        persistence: PersistenceProfile,
        ctx: StageContext,
    ) -> RawCandidateHandle: ...

    def run_cheap_screens(
        self,
        candidate: RawCandidateHandle,
        assets: SharedModelAssets,
        ctx: StageContext,
    ) -> list[ScreenMeasurement]: ...

    def stream_reference_weights(
        self,
        candidate: RawCandidateHandle,
        topo: ModelTopology,
    ) -> Iterator[LayerWeightBatch]: ...

    def persist_artifact(
        self,
        candidate: RawCandidateHandle,
        dest_dir: Path,
        ctx: StageContext,
    ) -> list[Path]: ...

    def verify_runtime(
        self,
        candidate_dir: Path,
        hw: HardwareProfile,
        ctx: StageContext,
    ) -> RuntimeCheckResult: ...
