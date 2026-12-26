"""Model topology, hardware profile, job specification, and gate policy schemas."""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any, Literal

from quantlab_core.ir.recipe import CodecId, PersistenceProfile
from quantlab_core.ir.resource_vector import ResourceVector

VALID_TOPIC_IDS: tuple[str, ...] = (
    "math_logic",
    "coding_cs",
    "science_engineering",
    "business_finance_law",
    "medicine_health",
    "history_humanities",
    "commonsense_reading",
)


@dataclass(frozen=True)
class HardwareProfile:
    """Host and GPU capabilities used for 5D resource planning and numerics tracking."""

    gpu_name: str
    gpu_uuid: str
    compute_capability: tuple[int, int]
    vram_total_bytes: int
    vram_free_bytes: int
    ram_total_bytes: int
    ram_available_bytes: int
    shm_bytes: int
    scratch_free_bytes: int
    export_free_bytes: int
    logical_cores: int
    is_wsl2: bool = True
    driver_version: str = ""
    numerics_key: str = ""

    @property
    def v_use_bytes(self) -> int:
        """Usable VRAM budget V_use = VRAM_free - 0.8 GiB - 0.05 * VRAM_total."""
        reserve = int(0.8 * (1024**3)) + int(0.05 * self.vram_total_bytes)
        return max(0, self.vram_free_bytes - reserve)

    @property
    def m_use_bytes(self) -> int:
        """Usable container RAM+shm budget M_use = M_eff - 2 GiB."""
        return max(0, self.ram_available_bytes - 2 * (1024**3))

    @property
    def d_scratch_use_bytes(self) -> int:
        """Usable scratch (/data) disk budget = free(/data) - 5 GiB."""
        return max(0, self.scratch_free_bytes - 5 * (1024**3))

    @property
    def d_export_use_bytes(self) -> int:
        """Usable export (/export) disk budget = free(/export) - 5 GiB."""
        return max(0, self.export_free_bytes - 5 * (1024**3))

    def capacity_vector(self) -> ResourceVector:
        """Return the 5D ResourceVector capacity envelope for PipelineDAGKernel."""
        return ResourceVector(
            vram_bytes=self.v_use_bytes,
            ram_plus_shm_bytes=self.m_use_bytes,
            scratch_disk_bytes=self.d_scratch_use_bytes,
            export_disk_bytes=self.d_export_use_bytes,
            gpu_tokens=1,
        )


@dataclass(frozen=True)
class TensorMetadata:
    """Header-only metadata for a single safetensors tensor."""

    name: str
    dtype: str
    shape: tuple[int, ...]
    num_bytes: int
    shard_file: str


@dataclass(frozen=True)
class ArchitectureSpec:
    """Normalized LLM architecture specification parsed from HF config.json."""

    arch_family: str
    model_type: str
    norm_kind: Literal["rmsnorm", "layernorm", "unknown"]
    tie_word_embeddings: bool
    gguf_arch: str
    num_hidden_layers: int
    hidden_size: int
    intermediate_size: int
    vocab_size: int
    num_attention_heads: int
    num_key_value_heads: int
    head_dim: int
    is_moe: bool = False
    num_experts: int = 0


@dataclass(frozen=True)
class ModelTopology:
    """Complete structural fingerprint parsed strictly from headers without loading weights."""

    model_id: str
    source_path: str
    behavior_fingerprint: str
    arch: ArchitectureSpec
    checkpoint_bytes: int
    param_count: int
    dtypes: tuple[str, ...]
    max_layer_bytes: int
    non_layer_bytes: int
    tensors: tuple[TensorMetadata, ...] = ()
    shard_files: tuple[str, ...] = ()
    has_fp32_weights: bool = False
    tokenizer_vocab_size: int = 0


@dataclass(frozen=True)
class GatePolicy:
    """Statistical retention gate & precision-floor policy."""

    threshold_avg: float = 0.95
    floor_task: float | None = 0.90
    familywise_confidence: float = 0.95
    min_bits_per_weight: float = 4.0
    user_topics: tuple[str, ...] = ()
    alpha_schedule: tuple[float, ...] = ()
    test_mode: bool = False
    publish: bool = True

    def validate(self) -> None:
        """Enforce finite bounds, >= 4-bit precision floor, valid gate bounds, and alpha ledger budget."""
        for fname, val in (
            ("min_bits_per_weight", self.min_bits_per_weight),
            ("threshold_avg", self.threshold_avg),
            ("familywise_confidence", self.familywise_confidence),
        ):
            if not math.isfinite(val):
                raise ValueError(f"GatePolicy.{fname} must be finite, got {val}")
        if self.floor_task is not None and not math.isfinite(self.floor_task):
            raise ValueError(f"GatePolicy.floor_task must be finite, got {self.floor_task}")
        if self.min_bits_per_weight <= 0.0:
            raise ValueError(
                f"GatePolicy.min_bits_per_weight must be positive, got {self.min_bits_per_weight}"
            )
        if self.publish and self.min_bits_per_weight < 4.0:
            raise ValueError("min_bits_per_weight < 4.0 cannot publish artifacts")
        if self.min_bits_per_weight < 4.0 and not self.test_mode:
            raise ValueError(
                f"Precision floor violated in GatePolicy: {self.min_bits_per_weight} < 4.0"
            )
        if not self.test_mode and not (0.95 <= self.threshold_avg <= 0.99):
            raise ValueError(f"threshold_avg must be in [0.95, 0.99], got {self.threshold_avg}")
        if not (0.95 <= self.familywise_confidence <= 0.99):
            raise ValueError(
                f"familywise_confidence must be in [0.95, 0.99], got {self.familywise_confidence}"
            )
        if (
            self.floor_task is not None
            and not self.test_mode
            and not (0.85 <= self.floor_task <= self.threshold_avg)
        ):
            raise ValueError(
                f"floor_task must be in [0.85, {self.threshold_avg}], got {self.floor_task}"
            )
        for topic in self.user_topics:
            if topic not in VALID_TOPIC_IDS:
                raise ValueError(f"Unknown topic_id in GatePolicy.user_topics: {topic}")
        if self.alpha_schedule:
            if any((not math.isfinite(a)) or a <= 0.0 for a in self.alpha_schedule):
                raise ValueError("All alpha_schedule entries must be finite and strictly positive")
            alpha_budget = round(1.0 - self.familywise_confidence, 12)
            if math.fsum(self.alpha_schedule) > alpha_budget + 1e-12:
                raise ValueError(
                    f"alpha_schedule sum {math.fsum(self.alpha_schedule):.6f} exceeds budget {alpha_budget:.6f}"
                )


@dataclass(frozen=True)
class JobSpec:
    """Declarative optimization or topic-exam job specification."""

    job_id: str
    model_source: str
    codecs: tuple[CodecId, ...]
    persistence: PersistenceProfile = PersistenceProfile.SSD_ENDURANCE
    suite: str = "core-v2"
    pre_exam_id: str | None = None
    test_mode: bool = False
    publish: bool = True
    out_dir: str = "/export"
    extra: dict[str, Any] = field(default_factory=dict)
