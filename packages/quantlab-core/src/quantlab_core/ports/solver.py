"""Blind optimization solver protocol and strict CandidateResult redaction."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Any, Protocol, runtime_checkable

from quantlab_core.ir.recipe import CodecId, RecipeIR
from quantlab_core.ir.report import CandidateResult, CandidateView
from quantlab_core.ir.topology import GatePolicy, HardwareProfile, JobSpec, ModelTopology
from quantlab_core.ports.codec import QuantCodec, SharedModelAssets


@dataclass(frozen=True)
class TrackPlan:
    """Frozen per-codec search track plan with pre-allocated Bonferroni alpha schedule."""

    codec_id: CodecId
    max_candidates: int
    k_gate: int
    alpha_schedule: tuple[float, ...]


@dataclass(frozen=True)
class StrategyContext:
    """REDACTED solver context (Invariant 2: zero gated task or topic slice scores)."""

    job: JobSpec
    topology: ModelTopology
    profile: HardwareProfile
    gate: GatePolicy
    baseline_summary: dict[str, Any] = field(default_factory=dict)
    planned_budget: dict[str, Any] = field(default_factory=dict)
    priors: tuple[dict[str, Any], ...] = ()


def redact_candidate_view(result: CandidateResult) -> CandidateView:
    """Strip all gated scores, LBs, aborted task names, and pass/fail verdicts (Invariant 2)."""
    return CandidateView(
        candidate_id=result.candidate_id,
        codec_id=result.codec_id,
        variant_id=result.variant_id,
        recipe=result.recipe,
        artifact_bytes=result.artifact_bytes,
        screens=result.screens,
        kld=result.kld,
        ppl=result.ppl,
        eval_completed=(result.gate_decision.status != "ABORTED_FUTILE"),
    )


@runtime_checkable
class OptimizationSolver(Protocol):
    """Pluggable quantization search policy (WeightedLadder or remote ParetoKnapsack)."""

    name: str
    version: str

    def plan_tracks(
        self,
        ctx: StrategyContext,
        codecs: Mapping[CodecId, QuantCodec],
    ) -> list[TrackPlan]: ...

    def time_budget_s(self, ctx: StrategyContext) -> float: ...

    def synthesize_next_candidate(
        self,
        ctx: StrategyContext,
        track: TrackPlan,
        codec: QuantCodec,
        assets: SharedModelAssets,
        history: list[CandidateView],
    ) -> RecipeIR | None: ...

    def on_job_finished(
        self,
        ctx: StrategyContext,
        results: list[CandidateResult],
    ) -> None: ...
