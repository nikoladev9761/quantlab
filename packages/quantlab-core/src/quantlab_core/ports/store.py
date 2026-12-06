"""Artifact publication port enforcing independent GateKernel verification."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any, Protocol, runtime_checkable

from quantlab_core.ir.recipe import RecipeIR
from quantlab_core.ir.report import PerItemOutcome, Report, SealedArtifact
from quantlab_core.ir.topology import GatePolicy, ModelTopology
from quantlab_core.ir.verdict import RuntimeCheckResult
from quantlab_core.ports.codec import QuantCodec, RawCandidateHandle, StageContext


@runtime_checkable
class ArtifactStore(Protocol):
    """Persists ONLY GateKernel-verified >= 4-bit candidates with atomic staging."""

    def publish(
        self,
        *,
        job_id: str,
        artifact_id: str,
        topology: ModelTopology,
        codec: QuantCodec,
        candidate: RawCandidateHandle,
        recipe: RecipeIR,
        gate_policy: GatePolicy,
        alpha_used: float,
        baseline_items: Mapping[str, Sequence[PerItemOutcome]],
        candidate_items: Mapping[str, Sequence[PerItemOutcome]],
        suite_tasks: Sequence[str],
        ctx: StageContext,
        runtime_check: RuntimeCheckResult | None = None,
        report_extra: dict[str, Any] | None = None,
    ) -> tuple[SealedArtifact, Report]: ...
