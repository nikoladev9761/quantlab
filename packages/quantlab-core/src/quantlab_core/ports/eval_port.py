"""Evaluation port protocol consumed by runners and exam services."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from typing import Protocol, runtime_checkable

from quantlab_core.ir.exam import ExamItemRecord
from quantlab_core.ir.report import PerItemOutcome
from quantlab_core.ir.topology import ModelTopology
from quantlab_core.ports.codec import QuantCodec, RawCandidateHandle


@runtime_checkable
class EvalPort(Protocol):
    """Abstract interface over PersistentEvalDaemon."""

    def evaluate_baseline(
        self,
        model_source: str,
        topo: ModelTopology,
        tasks: Sequence[str],
        *,
        limit: int | None = None,
        doc_ids_by_task: dict[str, set[int]] | None = None,
    ) -> dict[str, list[PerItemOutcome]]: ...

    def evaluate_candidate(
        self,
        codec: QuantCodec,
        candidate: RawCandidateHandle,
        topo: ModelTopology,
        tasks: Sequence[str],
        baseline_by_task: dict[str, list[PerItemOutcome]],
        *,
        futility_callback: Callable[[int, str, dict[str, list[PerItemOutcome]]], bool] | None = None,
        limit: int | None = None,
        doc_ids_by_task: dict[str, set[int]] | None = None,
    ) -> tuple[dict[str, list[PerItemOutcome]], str | None]: ...

    def score_items_for_exam(
        self,
        model_source: str,
        topo: ModelTopology,
        tasks: Sequence[str],
        doc_ids_by_task: dict[str, set[int]] | None = None,
        *,
        codec: QuantCodec | None = None,
        candidate: RawCandidateHandle | None = None,
    ) -> dict[str, list[ExamItemRecord]]: ...
