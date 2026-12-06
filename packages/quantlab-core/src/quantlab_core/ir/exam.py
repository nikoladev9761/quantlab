"""Unified pre/post topic exam IR, grader, and scoped comparison view-model."""

from __future__ import annotations

import uuid
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any, Literal

from quantlab_core.ir.recipe import CodecId

TopicId = Literal[
    "math_logic",
    "coding_cs",
    "science_engineering",
    "business_finance_law",
    "medicine_health",
    "history_humanities",
    "commonsense_reading",
]

MIN_FULL_FLOOR_SCORING_ITEMS = 800
SMALL_SLICE_FLOOR = 0.85
CHANCE_MARGIN = 0.10

TOPIC_LABELS: dict[TopicId, str] = {
    "math_logic": "Math & Logic",
    "coding_cs": "Coding & Computer Science",
    "science_engineering": "Science & Engineering",
    "business_finance_law": "Business, Finance & Law",
    "medicine_health": "Medicine & Health",
    "history_humanities": "History & Humanities",
    "commonsense_reading": "Commonsense & Reading",
}


@dataclass(frozen=True)
class SourceExamTarget:
    """Target identifying an unquantized source HF model."""

    kind: Literal["source"] = "source"
    model_fingerprint: str = ""
    total_bytes: int = 0


@dataclass(frozen=True)
class ArtifactExamTarget:
    """Target identifying an already-produced quantized artifact."""

    kind: Literal["artifact"] = "artifact"
    job_id: str = ""
    artifact_id: str = ""
    codec_id: CodecId = ""
    variant_id: str = ""
    total_bytes: int = 0
    artifact_dir: str = ""


ExamTarget = SourceExamTarget | ArtifactExamTarget


@dataclass(frozen=True)
class ExamSpec:
    """Unified topic selection and preview/full suite configuration."""

    selected_topics: tuple[TopicId, ...]
    suite_mode: Literal["dev", "full"]


@dataclass(frozen=True)
class ExamItemRecord:
    """Normalized per-item outcome distilled in RAM for exam grading and caching."""

    task_id: str
    doc_id: int
    prompt_sha256_64: str
    correct: int
    chance: float = 0.25
    stratum: str = "default"


@dataclass(frozen=True)
class TopicScoreCard:
    """Per-topic chance-adjusted 1.0-10.0 score summary."""

    topic_id: TopicId
    label: str
    raw_accuracy: float
    chance_baseline: float
    score_10: float
    n_items: int
    informative: bool
    small_slice_floor_used: bool = False


@dataclass(frozen=True)
class ExamReportCard:
    """Immutable scorecard emitted identically by pre- and post-optimization exams."""

    exam_id: str
    target: ExamTarget
    spec: ExamSpec
    numerics_key: str
    topics: tuple[TopicScoreCard, ...]
    overall_score_10: float
    cache_keys_populated: dict[str, str] = field(default_factory=dict)
    auto_enable_extended: bool = False


@dataclass(frozen=True)
class TopicComparisonRow:
    """Single topic row inside the UI Comparison Screen."""

    topic_id: TopicId
    label: str
    original_score_10: float | None
    optimized_score_10: float
    delta_score_10: float | None


@dataclass(frozen=True)
class ExamComparisonView:
    """Presentation view-model used ONLY by the UI Comparison Screen.

    Display labels 'original' and 'quantlab-optimized' are strictly scoped here;
    backend schemas, artifact filenames, CLI commands, and immutable report.json
    files keep neutral names.
    """

    column_labels: tuple[Literal["original"], Literal["quantlab-optimized"]] = (
        "original",
        "quantlab-optimized",
    )
    has_original_exam: bool = False
    missing_original_exam_warning: bool = True
    hardware_mismatch_warning: bool = False
    rows: tuple[TopicComparisonRow, ...] = ()
    overall_original_score_10: float | None = None
    overall_optimized_score_10: float = 1.0
    size_before_bytes: int = 0
    size_after_bytes: int = 0
    size_reduction_pct: float = 0.0


def _compute_score_10(raw_accuracy: float, chance: float) -> float:
    denom = max(1e-9, 1.0 - chance)
    normalized = max(0.0, (raw_accuracy - chance) / denom)
    return round(min(10.0, 1.0 + 9.0 * normalized), 1)


def score_exam_card(
    target: ExamTarget,
    spec: ExamSpec,
    raw_items: Mapping[TopicId, Sequence[ExamItemRecord]] | Mapping[str, Any],
    *,
    exam_id: str | None = None,
    numerics_key: str = "",
    cache_keys_populated: dict[str, str] | None = None,
    n_scoring_by_topic: Mapping[TopicId, int] | None = None,
) -> ExamReportCard:
    """Score a pre- or post-optimization topic exam using identical DRY grading math."""
    topic_cards: list[TopicScoreCard] = []
    for topic_id in spec.selected_topics:
        items = list(raw_items.get(topic_id, ()))  # type: ignore[arg-type]
        n_items = len(items)
        if n_items == 0:
            raw_acc = 0.0
            chance = 0.25
        else:
            raw_acc = sum(float(it.correct) for it in items) / n_items
            chance = sum(float(it.chance) for it in items) / n_items

        n_scoring = n_scoring_by_topic.get(topic_id, n_items) if n_scoring_by_topic else n_items
        informative = n_items > 0 and (raw_acc - chance) >= CHANCE_MARGIN
        topic_cards.append(
            TopicScoreCard(
                topic_id=topic_id,
                label=TOPIC_LABELS[topic_id],
                raw_accuracy=round(raw_acc, 6),
                chance_baseline=round(chance, 6),
                score_10=_compute_score_10(raw_acc, chance),
                n_items=n_items,
                informative=informative,
                small_slice_floor_used=(n_scoring < MIN_FULL_FLOOR_SCORING_ITEMS),
            )
        )

    overall = (
        round(sum(c.score_10 for c in topic_cards) / len(topic_cards), 1)
        if topic_cards
        else 1.0
    )
    return ExamReportCard(
        exam_id=exam_id or f"exam-{uuid.uuid4().hex[:12]}",
        target=target,
        spec=spec,
        numerics_key=numerics_key,
        topics=tuple(topic_cards),
        overall_score_10=overall,
        cache_keys_populated=dict(cache_keys_populated or {}),
        auto_enable_extended=("math_logic" in spec.selected_topics),
    )


def build_exam_comparison(
    pre_exam: ExamReportCard | None,
    post_exam: ExamReportCard,
    source_bytes: int,
) -> ExamComparisonView:
    """Build the UI Comparison Screen model cleanly handling Case A & Case B (skipped pre-exam)."""
    size_after = post_exam.target.total_bytes
    reduction = (
        round(100.0 * (1.0 - (size_after / source_bytes)), 1)
        if source_bytes > 0
        else 0.0
    )

    if pre_exam is None:
        rows = tuple(
            TopicComparisonRow(
                topic_id=t.topic_id,
                label=t.label,
                original_score_10=None,
                optimized_score_10=t.score_10,
                delta_score_10=None,
            )
            for t in post_exam.topics
        )
        return ExamComparisonView(
            has_original_exam=False,
            missing_original_exam_warning=True,
            hardware_mismatch_warning=False,
            rows=rows,
            overall_original_score_10=None,
            overall_optimized_score_10=post_exam.overall_score_10,
            size_before_bytes=source_bytes,
            size_after_bytes=size_after,
            size_reduction_pct=reduction,
        )

    pre_map = {t.topic_id: t for t in pre_exam.topics}
    rows_a: list[TopicComparisonRow] = []
    for t in post_exam.topics:
        orig = pre_map.get(t.topic_id)
        orig_score = orig.score_10 if orig is not None else None
        delta = round(t.score_10 - orig_score, 1) if orig_score is not None else None
        rows_a.append(
            TopicComparisonRow(
                topic_id=t.topic_id,
                label=t.label,
                original_score_10=orig_score,
                optimized_score_10=t.score_10,
                delta_score_10=delta,
            )
        )

    hw_mismatch = bool(
        pre_exam.numerics_key
        and post_exam.numerics_key
        and pre_exam.numerics_key != post_exam.numerics_key
    )
    return ExamComparisonView(
        has_original_exam=True,
        missing_original_exam_warning=False,
        hardware_mismatch_warning=hw_mismatch,
        rows=tuple(rows_a),
        overall_original_score_10=pre_exam.overall_score_10,
        overall_optimized_score_10=post_exam.overall_score_10,
        size_before_bytes=source_bytes,
        size_after_bytes=size_after,
        size_reduction_pct=reduction,
    )
