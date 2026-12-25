"""Unified DRY Topic Exam Runner serving both Pre-Optimization and Post-Optimization flows (§5.1)."""

from __future__ import annotations

import math
from pathlib import Path

from quantlab_core.gate_kernel import (
    GATE_CONSTANTS,
    collect_topic_items,
    partition_task_outcomes,
    required_tasks_for_topics,
)
from quantlab_core.gate_kernel.split import _stable_unit_float
from quantlab_core.ir import (
    ArtifactExamTarget,
    ExamItemRecord,
    ExamReportCard,
    ExamSpec,
    ExamTarget,
    ModelTopology,
    PerItemOutcome,
    TopicId,
    score_exam_card,
)
from quantlab_core.ports import QuantCodec

from quantlab_engine.cache import BaselineCache, compute_numerics_key
from quantlab_engine.eval_daemon.daemon import PersistentEvalDaemon
from quantlab_engine.scheduler.export_store import load_distilled_items_gz


def _dev_raw_fetch_limit(dev_limit: int) -> int:
    """Over-fetch enough leading docs so filtering to the 80% scoring split yields dev_limit items."""
    lim = max(1, int(dev_limit))
    return max(lim + 10, math.ceil(lim * 1.4))


def _select_aligned_dev_scoring_items(
    items: list[ExamItemRecord],
    *,
    task_id: str,
    dev_limit: int,
) -> list[ExamItemRecord]:
    """Select identical Quick Preview (dev) scoring-split docs for Source & harvested Artifact exams.

    Uses the per-item split-v1 hash threshold (`u >= qualification_fraction`) ordered by
    `(stratum, doc_id)` so selection is strictly inside the 80% scoring split AND invariant to
    whether `items` came from a full harvested task or a bounded live `dev` fetch.
    """
    if not items:
        return []
    split_seed = int(GATE_CONSTANTS["split_seed"])
    q_frac = float(GATE_CONSTANTS["qualification_fraction"])
    ordered = sorted(items, key=lambda it: (it.stratum, int(it.doc_id), it.prompt_sha256_64))
    scoring = [
        it
        for it in ordered
        if _stable_unit_float(split_seed, task_id, str(it.stratum), int(it.doc_id)) >= q_frac
    ]
    if not scoring:
        part = partition_task_outcomes(ordered, task_id=task_id)
        scoring = [ordered[i] for i in part.all_scoring_indices] or ordered
    return scoring[: max(1, int(dev_limit))]


class ExamRunner:
    """Single parameterized TopicExamService handling source & artifact exams cleanly."""

    def __init__(
        self,
        daemon: PersistentEvalDaemon,
        baseline_cache: BaselineCache | None = None,
    ) -> None:
        self.daemon = daemon
        self.baseline_cache = baseline_cache if baseline_cache is not None else BaselineCache()

    def run_exam(
        self,
        *,
        target: ExamTarget,
        spec: ExamSpec,
        model_source: str,
        topo: ModelTopology,
        codec: QuantCodec | None = None,
        dev_limit: int = 50,
    ) -> ExamReportCard:
        numerics_key = self.daemon.hardware.numerics_key or compute_numerics_key(self.daemon.hardware)
        req_tasks = required_tasks_for_topics(spec.selected_topics)
        cache_keys: dict[str, str] = {}
        by_task: dict[str, list[ExamItemRecord]] = {}
        is_full = spec.suite_mode == "full"
        live_limit = None if is_full else _dev_raw_fetch_limit(dev_limit)

        if isinstance(target, ArtifactExamTarget):
            # Harvest already-gated distilled items/candidate.jsonl.gz first (0 GPU time on covered items!)
            art_dir = Path(target.artifact_dir) if target.artifact_dir else None
            harvested: dict[str, list[ExamItemRecord]] = {}
            if art_dir is not None and (art_dir / "items" / "candidate.jsonl.gz").exists():
                harvested = load_distilled_items_gz(art_dir / "items" / "candidate.jsonl.gz")

            uncovered_tasks: list[str] = []
            for t in req_tasks:
                if harvested.get(t):
                    if is_full:
                        by_task[t] = harvested[t]
                    else:
                        by_task[t] = _select_aligned_dev_scoring_items(
                            harvested[t], task_id=t, dev_limit=dev_limit
                        )
                    cache_keys[t] = f"reused:{art_dir / 'items' / 'candidate.jsonl.gz'}"
                elif t.startswith("mmlu_") and "mmlu" in harvested and harvested["mmlu"]:
                    sub_items = [
                        it for it in harvested["mmlu"] if it.stratum in (t, t[len("mmlu_") :])
                    ]
                    if sub_items:
                        by_task[t] = (
                            sub_items
                            if is_full
                            else _select_aligned_dev_scoring_items(
                                sub_items, task_id=t, dev_limit=dev_limit
                            )
                        )
                        cache_keys[t] = f"reused:{art_dir / 'items' / 'candidate.jsonl.gz'}#{t}"
                    else:
                        uncovered_tasks.append(t)
                else:
                    uncovered_tasks.append(t)

            if uncovered_tasks:
                if codec is None or art_dir is None:
                    raise ValueError(
                        f"Uncovered tasks {uncovered_tasks} require codec and artifact_dir"
                    )
                scored = self.daemon.score_items_for_exam(
                    model_source,
                    topo,
                    uncovered_tasks,
                    codec=codec,
                    candidate=art_dir,
                    limit=live_limit,
                )
                for k, v in scored.items():
                    if is_full:
                        by_task[k] = v
                    else:
                        by_task[k] = _select_aligned_dev_scoring_items(
                            v, task_id=k, dev_limit=dev_limit
                        )

        else:
            # SourceExamTarget: check whole-task BaselineCache (only for Full Baseline Mode!)
            missing_tasks: list[str] = []
            cached_whole_mmlu = (
                self.baseline_cache.get(topo.behavior_fingerprint, numerics_key, "mmlu")
                if is_full
                else None
            )
            for t in req_tasks:
                cached = (
                    self.baseline_cache.get(topo.behavior_fingerprint, numerics_key, t)
                    if is_full
                    else None
                )
                if cached is not None:
                    by_task[t] = [
                        ExamItemRecord(
                            task_id=it.task_id,
                            doc_id=it.doc_id,
                            prompt_sha256_64=it.prompt_sha256_64,
                            correct=it.correct,
                            chance=it.chance,
                            stratum=it.stratum,
                        )
                        for it in cached
                    ]
                    cache_keys[t] = f"hit:{t}"
                elif is_full and t.startswith("mmlu_") and cached_whole_mmlu:
                    sub_items = [
                        ExamItemRecord(
                            task_id=t,
                            doc_id=it.doc_id,
                            prompt_sha256_64=it.prompt_sha256_64,
                            correct=it.correct,
                            chance=it.chance,
                            stratum=it.stratum,
                        )
                        for it in cached_whole_mmlu
                        if it.stratum in (t, t[len("mmlu_") :])
                    ]
                    if sub_items:
                        by_task[t] = sub_items
                        cache_keys[t] = f"hit:mmlu#{t}"
                    else:
                        missing_tasks.append(t)
                else:
                    missing_tasks.append(t)

            if missing_tasks:
                scored = self.daemon.score_items_for_exam(
                    model_source, topo, missing_tasks, limit=live_limit
                )
                for tname, recs in scored.items():
                    if is_full:
                        by_task[tname] = recs
                        pop_key = self.baseline_cache.put(
                            topo.behavior_fingerprint,
                            numerics_key,
                            tname,
                            [
                                PerItemOutcome(
                                    r.task_id, r.doc_id, r.prompt_sha256_64, r.correct, r.chance, r.stratum
                                )
                                for r in recs
                            ],
                            is_whole_task=True,
                        )
                        if pop_key:
                            cache_keys[tname] = pop_key
                    else:
                        by_task[tname] = _select_aligned_dev_scoring_items(
                            recs, task_id=tname, dev_limit=dev_limit
                        )

        # Group harvested/evaluated items by TopicId (partitioned per underlying task_id for split-v1 parity)
        raw_by_topic: dict[TopicId, list[ExamItemRecord]] = {}
        n_scoring_by_topic: dict[TopicId, int] = {}
        for topic_id in spec.selected_topics:
            t_items = collect_topic_items(topic_id, by_task)
            raw_by_topic[topic_id] = t_items
            by_underlying: dict[str, list[ExamItemRecord]] = {}
            for rec in t_items:
                by_underlying.setdefault(rec.task_id, []).append(rec)
            n_score = 0
            for sub_tid in sorted(by_underlying.keys()):
                part = partition_task_outcomes(by_underlying[sub_tid], task_id=sub_tid)
                n_score += len(part.all_scoring_indices)
            n_scoring_by_topic[topic_id] = n_score

        return score_exam_card(
            target,
            spec,
            raw_by_topic,
            numerics_key=numerics_key,
            cache_keys_populated=cache_keys,
            n_scoring_by_topic=n_scoring_by_topic,
        )
