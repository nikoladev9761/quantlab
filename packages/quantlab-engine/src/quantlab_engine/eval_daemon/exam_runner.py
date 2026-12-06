"""Unified DRY Topic Exam Runner serving both Pre-Optimization and Post-Optimization flows (§5.1)."""

from __future__ import annotations

from pathlib import Path

from quantlab_core.gate_kernel import (
    collect_topic_items,
    partition_task_outcomes,
    required_tasks_for_topics,
)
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
        numerics_key = compute_numerics_key(self.daemon.hardware)
        req_tasks = required_tasks_for_topics(spec.selected_topics)
        cache_keys: dict[str, str] = {}
        by_task: dict[str, list[ExamItemRecord]] = {}
        is_full = spec.suite_mode == "full"
        limit = None if is_full else dev_limit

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
                        # Quick Preview samples strictly inside 80% scoring split from harvested items
                        part = partition_task_outcomes(harvested[t], task_id=t)
                        score_items = [harvested[t][i] for i in part.all_scoring_indices]
                        by_task[t] = score_items[:dev_limit]
                    cache_keys[t] = f"reused:{art_dir / 'items' / 'candidate.jsonl.gz'}"
                elif t.startswith("mmlu_") and "mmlu" in harvested and harvested["mmlu"]:
                    sub_items = [
                        it for it in harvested["mmlu"] if it.stratum in (t, t[len("mmlu_") :])
                    ]
                    if sub_items:
                        part = partition_task_outcomes(sub_items, task_id=t)
                        picked = (
                            sub_items
                            if is_full
                            else [sub_items[i] for i in part.all_scoring_indices][:dev_limit]
                        )
                        by_task[t] = picked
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
                    limit=limit,
                )
                for k, v in scored.items():
                    if is_full:
                        by_task[k] = v
                    else:
                        part = partition_task_outcomes(v, task_id=k)
                        by_task[k] = [v[i] for i in part.all_scoring_indices][:dev_limit] or v[:dev_limit]

        else:
            # SourceExamTarget: check whole-task BaselineCache (only for Full Baseline Mode!)
            missing_tasks: list[str] = []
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
                else:
                    missing_tasks.append(t)

            if missing_tasks:
                scored = self.daemon.score_items_for_exam(
                    model_source, topo, missing_tasks, limit=limit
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
                        part = partition_task_outcomes(recs, task_id=tname)
                        by_task[tname] = [recs[i] for i in part.all_scoring_indices][:dev_limit] or recs[:dev_limit]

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
