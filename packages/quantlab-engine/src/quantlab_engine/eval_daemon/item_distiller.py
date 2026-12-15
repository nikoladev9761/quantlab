"""In-memory lm-eval sample distiller (~2.5 GB -> <2 MB in RAM, §4.2 Mech 6)."""

from __future__ import annotations

import hashlib
from collections.abc import Mapping
from typing import Any

from quantlab_core.ir.report import PerItemOutcome

_TASK_CHANCE_MAP: dict[str, float] = {
    "mmlu": 0.25,
    "arc_challenge": 0.25,
    "arc_easy": 0.25,
    "hellaswag": 0.25,
    "winogrande": 0.50,
    "gsm8k": 0.0,
    "mbpp": 0.0,
    "humaneval": 0.0,
}


def task_chance_level(task_name: str) -> float:
    """Return canonical random-guess chance accuracy for an lm-eval task or subtask."""
    if task_name.startswith("mmlu"):
        return 0.25
    return _TASK_CHANCE_MAP.get(task_name, 0.25)


def _extract_prompt_text(sample: Mapping[str, Any]) -> str:
    doc = sample.get("doc")
    if isinstance(doc, Mapping):
        for k in ("question", "ctx", "query", "prompt", "goal", "sentence"):
            if k in doc and doc[k] is not None:
                return str(doc[k])
    args = sample.get("arguments")
    if args is not None:
        return str(args)[:512]
    return str(sample.get("doc_id", ""))


def _extract_correct_bit(sample: Mapping[str, Any]) -> int:
    for metric_key in ("acc_norm", "acc", "exact_match", "pass_at_1", "pass@1"):
        if metric_key in sample and sample[metric_key] is not None:
            try:
                return 1 if float(sample[metric_key]) >= 0.5 else 0
            except (TypeError, ValueError):
                pass
    metrics = sample.get("metrics")
    if isinstance(metrics, Mapping):
        for metric_key in ("acc_norm", "acc", "exact_match", "pass_at_1", "pass@1"):
            if metric_key in metrics and metrics[metric_key] is not None:
                return 1 if float(metrics[metric_key]) >= 0.5 else 0
    return 0


_FILTER_PRIORITY: dict[str, int] = {
    "flexible-extract": 0,
    "strict-match": 1,
    "create_test": 2,
    "none": 3,
}


def _deduplicate_filter_samples(sample_list: list[Mapping[str, Any]]) -> list[Mapping[str, Any]]:
    """Keep exactly one canonical filter entry per doc_id (e.g. gsm8k strict-match vs flexible-extract)."""
    by_doc: dict[int, tuple[int, Mapping[str, Any]]] = {}
    for idx, s in enumerate(sample_list):
        doc_id = int(s.get("doc_id", idx))
        filt = str(s.get("filter", "none") or "none")
        prio = _FILTER_PRIORITY.get(filt, 99)
        prev = by_doc.get(doc_id)
        if prev is None or prio < prev[0]:
            by_doc[doc_id] = (prio, s)
    return [by_doc[did][1] for did in sorted(by_doc.keys())]


def distill_lm_eval_samples(
    eval_results: Mapping[str, Any],
    *,
    requested_tasks: list[str] | tuple[str, ...] | None = None,
) -> dict[str, list[PerItemOutcome]]:
    """Distill lm_eval simple_evaluate(log_samples=True) results into compact RAM records.

    Merges MMLU subtasks (mmlu_abstract_algebra, ...) under consolidated 'mmlu' when 'mmlu'
    is requested so Topic slices and task-level bootstrap share identical item records.
    """
    raw_samples = eval_results.get("samples", {})
    req_set = set(requested_tasks or ())
    consolidate_mmlu = "mmlu" in req_set
    distilled: dict[str, list[PerItemOutcome]] = {}

    for raw_task_name, sample_list in raw_samples.items():
        if not isinstance(sample_list, list):
            continue
        target_task = (
            "mmlu"
            if (consolidate_mmlu and raw_task_name.startswith("mmlu_") and raw_task_name not in req_set)
            else raw_task_name
        )
        stratum = raw_task_name if raw_task_name.startswith("mmlu_") else "default"
        chance = task_chance_level(raw_task_name)
        bucket = distilled.setdefault(target_task, [])

        for idx, s in enumerate(_deduplicate_filter_samples(sample_list)):
            doc_id = int(s.get("doc_id", idx))
            prompt_str = _extract_prompt_text(s)
            p_hash = hashlib.sha256(f"{raw_task_name}:{doc_id}:{prompt_str}".encode()).hexdigest()[:16]
            bucket.append(
                PerItemOutcome(
                    task_id=target_task,
                    doc_id=doc_id,
                    prompt_sha256_64=p_hash,
                    correct=_extract_correct_bit(s),
                    chance=chance,
                    stratum=stratum,
                )
            )

    # Sort deterministically by (stratum, doc_id, prompt_sha256_64)
    for items in distilled.values():
        items.sort(key=lambda it: (it.stratum, it.doc_id, it.prompt_sha256_64))
    return distilled
