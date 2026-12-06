"""Main statistical GateKernel decision & ArtifactStore publication verifier."""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence

import numpy as np

from quantlab_core.gate_kernel.bootstrap import paired_stratified_bootstrap
from quantlab_core.gate_kernel.constants import GATE_CONSTANTS
from quantlab_core.gate_kernel.split import partition_task_outcomes
from quantlab_core.gate_kernel.topic_slices import collect_topic_items
from quantlab_core.ir.exam import MIN_FULL_FLOOR_SCORING_ITEMS, SMALL_SLICE_FLOOR
from quantlab_core.ir.recipe import GateIntegrityError, RecipeIR
from quantlab_core.ir.report import GateDecision, PerItemOutcome, TaskGateResult
from quantlab_core.ir.topology import GatePolicy


def _group_by_stratum(
    baseline_list: Sequence[PerItemOutcome],
    candidate_list: Sequence[PerItemOutcome],
    indices: Sequence[int],
) -> tuple[list[np.ndarray], list[np.ndarray]]:
    by_stratum_b: dict[str, list[int]] = {}
    by_stratum_c: dict[str, list[int]] = {}
    for idx in indices:
        b = baseline_list[idx]
        c = candidate_list[idx]
        stratum = b.stratum or "default"
        by_stratum_b.setdefault(stratum, []).append(int(b.correct))
        by_stratum_c.setdefault(stratum, []).append(int(c.correct))
    b_arrays = [np.asarray(by_stratum_b[s], dtype=np.float64) for s in sorted(by_stratum_b.keys())]
    c_arrays = [np.asarray(by_stratum_c[s], dtype=np.float64) for s in sorted(by_stratum_b.keys())]
    return b_arrays, c_arrays


def _align_task_outcomes(
    base_items: Sequence[PerItemOutcome],
    cand_items: Sequence[PerItemOutcome],
) -> tuple[list[PerItemOutcome], list[PerItemOutcome]]:
    cand_map = {(it.doc_id, it.prompt_sha256_64): it for it in cand_items}
    aligned_b: list[PerItemOutcome] = []
    aligned_c: list[PerItemOutcome] = []
    for b in base_items:
        c = cand_map.get((b.doc_id, b.prompt_sha256_64))
        if c is not None:
            aligned_b.append(b)
            aligned_c.append(c)
    return aligned_b, aligned_c


def evaluate_gate(
    *,
    recipe: RecipeIR,
    policy: GatePolicy,
    alpha_used: float,
    baseline_items: Mapping[str, Sequence[PerItemOutcome]],
    candidate_items: Mapping[str, Sequence[PerItemOutcome]],
    suite_tasks: Sequence[str] | None = None,
    aborted_after: str | None = None,
    resamples: int | None = None,
) -> GateDecision:
    """Compute exact split-v1 paired stratified bootstrap gate decision."""
    policy.validate()
    recipe.validate(test_mode=policy.test_mode)

    chance_margin = float(GATE_CONSTANTS["chance_margin"])
    min_inf_tasks = int(GATE_CONSTANTS["min_informative_tasks"])
    default_floor = float(policy.floor_task) if policy.floor_task is not None else 0.0
    tasks = list(suite_tasks) if suite_tasks is not None else sorted(baseline_items.keys())

    if aborted_after is not None:
        return GateDecision(
            passed=False,
            status="ABORTED_FUTILE",
            alpha_used=alpha_used,
            ratio_avg=0.0,
            lb_avg=0.0,
            threshold_avg=policy.threshold_avg,
            task_results=(),
            aborted_after=aborted_after,
            failure_reasons=(f"Stratified futility aborted after {aborted_after}",),
        )

    task_strata: dict[str, tuple[list[np.ndarray], list[np.ndarray]]] = {}
    task_meta: dict[str, tuple[int, int, bool, float, bool, bool]] = {}
    informative_suite_tasks: list[str] = []
    failure_reasons: list[str] = []

    for task_id in tasks:
        b_raw = baseline_items.get(task_id, ())
        c_raw = candidate_items.get(task_id, ())
        aligned_b, aligned_c = _align_task_outcomes(b_raw, c_raw)
        if not aligned_b:
            failure_reasons.append(f"Missing aligned outcomes for suite task '{task_id}'")
            task_meta[task_id] = (0, 0, False, default_floor, False, False)
            task_strata[task_id] = ([], [])
            continue

        part = partition_task_outcomes(aligned_b, task_id=task_id)
        qual_idx = part.qual_indices
        score_idx = part.all_scoring_indices

        if qual_idx:
            q_acc = sum(aligned_b[i].correct for i in qual_idx) / len(qual_idx)
            q_chance = sum(aligned_b[i].chance for i in qual_idx) / len(qual_idx)
            informative = (q_acc - q_chance) >= chance_margin
        else:
            b_acc = sum(it.correct for it in aligned_b) / len(aligned_b)
            b_chance = sum(it.chance for it in aligned_b) / len(aligned_b)
            informative = (b_acc - b_chance) >= chance_margin

        if informative:
            informative_suite_tasks.append(task_id)
        task_meta[task_id] = (len(qual_idx), len(score_idx), informative, default_floor, False, False)
        task_strata[task_id] = _group_by_stratum(aligned_b, aligned_c, score_idx)

    # Option A user-selected TopicId slices (partitioned per underlying task_id for split-v1 parity)
    for topic in policy.user_topics:
        slice_key = f"topic:{topic}"
        b_topic = collect_topic_items(topic, baseline_items)  # type: ignore[arg-type]
        c_topic = collect_topic_items(topic, candidate_items)  # type: ignore[arg-type]
        c_by_key = {(it.task_id, it.doc_id, it.prompt_sha256_64): it for it in c_topic}
        grouped_b: dict[str, list[PerItemOutcome]] = {}
        grouped_c: dict[str, list[PerItemOutcome]] = {}
        for b_item in b_topic:
            c_item = c_by_key.get((b_item.task_id, b_item.doc_id, b_item.prompt_sha256_64))
            if c_item is not None:
                grouped_b.setdefault(b_item.task_id, []).append(b_item)
                grouped_c.setdefault(b_item.task_id, []).append(c_item)

        if not grouped_b:
            failure_reasons.append(f"Missing aligned outcomes for user topic '{topic}'")
            task_meta[slice_key] = (0, 0, True, default_floor, False, True)
            task_strata[slice_key] = ([], [])
            continue

        aligned_b: list[PerItemOutcome] = []
        aligned_c: list[PerItemOutcome] = []
        qual_idx: list[int] = []
        score_idx: list[int] = []
        for sub_task_id in sorted(grouped_b.keys()):
            sub_b = grouped_b[sub_task_id]
            sub_c = grouped_c[sub_task_id]
            offset = len(aligned_b)
            aligned_b.extend(sub_b)
            aligned_c.extend(sub_c)
            part = partition_task_outcomes(sub_b, task_id=sub_task_id)
            qual_idx.extend(offset + idx for idx in part.qual_indices)
            score_idx.extend(offset + idx for idx in part.all_scoring_indices)

        if qual_idx:
            q_acc = sum(aligned_b[i].correct for i in qual_idx) / len(qual_idx)
            q_chance = sum(aligned_b[i].chance for i in qual_idx) / len(qual_idx)
            informative = (q_acc - q_chance) >= chance_margin
        else:
            b_acc = sum(it.correct for it in aligned_b) / len(aligned_b)
            b_chance = sum(it.chance for it in aligned_b) / len(aligned_b)
            informative = (b_acc - b_chance) >= chance_margin

        small_slice = len(score_idx) < MIN_FULL_FLOOR_SCORING_ITEMS
        topic_floor = (
            min(default_floor, SMALL_SLICE_FLOOR) if (small_slice and policy.floor_task is not None) else default_floor
        )
        task_meta[slice_key] = (len(qual_idx), len(score_idx), informative, topic_floor, small_slice, True)
        task_strata[slice_key] = _group_by_stratum(aligned_b, aligned_c, score_idx)

    per_task_boot, ratio_avg, lb_avg = paired_stratified_bootstrap(
        task_strata,
        informative_suite_tasks,
        alpha=alpha_used,
        resamples=resamples,
    )

    task_results: list[TaskGateResult] = []
    if len(informative_suite_tasks) < min_inf_tasks and not policy.test_mode:
        failure_reasons.append(
            f"Too few informative suite tasks: {len(informative_suite_tasks)} < {min_inf_tasks}"
        )

    for key in list(tasks) + [f"topic:{t}" for t in policy.user_topics]:
        n_qual, n_score, informative, floor, small_slice, is_user_topic = task_meta[key]
        b_mean, c_mean, pt_ratio, lb_ratio = per_task_boot.get(key, (0.0, 0.0, 0.0, 0.0))
        if informative and policy.floor_task is not None:
            task_ok = lb_ratio >= floor
            if not task_ok:
                failure_reasons.append(
                    f"{key} LB(r)={lb_ratio:.4f} < floor {floor:.4f}"
                )
        else:
            task_ok = True
        task_results.append(
            TaskGateResult(
                task_id=key,
                n_qual=n_qual,
                n_scoring=n_score,
                baseline_acc=round(b_mean, 6),
                candidate_acc=round(c_mean, 6),
                ratio=round(pt_ratio, 6),
                lb_ratio=round(lb_ratio, 6),
                floor=floor,
                informative=informative,
                passed=task_ok,
                small_slice_floor_used=small_slice,
                is_user_topic=is_user_topic,
            )
        )

    if lb_avg < policy.threshold_avg:
        failure_reasons.append(f"Aggregate LB(R)={lb_avg:.4f} < T={policy.threshold_avg:.4f}")

    passed = len(failure_reasons) == 0
    return GateDecision(
        passed=passed,
        status="PASS" if passed else "NO_PASS",
        alpha_used=alpha_used,
        ratio_avg=round(ratio_avg, 6),
        lb_avg=round(lb_avg, 6),
        threshold_avg=policy.threshold_avg,
        task_results=tuple(task_results),
        aborted_after=None,
        failure_reasons=tuple(failure_reasons),
    )


def verify_publish_allowed(
    *,
    recipe: RecipeIR,
    policy: GatePolicy,
    alpha_used: float,
    baseline_items: Mapping[str, Sequence[PerItemOutcome]],
    candidate_items: Mapping[str, Sequence[PerItemOutcome]],
    suite_tasks: Sequence[str],
) -> GateDecision:
    """Independent publication gate asserted inside ArtifactStore.publish() (Invariant 1)."""
    if not policy.publish:
        raise GateIntegrityError("Publication refused: GatePolicy.publish is False (test-only run)")
    if policy.min_bits_per_weight < 4.0:
        raise GateIntegrityError("Publication refused: min_bits_per_weight < 4.0")

    # Never pass test_mode=True when checking artifact publishability for >=4-bit
    try:
        recipe.validate(test_mode=False)
    except ValueError as exc:
        raise GateIntegrityError(f"Publication refused: {exc}") from exc

    budget = round(1.0 - policy.familywise_confidence, 12)
    if alpha_used <= 0.0:
        raise GateIntegrityError(f"Publication refused: alpha_used must be positive, got {alpha_used}")
    if alpha_used > budget + 1e-12:
        raise GateIntegrityError(
            f"Publication refused: alpha_used={alpha_used:.6f} exceeds familywise error budget {budget:.6f}"
        )
    if policy.alpha_schedule and math.fsum(policy.alpha_schedule) > budget + 1e-12:
        raise GateIntegrityError("Publication refused: alpha_schedule exceeds familywise error budget")

    for req_task in suite_tasks:
        if req_task not in candidate_items or not candidate_items[req_task]:
            raise GateIntegrityError(
                f"Publication refused: incomplete suite coverage (missing '{req_task}')"
            )

    decision = evaluate_gate(
        recipe=recipe,
        policy=policy,
        alpha_used=alpha_used,
        baseline_items=baseline_items,
        candidate_items=candidate_items,
        suite_tasks=suite_tasks,
    )
    if not decision.passed:
        raise GateIntegrityError(
            "Publication refused by independent GateKernel check: "
            + "; ".join(decision.failure_reasons)
        )
    return decision
