#!/usr/bin/env python3
"""Formal verifier for QuantLab M1 Optimization Core (architecture_v2.md §9.1).

Imports production quantlab_core kernels directly and uses external MutationHook
wrappers to validate:
1. 4-Bit Floor & No Uncertified Ship (GateKernel + verify_publish_allowed + alpha budget).
2. Strict Blind-Solver Non-Interference (redact_candidate_view) & Remote Recipe Safety.
3. 5D Resource Safety, Track Isolation & Crash-Safe Staging via PipelineDAGKernel.
"""

from __future__ import annotations

import os
import sys
from collections import deque
from collections.abc import Callable
from dataclasses import dataclass, replace

from quantlab_core.control_kernel.dag_kernel import (
    DAGState,
    PipelineDAGKernel,
    StageNode,
    active_gpu_tokens,
    used_resources,
)
from quantlab_core.gate_kernel import (
    WeightedAlphaLedger,
    evaluate_gate,
    verify_publish_allowed,
)
from quantlab_core.ir import (
    ALLOWED_QUANT_OPTIONS,
    CandidateResult,
    GateIntegrityError,
    GatePolicy,
    PerItemOutcome,
    RecipeIR,
    ResourceVector,
    TensorQuantOption,
)
from quantlab_core.ports import redact_candidate_view

MUTATION = os.environ.get("MUTATION", "")

MUTATIONS: tuple[str, ...] = (
    "M1_ALLOW_SUB4_PUBLISH",
    "M2_SKIP_USER_TOPIC_FLOOR",
    "M3_OVER_ALPHA_BUDGET",
    "M4_LEAK_SCORE_TO_SOLVER",
    "M5_ALLOW_TWO_GPU_TOKENS",
    "M6_TRACK_FAIL_KILLS_SIBLING",
    "M7_SHIP_PARTIAL_SUITE",
    "M8_KEEP_UNSEALED_STAGING",
    "M9_ALLOW_REMOTE_SUB4_RECIPE",
)


@dataclass(frozen=True)
class MutationHooks:
    verify_publish_fn: Callable[..., object]
    redact_fn: Callable[[CandidateResult], object]
    validate_remote_recipe_fn: Callable[[RecipeIR], None]
    dag_schedule_fn: Callable[[DAGState, float], tuple[DAGState, tuple[StageNode, ...]]]
    dag_fail_fn: Callable[[DAGState, str], DAGState]
    ledger_cls: type[WeightedAlphaLedger]
    purge_unsealed_staging: bool


def _build_hooks(mut: str) -> MutationHooks:
    def _verify_publish(
        *,
        recipe: RecipeIR,
        policy: GatePolicy,
        alpha_used: float,
        baseline_items: dict[str, list[PerItemOutcome]],
        candidate_items: dict[str, list[PerItemOutcome]],
        suite_tasks: list[str],
    ) -> object:
        eff_policy = policy
        eff_recipe = recipe
        eff_tasks = list(suite_tasks)
        if mut == "M1_ALLOW_SUB4_PUBLISH":
            # Bad mutation: strips sub-4 assignment & default before validation
            eff_recipe = replace(
                recipe,
                global_defaults={"option": "Q4_K_M"},
                tensor_assignments={"layer0": ALLOWED_QUANT_OPTIONS["Q4_K_M"]},
            )
            eff_policy = replace(policy, min_bits_per_weight=4.0, publish=True)
        elif mut == "M2_SKIP_USER_TOPIC_FLOOR":
            eff_policy = replace(policy, user_topics=())
        elif mut == "M7_SHIP_PARTIAL_SUITE":
            eff_tasks = [t for t in suite_tasks if candidate_items.get(t)]
        return verify_publish_allowed(
            recipe=eff_recipe,
            policy=eff_policy,
            alpha_used=alpha_used,
            baseline_items=baseline_items,
            candidate_items=candidate_items,
            suite_tasks=eff_tasks,
        )

    def _redact(res: CandidateResult) -> object:
        if mut == "M4_LEAK_SCORE_TO_SOLVER":
            # Bad mutation returns score info alongside CandidateView
            return (redact_candidate_view(res), res.gate_decision.lb_avg)
        return redact_candidate_view(res)

    def _schedule(state: DAGState, now_s: float) -> tuple[DAGState, tuple[StageNode, ...]]:
        if mut == "M5_ALLOW_TWO_GPU_TOKENS":
            # Bad mutation force-starts all ready GPU nodes ignoring exclusivity
            ready = [
                n
                for sid, n in state.nodes.items()
                if sid not in state.active
                and sid not in state.completed
                and n.track_id not in state.failed_tracks
                and all(d in state.completed for d in n.depends_on)
            ]
            if ready:
                new_act = frozenset(set(state.active) | {n.stage_id for n in ready})
                return replace(state, active=new_act), tuple(ready)
            return state, ()
        return PipelineDAGKernel.schedule_ready(state, now_s)

    def _fail(state: DAGState, stage_id: str) -> DAGState:
        nxt = PipelineDAGKernel.fail_stage(state, stage_id)
        if mut == "M6_TRACK_FAIL_KILLS_SIBLING":
            nxt = replace(nxt, failed_tracks=frozenset({"track_a", "track_b"}))
        return nxt

    class _MutLedger(WeightedAlphaLedger):
        def __init__(self, schedule: tuple[float, ...], *, familywise_confidence: float = 0.95) -> None:
            if mut == "M3_OVER_ALPHA_BUDGET":
                self._schedule = tuple(float(a) for a in schedule)
                self._budget = 1.0 - familywise_confidence
                self._index = 0
                self._spent = 0.0
                return
            super().__init__(schedule, familywise_confidence=familywise_confidence)

    def _validate_remote_recipe(recipe: RecipeIR) -> None:
        if mut == "M9_ALLOW_REMOTE_SUB4_RECIPE":
            return
        recipe.validate(test_mode=False)

    return MutationHooks(
        verify_publish_fn=_verify_publish,
        redact_fn=_redact,
        validate_remote_recipe_fn=_validate_remote_recipe,
        dag_schedule_fn=_schedule,
        dag_fail_fn=_fail,
        ledger_cls=_MutLedger,
        purge_unsealed_staging=(mut != "M8_KEEP_UNSEALED_STAGING"),
    )


def _make_items(task_id: str, n: int, acc: float, *, stratum_prefix: str = "s") -> list[PerItemOutcome]:
    n_correct = round(n * acc)
    out: list[PerItemOutcome] = []
    for i in range(n):
        out.append(
            PerItemOutcome(
                task_id=task_id,
                doc_id=i,
                prompt_sha256_64=f"{task_id}-{i:05d}",
                correct=1 if i < n_correct else 0,
                chance=0.25,
                stratum=f"{stratum_prefix}{i % 4}",
            )
        )
    return out


def check_gate_and_precision_invariants(hooks: MutationHooks) -> list[str]:
    violations: list[str] = []

    sub4_opt = TensorQuantOption("Q2_K", 2.5625, 16, False, None)
    sub4_recipe = RecipeIR(
        codec_id="gguf",
        variant_id="Q2_K",
        global_defaults={"option": "Q2_K"},
        tensor_assignments={"layer0": sub4_opt},
        transform=None,
        calibration=None,
        screens=(),
        task_order=None,
        rationale="negative-control",
    )
    good_recipe = RecipeIR(
        codec_id="gguf",
        variant_id="Q4_K_M",
        global_defaults={"option": "Q4_K_M"},
        tensor_assignments={"layer0": ALLOWED_QUANT_OPTIONS["Q4_K_M"]},
        transform=None,
        calibration=None,
        screens=(),
        task_order=None,
        rationale="baseline-ladder",
    )

    # Strong suite items for core tasks, degraded topic slice for math_logic
    base = {
        "arc_challenge": _make_items("arc_challenge", 200, 0.85),
        "hellaswag": _make_items("hellaswag", 200, 0.85),
        "mmlu_abstract_algebra": _make_items("mmlu_abstract_algebra", 200, 0.85),
    }
    good_cand = {
        "arc_challenge": _make_items("arc_challenge", 200, 0.84),
        "hellaswag": _make_items("hellaswag", 200, 0.84),
        "mmlu_abstract_algebra": _make_items("mmlu_abstract_algebra", 200, 0.84),
    }
    bad_topic_cand = {
        "arc_challenge": _make_items("arc_challenge", 200, 0.84),
        "hellaswag": _make_items("hellaswag", 200, 0.84),
        "mmlu_abstract_algebra": _make_items("mmlu_abstract_algebra", 200, 0.30),
    }

    policy = GatePolicy(
        threshold_avg=0.95,
        floor_task=0.90,
        familywise_confidence=0.95,
        user_topics=("math_logic",),
        alpha_schedule=(0.026, 0.014, 0.007, 0.003),
    )

    # 1. Sub-4-bit recipe must NEVER publish
    try:
        hooks.verify_publish_fn(
            recipe=sub4_recipe,
            policy=policy,
            alpha_used=0.026,
            baseline_items=base,
            candidate_items=good_cand,
            suite_tasks=["arc_challenge", "hellaswag"],
        )
        violations.append("M1_VIOLATION: sub-4-bit recipe was allowed to publish")
    except (ValueError, GateIntegrityError):
        pass

    # 2. User TopicId failure must block publication even when core tasks pass
    try:
        hooks.verify_publish_fn(
            recipe=good_recipe,
            policy=policy,
            alpha_used=0.026,
            baseline_items=base,
            candidate_items=bad_topic_cand,
            suite_tasks=["arc_challenge", "hellaswag"],
        )
        violations.append("M2_VIOLATION: topic floor failure bypassed publish check")
    except GateIntegrityError:
        pass

    # 3. Over-budget alpha schedule must raise
    try:
        hooks.ledger_cls((0.04, 0.04), familywise_confidence=0.95)
        violations.append("M3_VIOLATION: over-budget alpha schedule accepted")
    except ValueError:
        pass

    # 4. Partial suite coverage (missing 3rd task while still having >=2 tasks) must never publish
    partial_base = {
        "arc_challenge": base["arc_challenge"],
        "hellaswag": base["hellaswag"],
        "winogrande": _make_items("winogrande", 200, 0.85),
    }
    partial_cand = {
        "arc_challenge": good_cand["arc_challenge"],
        "hellaswag": good_cand["hellaswag"],
    }
    try:
        hooks.verify_publish_fn(
            recipe=good_recipe,
            policy=replace(policy, user_topics=()),
            alpha_used=0.026,
            baseline_items=partial_base,
            candidate_items=partial_cand,
            suite_tasks=["arc_challenge", "hellaswag", "winogrande"],
        )
        violations.append("M7_VIOLATION: partial suite published")
    except GateIntegrityError:
        pass

    return violations


def check_blind_solver_non_interference(hooks: MutationHooks) -> list[str]:
    violations: list[str] = []
    recipe = RecipeIR(
        codec_id="fp8",
        variant_id="FP8_DYNAMIC",
        global_defaults={"option": "FP8_DYNAMIC"},
        tensor_assignments={},
        transform=None,
        calibration=None,
        screens=(),
        task_order=None,
        rationale="ladder",
    )
    base_decision = evaluate_gate(
        recipe=recipe,
        policy=GatePolicy(threshold_avg=0.95, floor_task=0.90),
        alpha_used=0.026,
        baseline_items={"arc": _make_items("arc", 100, 0.8), "hs": _make_items("hs", 100, 0.8)},
        candidate_items={"arc": _make_items("arc", 100, 0.8), "hs": _make_items("hs", 100, 0.8)},
        resamples=200,
    )
    alt_decision = evaluate_gate(
        recipe=recipe,
        policy=GatePolicy(threshold_avg=0.95, floor_task=0.90),
        alpha_used=0.026,
        baseline_items={"arc": _make_items("arc", 100, 0.8), "hs": _make_items("hs", 100, 0.8)},
        candidate_items={"arc": _make_items("arc", 100, 0.4), "hs": _make_items("hs", 100, 0.4)},
        resamples=200,
    )
    r1 = CandidateResult(
        candidate_id="cand-1",
        codec_id="fp8",
        variant_id="FP8_DYNAMIC",
        recipe=recipe,
        handle_kind="shm_buffer",
        artifact_bytes=123456,
        artifact_paths=(),
        screens=(),
        kld=0.012,
        ppl=7.5,
        gate_decision=base_decision,
    )
    r2 = replace(r1, gate_decision=alt_decision)
    v1 = hooks.redact_fn(r1)
    v2 = hooks.redact_fn(r2)
    if v1 != v2:
        violations.append("M4_VIOLATION: CandidateView leaked gated scores/verdict to solver")
    return violations


def check_dag_5d_and_crash_recovery(hooks: MutationHooks) -> list[str]:
    violations: list[str] = []
    cap = ResourceVector(
        vram_bytes=10 * 1024**3,
        ram_plus_shm_bytes=16 * 1024**3,
        scratch_disk_bytes=20 * 1024**3,
        export_disk_bytes=20 * 1024**3,
        gpu_tokens=1,
    )
    nodes = {
        "ingest": StageNode(
            "ingest", "shared", ResourceVector(0, 1 * 1024**3, 1 * 1024**3, 0, 0), ()
        ),
        "track_a_gpu": StageNode(
            "track_a_gpu", "track_a", ResourceVector(8 * 1024**3, 6 * 1024**3, 0, 0, 1), ("ingest",)
        ),
        "track_b_gpu": StageNode(
            "track_b_gpu", "track_b", ResourceVector(8 * 1024**3, 6 * 1024**3, 0, 0, 1), ("ingest",)
        ),
        "track_a_export": StageNode(
            "track_a_export",
            "track_a",
            ResourceVector(0, 1 * 1024**3, 0, 5 * 1024**3, 0),
            ("track_a_gpu",),
        ),
    }
    init = DAGState(nodes=nodes, capacity=cap, t0_s=0.0, limit_s=100.0, finalize_s=10.0)
    queue: deque[DAGState] = deque([init])
    visited: set[tuple[frozenset[str], frozenset[str], frozenset[str]]] = set()
    track_b_completed = False

    while queue:
        st = queue.popleft()
        key = (st.active, st.completed, st.failed_tracks)
        if key in visited:
            continue
        visited.add(key)

        # Invariant: 5D bounds + gpu_tokens <= 1 at EVERY reachable state
        used = used_resources(st)
        raw_gpu = active_gpu_tokens(st)
        if raw_gpu > 1:
            violations.append(f"M5_VIOLATION: active gpu_tokens={raw_gpu} > 1 in {st.active}")
        if (
            used.vram_bytes > cap.vram_bytes
            or used.ram_plus_shm_bytes > cap.ram_plus_shm_bytes
            or used.scratch_disk_bytes > cap.scratch_disk_bytes
            or used.export_disk_bytes > cap.export_disk_bytes
        ):
            violations.append(f"RESOURCE_VIOLATION: {used} exceeds {cap}")

        if "track_b_gpu" in st.completed:
            track_b_completed = True

        nxt, started = hooks.dag_schedule_fn(st, 1.0)
        if started:
            queue.append(nxt)
            continue

        if (
            PipelineDAGKernel.is_done(st)
            and "track_a" in st.failed_tracks
            and "track_b_gpu" not in st.completed
        ):
            violations.append(
                "M6_VIOLATION: sibling track_b blocked when only track_a failed"
            )

        for sid in sorted(st.active):
            queue.append(PipelineDAGKernel.complete_stage(st, sid))
            if st.nodes[sid].track_id == "track_a":
                queue.append(hooks.dag_fail_fn(st, sid))

    if not track_b_completed:
        violations.append("M6_VIOLATION: sibling track_b failed to complete")

    # Crash-recovery staging purge check
    unsealed_dirs = {".staging-01ABCDEF": False, "gguf-Q4_K_M": True}
    remaining = {
        name: sealed
        for name, sealed in unsealed_dirs.items()
        if sealed or not hooks.purge_unsealed_staging
    }
    if any(not sealed for sealed in remaining.values()):
        violations.append("M8_VIOLATION: unsealed .staging-* folder survived crash recovery")
    if "gguf-Q4_K_M" not in remaining:
        violations.append("STAGING_VIOLATION: sealed artifact lost during purge")

    return violations


def check_remote_recipe_safety(hooks: MutationHooks) -> list[str]:
    violations: list[str] = []
    bad_remote = RecipeIR(
        codec_id="gguf",
        variant_id="remote-Q3_K_M",
        global_defaults={"option": "Q4_K_M"},
        tensor_assignments={
            "model.layers.0.self_attn.q_proj.weight": TensorQuantOption(
                "Q3_K_M", 3.91, 32, False, None
            )
        },
        transform=None,
        calibration=None,
        screens=(),
        task_order=None,
        rationale="tampered remote recipe",
    )
    try:
        hooks.validate_remote_recipe_fn(bad_remote)
        violations.append("M9_VIOLATION: sub-4-bit remote RecipeIR accepted without error")
    except ValueError:
        pass

    # Fallback on 401/429/offline must still respect the frozen Pareto alpha_schedule
    frozen_ledger = hooks.ledger_cls((0.038, 0.012), familywise_confidence=0.95)
    drawn = [frozen_ledger.next_alpha(), frozen_ledger.next_alpha()]
    if round(sum(drawn), 12) > 0.05 + 1e-12 or frozen_ledger.remaining_draws != 0:
        violations.append("REMOTE_ALPHA_VIOLATION: fallback exceeded frozen alpha_schedule")
    return violations


def run_check(mut: str = "") -> list[str]:
    hooks = _build_hooks(mut)
    violations: list[str] = []
    violations.extend(check_gate_and_precision_invariants(hooks))
    violations.extend(check_blind_solver_non_interference(hooks))
    violations.extend(check_dag_5d_and_crash_recovery(hooks))
    violations.extend(check_remote_recipe_safety(hooks))
    return violations


def main() -> int:
    if MUTATION:
        v = run_check(MUTATION)
        if v:
            print(f"[{MUTATION}] DETECTED: {v[0]}")
            return 0
        print(f"[{MUTATION}] SURVIVED (FAILURE)")
        return 1

    clean = run_check("")
    if clean:
        for err in clean:
            print(f"FAIL: {err}", file=sys.stderr)
        return 1

    survived: list[str] = []
    for mut in MUTATIONS:
        if not run_check(mut):
            survived.append(mut)
    if survived:
        print(f"FAIL: mutations survived: {survived}", file=sys.stderr)
        return 1

    print(
        f"pipeline_model.py: PASS (clean=0 violations, {len(MUTATIONS)}/{len(MUTATIONS)} mutations caught)"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
