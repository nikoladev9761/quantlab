"""Pure functional ReconcilerKernel & Quota primitives shared by API and CI verifier (§7)."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, replace
from typing import Literal

from quantlab_core.control_kernel.manifest import (
    API_RETRY_CODES,
    EXIT_CODES,
    FORMATS_DEFAULT,
    GONE_BATCH_STATES,
    LIVE_BATCH_STATES,
    STOP_OUTCOME,
    derive_manifest_status,
)
from quantlab_core.control_kernel.refund import compute_refund_class, is_steerable

STATE_PRECEDENCE_RANK: dict[str, int] = {
    "PENDING": 0,
    "ASSIGNED": 1,
    "RUNNING": 2,
    "CANCELLATION_IN_PROGRESS": 3,
    "CANCELLED": 4,
    "FAILED": 5,
    "SUCCEEDED": 5,
}

BATCH_STATE_PRECEDENCE_RANK: dict[str, int] = {
    "Q": 0,
    "A": 1,
    "R": 2,
    "CIP": 3,
    "CXL": 4,
    "FAIL": 5,
    "SUCC": 5,
    "GONE": 6,
}


@dataclass(frozen=True, slots=True)
class BatchTaskEvent:
    """Raw GCP Batch task status event with nanosecond timestamp."""

    event_time_ns: int
    state: str
    exit_code: str = ""


def canonicalize_status_events(events: Sequence[BatchTaskEvent]) -> tuple[BatchTaskEvent, ...]:
    """Deterministic tie-breaker when GCP Batch emits multiple transitions within the same ms."""
    return tuple(sorted(events, key=lambda e: (e.event_time_ns, STATE_PRECEDENCE_RANK.get(e.state, 99))))


@dataclass(frozen=True, order=True, slots=True)
class ArtifactRef:
    """Immutable committed artifact reference."""

    aid: str
    report: str
    attempt: int
    grant_id: str


@dataclass(frozen=True, order=True, slots=True)
class GrantRef:
    """Immutable storage capability state inside ReconcilerKernel."""

    gid: str
    aid: str
    attempt: int
    run_no: int
    execution_id: int
    state: Literal["OPEN", "USED", "REVOKED"] = "OPEN"


@dataclass(frozen=True, slots=True)
class BatchView:
    """Snapshot of the GCP Batch job for the current attempt."""

    attempt: int
    state: str  # Q, A, R, CIP, SUCC, FAIL, CXL
    exit_code: str = ""
    cancel_called: bool = False
    retries: int = 0
    spec: bool = False
    run_no: int = 0
    execution_id: int = 0
    worker_controlled: bool = False
    external_cancel: bool = False
    status_events: tuple[BatchTaskEvent, ...] = ()


@dataclass(frozen=True, slots=True)
class ClockView:
    """Monotonic timer flags passed into pure reconcile_step()."""

    t_q72: bool = False
    t_d5: bool = False
    t_s20: bool = False
    t_c24: bool = False
    t_rc: bool = False
    t_st: bool = False
    t_r10: bool = False


@dataclass(frozen=True, slots=True)
class GlobalPolicyView:
    """Global policy thresholds and feature flags."""

    kill_switch: bool = False
    std_ok: bool = True
    max_submit_err: int = 2
    max_api_retry: int = 1
    max_attempt: int = 4
    no_task_retry: bool = False
    spot_usd: int = 1
    std_usd: int = 3


@dataclass(frozen=True, slots=True)
class JobState:
    """Pure functional state of a cloud job (optimize or exam_only)."""

    status: str = "QUEUED"
    code: str = ""
    job_kind: Literal["optimize", "exam_only"] = "optimize"
    exam_record_valid: bool = False
    attempt: int = 0
    run_no: int = 0
    active_execution: tuple[int, ...] = ()
    provisioning: str = "SPOT"
    cancel: bool = False
    stop_reason: str | None = None
    stop_first: str | None = None
    resubmitting: bool = False
    result: bool = False
    result_code: str = ""
    track_outcomes: tuple[tuple[str, str], ...] = ()
    artifacts: tuple[ArtifactRef, ...] = ()
    grants: tuple[GrantRef, ...] = ()
    api_retries: int = 0
    exit_report: tuple[int, int, int, str] | None = None
    error: str = ""
    worker_seen: bool = False
    retention_set: bool = False
    acct_active: bool = False
    acct_usd: int = 0
    fin_rule: str = ""
    fin_cls: str = ""
    fin_seen: bool = False
    fin_steer: bool = False
    lost_seen: int = 0
    submit_err: int = 0
    preemptions: int = 0
    dev: bool = False
    formats: tuple[str, ...] = FORMATS_DEFAULT
    sm_rev: int = 1


@dataclass(frozen=True, slots=True)
class Effect:
    """Side-effect descriptor emitted by pure kernel for imperative shell execution."""

    kind: Literal["create_batch", "cancel_batch", "revoke_grants", "rule_fired"]
    attempt: int = 0
    run_no: int = 0
    provisioning: str = ""
    rule: str = ""


def is_terminal(job: JobState) -> bool:
    """Return True if job has reached terminal state T."""
    return job.status == "T"


def _revoke_open_grants(
    grants: tuple[GrantRef, ...],
    *,
    attempt: int | None = None,
    run_no: int | None = None,
) -> tuple[tuple[GrantRef, ...], bool]:
    changed = False
    out: list[GrantRef] = []
    for g in grants:
        if g.state == "OPEN" and (attempt is None or (g.attempt == attempt and g.run_no == run_no)):
            out.append(replace(g, state="REVOKED"))
            changed = True
        else:
            out.append(g)
    return tuple(out), changed


def set_stop_reason(job: JobState, reason: str) -> JobState:
    """Record first stop reason monotonically without overwriting an earlier stop reason."""
    if job.stop_reason is not None:
        return job
    return replace(
        job,
        stop_reason=reason,
        stop_first=job.stop_first or reason,
        resubmitting=False,
    )


def finalize_job(
    job: JobState,
    batch: BatchView | None,
    code: str,
    rule: str,
) -> tuple[JobState, tuple[Effect, ...]]:
    """Finalize job atomically, revoking open grants, computing refund class, and releasing acct."""
    if is_terminal(job):
        return job, ()
    grants, revoked = _revoke_open_grants(job.grants)
    worker_controlled = batch.worker_controlled if batch is not None else False
    fin_cls = compute_refund_class(
        code=code,
        rule=rule,
        worker_seen=job.worker_seen,
        stop_reason=job.stop_reason,
        has_result=job.result,
        worker_controlled=worker_controlled,
    )
    fin_steer = is_steerable(
        has_result=job.result,
        stop_reason=job.stop_reason,
        worker_controlled=worker_controlled,
        rule=rule,
    )
    nxt = replace(
        job,
        status="T",
        code=code,
        grants=grants,
        acct_active=False,
        acct_usd=0,
        resubmitting=False,
        retention_set=True,
        fin_rule=rule,
        fin_cls=fin_cls,
        fin_seen=job.worker_seen,
        fin_steer=fin_steer,
    )
    effects: list[Effect] = [Effect(kind="rule_fired", rule=rule)]
    if revoked:
        effects.append(Effect(kind="revoke_grants", attempt=job.attempt, run_no=job.run_no))
    return nxt, tuple(effects)


def outcome_from_batch(job: JobState, batch: BatchView) -> str:
    """Map Batch exit status to canonical failure code."""
    if batch.state == "FAIL" and not batch.spec:
        return "E_DRIVER"
    if batch.state == "SUCC":
        return "E_BATCH_LOST"
    if batch.exit_code == "2":
        if (
            job.exit_report is not None
            and job.exit_report[:3] == (batch.attempt, batch.run_no, batch.execution_id)
        ):
            return job.exit_report[3]
        return "E_DRIVER"
    if batch.exit_code in ("3", "50002", "50003", "50004", "50006"):
        return "E_BATCH_LOST"
    if batch.exit_code == "50005":
        return "E_TIMEOUT"
    return "E_WORKER_CRASH"


def fence_ended(job: JobState, batch: BatchView) -> tuple[JobState, tuple[Effect, ...]]:
    """Fence active_execution and open grants when Batch attempt transitions to GONE."""
    if (
        batch.state not in GONE_BATCH_STATES
        or job.active_execution != (batch.attempt, batch.run_no, batch.execution_id)
        or not batch.run_no
    ):
        return job, ()
    grants, revoked = _revoke_open_grants(
        job.grants, attempt=batch.attempt, run_no=batch.run_no
    )
    nxt = replace(job, run_no=job.run_no + 1, active_execution=(), grants=grants)
    effects: list[Effect] = [Effect(kind="rule_fired", rule="ENDED_FENCE")]
    if revoked:
        effects.append(Effect(kind="revoke_grants", attempt=batch.attempt, run_no=batch.run_no))
    return nxt, tuple(effects)


def fence_retry(job: JobState, batch: BatchView) -> tuple[JobState, tuple[Effect, ...]]:
    """Fence old execution and open grants when Batch restarts a task execution in-place."""
    rn = job.run_no
    active = job.active_execution
    effects: list[Effect] = []
    if batch.attempt == job.attempt and batch.run_no:
        rn += 1
        active = ()
        effects.append(Effect(kind="rule_fired", rule="SPEC_RETRY_FENCE"))
    grants, revoked = _revoke_open_grants(
        job.grants, attempt=batch.attempt, run_no=batch.run_no
    )
    if revoked:
        effects.append(Effect(kind="revoke_grants", attempt=batch.attempt, run_no=batch.run_no))
    nxt = replace(
        job,
        run_no=rn,
        active_execution=active,
        exit_report=None if batch.attempt == job.attempt else job.exit_report,
        grants=grants,
    )
    return nxt, tuple(effects)


def dispatch_step(
    job: JobState,
    clocks: ClockView,
    cfg: GlobalPolicyView,
) -> tuple[JobState, tuple[Effect, ...]] | None:
    """Attempt initial dispatch from QUEUED -> DISPATCHED."""
    if job.status != "QUEUED" or job.cancel or cfg.kill_switch or job.stop_reason is not None:
        return None
    if clocks.t_rc or job.attempt >= cfg.max_attempt:
        return None
    usd = cfg.std_usd if job.provisioning == "STANDARD" else cfg.spot_usd
    nxt = replace(
        job,
        attempt=job.attempt + 1,
        status="DISPATCHED",
        acct_active=True,
        acct_usd=usd,
        lost_seen=0,
    )
    return nxt, (
        Effect(kind="rule_fired", rule="DISPATCH"),
        Effect(kind="create_batch", attempt=nxt.attempt, provisioning=nxt.provisioning),
    )


def revert_step(
    job: JobState,
    attempt: int,
    cfg: GlobalPolicyView,
) -> tuple[JobState, tuple[Effect, ...]]:
    """Revert DISPATCHED -> QUEUED on definitive Batch submit error, finalizing at max_submit_err."""
    if not (
        job.status == "DISPATCHED"
        and job.attempt == attempt
        and not is_terminal(job)
        and job.stop_reason is None
    ):
        return job, ()
    nxt = replace(
        job,
        status="QUEUED",
        acct_active=False,
        acct_usd=0,
        submit_err=job.submit_err + 1,
    )
    if nxt.submit_err >= cfg.max_submit_err:
        fin, fin_fx = finalize_job(nxt, None, "E_SUBMIT", "revert")
        return fin, (Effect(kind="rule_fired", rule="REVERT"),) + fin_fx
    return nxt, (Effect(kind="rule_fired", rule="REVERT"),)


def _std_ok(cfg: GlobalPolicyView) -> bool:
    return cfg.std_ok and not cfg.kill_switch


def _phase1(job: JobState, batch: BatchView | None, cfg: GlobalPolicyView) -> tuple[JobState, tuple[Effect, ...]]:
    nxt = replace(job, resubmitting=True, acct_usd=cfg.std_usd)
    effects: list[Effect] = [Effect(kind="rule_fired", rule="PHASE1")]
    if batch is not None and batch.state in LIVE_BATCH_STATES:
        effects.append(Effect(kind="cancel_batch", attempt=batch.attempt))
    return nxt, tuple(effects)


def _phase2(job: JobState, cfg: GlobalPolicyView) -> tuple[JobState, tuple[Effect, ...]]:
    if cfg.kill_switch:
        return set_stop_reason(replace(job, resubmitting=False), "budget"), ()
    if job.attempt >= cfg.max_attempt:
        return set_stop_reason(replace(job, resubmitting=False), "capacity"), ()
    nxt = replace(
        job,
        attempt=job.attempt + 1,
        provisioning="STANDARD",
        status="DISPATCHED",
        resubmitting=False,
        active_execution=(),
        exit_report=None,
        lost_seen=0,
    )
    return nxt, (
        Effect(kind="rule_fired", rule="PHASE2"),
        Effect(kind="create_batch", attempt=nxt.attempt, provisioning="STANDARD"),
    )


def _api_retry(
    job: JobState,
    batch: BatchView,
    cfg: GlobalPolicyView,
) -> tuple[JobState, tuple[Effect, ...]] | None:
    if (
        not cfg.no_task_retry
        or batch.state != "FAIL"
        or batch.exit_code not in API_RETRY_CODES
        or job.api_retries >= cfg.max_api_retry
        or cfg.kill_switch
    ):
        return None
    nxt = replace(
        job,
        attempt=job.attempt + 1,
        status="DISPATCHED",
        active_execution=(),
        exit_report=None,
        api_retries=job.api_retries + 1,
        lost_seen=0,
    )
    return nxt, (
        Effect(kind="rule_fired", rule="F4"),
        Effect(kind="create_batch", attempt=nxt.attempt, provisioning=nxt.provisioning),
    )


def _effective_batch_state(batch: BatchView) -> str:
    """Resolve effective batch state monotonically: never downgrade CIP/CXL/SUCC/FAIL/GONE from older task events."""
    base_state = batch.state
    if not batch.status_events:
        return base_state
    ordered = canonicalize_status_events(batch.status_events)
    last = ordered[-1]
    mapping = {
        "PENDING": "Q",
        "ASSIGNED": "A",
        "RUNNING": "R",
        "CANCELLATION_IN_PROGRESS": "CIP",
        "CANCELLED": "CXL",
        "FAILED": "FAIL",
        "SUCCEEDED": "SUCC",
    }
    ev_state = mapping.get(last.state, base_state)
    if BATCH_STATE_PRECEDENCE_RANK.get(ev_state, -1) > BATCH_STATE_PRECEDENCE_RANK.get(base_state, -1):
        return ev_state
    return base_state


def reconcile_step(
    job: JobState,
    batch: BatchView | None,
    clocks: ClockView,
    cfg: GlobalPolicyView,
) -> tuple[JobState, tuple[Effect, ...]]:
    """Pure priority transition function (Step 0 + Groups A-H) shared by API and CI verifier."""
    if is_terminal(job):
        return job, ()

    effects: list[Effect] = []
    cur_batch = batch
    if cur_batch is not None:
        if cur_batch.status_events:
            eff_state = _effective_batch_state(cur_batch)
            cur_batch = replace(cur_batch, state=eff_state)
        job, fence_fx = fence_ended(job, cur_batch)
        effects.extend(fence_fx)
        if cur_batch.state != "CXL":
            job = replace(job, lost_seen=0)
        if cur_batch.state == "A" and job.status == "DISPATCHED":
            job = replace(job, status="PROVISIONING")
        if cur_batch.state == "R" and cur_batch.spec and job.status in (
            "DISPATCHED",
            "PROVISIONING",
            "PREEMPTED",
        ):
            job = replace(job, status="RUNNING")
        if cur_batch.state == "Q" and cur_batch.retries > 0 and job.status == "RUNNING":
            job = replace(job, status="PREEMPTED")

    live = cur_batch is not None and cur_batch.state in LIVE_BATCH_STATES
    gone = cur_batch is None or cur_batch.state in GONE_BATCH_STATES

    # Group A: Finished Work
    if job.result:
        if gone:
            fin, fin_fx = finalize_job(job, cur_batch, job.result_code, "A1")
            return fin, tuple(effects) + fin_fx
        if live and clocks.t_r10 and cur_batch is not None:
            effects.append(Effect(kind="rule_fired", rule="A2"))
            effects.append(Effect(kind="cancel_batch", attempt=cur_batch.attempt))
            return job, tuple(effects)
        return job, tuple(effects)

    # Group B: Queued
    if job.status == "QUEUED":
        if job.cancel:
            fin, fin_fx = finalize_job(job, cur_batch, "CANCELLED", "B1")
            return fin, tuple(effects) + fin_fx
        if clocks.t_rc:
            fin, fin_fx = finalize_job(job, cur_batch, "E_TIMEOUT", "B2")
            return fin, tuple(effects) + fin_fx
        if clocks.t_q72:
            fin, fin_fx = finalize_job(job, cur_batch, "E_BUDGET", "B3")
            return fin, tuple(effects) + fin_fx
        return job, tuple(effects)

    # Group C: Stopping
    if job.cancel or job.stop_reason is not None:
        if job.stop_reason is None:
            effects.append(Effect(kind="rule_fired", rule="C1"))
            return replace(set_stop_reason(job, "user"), resubmitting=False), tuple(effects)
        if live and cur_batch is not None:
            effects.append(Effect(kind="rule_fired", rule="C2"))
            effects.append(Effect(kind="cancel_batch", attempt=cur_batch.attempt))
            return job, tuple(effects)
        if cur_batch is None and job.status == "DISPATCHED" and not clocks.t_d5:
            return job, tuple(effects)
        fin, fin_fx = finalize_job(job, cur_batch, STOP_OUTCOME[job.stop_reason], "C3")
        return fin, tuple(effects) + fin_fx

    # Group D: Limits (D1/D2/D3/D4 fall through to evaluate downstream cancel/finalize)
    if clocks.t_rc:
        effects.append(Effect(kind="rule_fired", rule="D1"))
        return set_stop_reason(job, "timeout"), tuple(effects)
    if (cur_batch is None or cur_batch.state == "Q") and clocks.t_c24:
        effects.append(Effect(kind="rule_fired", rule="D2"))
        return set_stop_reason(job, "capacity"), tuple(effects)
    if live and cur_batch is not None and cur_batch.state in ("A", "R") and clocks.t_st:
        effects.append(
            Effect(kind="rule_fired", rule="D3" if cur_batch.state == "A" else "D4")
        )
        return set_stop_reason(job, "stalled"), tuple(effects)

    # Group E: Resubmitting
    if job.resubmitting:
        if cur_batch is not None and cur_batch.external_cancel:
            effects.append(Effect(kind="rule_fired", rule="E0"))
            return replace(job, resubmitting=False), tuple(effects)
        if live and cur_batch is not None:
            effects.append(Effect(kind="rule_fired", rule="E1"))
            effects.append(Effect(kind="cancel_batch", attempt=cur_batch.attempt))
            return job, tuple(effects)
        effects.append(Effect(kind="rule_fired", rule="E2"))
        p2_job, p2_fx = _phase2(job, cfg)
        return p2_job, tuple(effects) + p2_fx

    # Group F: Batch Finished, No Result
    if cur_batch is not None and cur_batch.state in ("SUCC", "FAIL"):
        retry_res = _api_retry(job, cur_batch, cfg)
        if retry_res is not None:
            r_job, r_fx = retry_res
            return r_job, tuple(effects) + r_fx
        if job.provisioning == "SPOT" and cur_batch.state == "FAIL" and cur_batch.exit_code == "50001":
            if _std_ok(cfg):
                effects.append(Effect(kind="rule_fired", rule="F1"))
                p1_job, p1_fx = _phase1(job, cur_batch, cfg)
                return p1_job, tuple(effects) + p1_fx
            fin, fin_fx = finalize_job(
                job, cur_batch, "E_BUDGET" if cfg.kill_switch else "E_CAPACITY", "F2"
            )
            return fin, tuple(effects) + fin_fx
        error = outcome_from_batch(job, cur_batch)
        if job.artifacts:
            effects.append(Effect(kind="rule_fired", rule="F3_WITH_ARTIFACTS"))
            fin, fin_fx = finalize_job(replace(job, error=error), cur_batch, "PARTIAL", "F3")
            return fin, tuple(effects) + fin_fx
        effects.append(Effect(kind="rule_fired", rule="F3_NO_ARTIFACT"))
        fin, fin_fx = finalize_job(job, cur_batch, error, "F3")
        return fin, tuple(effects) + fin_fx

    # Group G: Lost
    if cur_batch is None or cur_batch.state == "CXL":
        if cur_batch is None and job.status == "DISPATCHED":
            if clocks.t_d5:
                effects.append(Effect(kind="rule_fired", rule="G1"))
                effects.append(
                    Effect(
                        kind="create_batch",
                        attempt=job.attempt,
                        provisioning=job.provisioning,
                    )
                )
                return job, tuple(effects)
            return job, tuple(effects)
        nxt = replace(job, lost_seen=job.lost_seen + 1)
        if nxt.lost_seen >= 2:
            fin, fin_fx = finalize_job(nxt, cur_batch, "E_BATCH_LOST", "G2")
            return fin, tuple(effects) + fin_fx
        return nxt, tuple(effects)

    # Group H: Spot Fallback
    if (
        job.provisioning == "SPOT"
        and cur_batch is not None
        and cur_batch.state == "Q"
        and (clocks.t_s20 or job.preemptions > 2)
        and _std_ok(cfg)
    ):
        effects.append(Effect(kind="rule_fired", rule="H1"))
        p1_job, p1_fx = _phase1(job, cur_batch, cfg)
        return p1_job, tuple(effects) + p1_fx

    return job, tuple(effects)


def reap_stale_batches(job: JobState, batches: Sequence[BatchView]) -> tuple[Effect, ...]:
    """Emit cancel_batch effects for any orphaned or superseded live Batch executions."""
    effects: list[Effect] = []
    for b in batches:
        if b.state in LIVE_BATCH_STATES and (
            is_terminal(job)
            or job.status == "QUEUED"
            or (b.attempt != job.attempt and not job.resubmitting)
        ):
            effects.append(Effect(kind="rule_fired", rule="REAP"))
            effects.append(Effect(kind="cancel_batch", attempt=b.attempt))
    return tuple(effects)


# --- Worker route authorization pure helpers ---


def attempt_ok(job: JobState, attempt: int, *, spec_call: bool = False) -> bool:
    ok = (
        job.status in ("DISPATCHED", "PROVISIONING", "RUNNING", "PREEMPTED", "FINALIZING")
        and not job.resubmitting
        and job.stop_reason is None
        and attempt == job.attempt
        and not is_terminal(job)
    )
    if spec_call:
        return (
            ok
            and not job.cancel
            and not job.result
            and job.status != "FINALIZING"
        )
    return ok and not job.cancel and not job.result


def session_ok(job: JobState, attempt: int, run_no: int, execution_id: int) -> bool:
    return attempt_ok(job, attempt) and job.active_execution == (attempt, run_no, execution_id)


def writer_ok(job: JobState, batch: BatchView, run_no: int, execution_id: int) -> bool:
    return (
        batch.state in ("R", "CIP")
        and batch.run_no == run_no
        and batch.execution_id == execution_id
        and session_ok(job, batch.attempt, run_no, execution_id)
    )


def authorize_spec(
    job: JobState,
    batch: BatchView,
) -> tuple[JobState, BatchView, Literal["new", "duplicate", "rejected"]]:
    """Authorize /spec call: creates new execution on A->R, idempotent on duplicate."""
    if not attempt_ok(job, batch.attempt, spec_call=True):
        return job, batch, "rejected"
    if batch.state == "A":
        rn = job.run_no + 1
        nxt_batch = replace(batch, state="R", spec=True, run_no=rn, execution_id=rn)
        nxt_job = replace(
            job,
            run_no=rn,
            active_execution=(batch.attempt, rn, rn),
            worker_seen=True,
            exit_report=None,
        )
        return nxt_job, nxt_batch, "new"
    if (
        job.active_execution == (batch.attempt, batch.run_no, batch.execution_id)
        and batch.run_no > 0
    ):
        return job, batch, "duplicate"
    return job, batch, "rejected"


def apply_post_result(
    job: JobState,
    batch: BatchView,
    outcomes: Sequence[tuple[str, str]],
    *,
    exam_record_valid: bool = False,
) -> tuple[JobState, bool]:
    """Apply worker /result call using server-authoritative derive_manifest_status()."""
    if not writer_ok(job, batch, batch.run_no, batch.execution_id):
        return job, False
    eff_exam_valid = exam_record_valid or job.exam_record_valid
    code = derive_manifest_status(
        job.artifacts,
        outcomes,
        formats=job.formats,
        dev=job.dev,
        job_kind=job.job_kind,
        exam_record_valid=eff_exam_valid,
    )
    nxt = replace(
        job,
        result=True,
        result_code=code,
        exam_record_valid=eff_exam_valid,
        track_outcomes=tuple(sorted((str(f), str(o)) for f, o in outcomes)),
        status="FINALIZING",
    )
    return nxt, True


def apply_exit_report(job: JobState, batch: BatchView, code: str) -> tuple[JobState, bool]:
    """Apply whitelisted worker /exit-report."""
    if not writer_ok(job, batch, batch.run_no, batch.execution_id) or code not in EXIT_CODES:
        return job, False
    return replace(job, exit_report=(batch.attempt, batch.run_no, batch.execution_id, code)), True


# --- Quota pool pure functions (shared by Dispatcher & quota_contention_model.py) ---


@dataclass(frozen=True, slots=True)
class QuotaPoolState:
    """Global GPU concurrency and USD budget pool state."""

    max_concurrent_gpu_jobs: int
    b_auth_usd: int
    g_active: int = 0
    g_usd: int = 0


def try_reserve_dispatch(pool: QuotaPoolState, usd: int) -> QuotaPoolState | None:
    """Atomically check and reserve 1 active slot and `usd` from B_auth."""
    if pool.g_active + 1 > pool.max_concurrent_gpu_jobs:
        return None
    if pool.g_usd + usd > pool.b_auth_usd:
        return None
    return QuotaPoolState(
        max_concurrent_gpu_jobs=pool.max_concurrent_gpu_jobs,
        b_auth_usd=pool.b_auth_usd,
        g_active=pool.g_active + 1,
        g_usd=pool.g_usd + usd,
    )


def try_reserve_phase1_delta(pool: QuotaPoolState, delta_usd: int) -> QuotaPoolState | None:
    """Atomically reserve Spot->Standard USD delta during Phase 1 fallback."""
    if delta_usd < 0:
        return None
    if pool.g_usd + delta_usd > pool.b_auth_usd:
        return None
    return QuotaPoolState(
        max_concurrent_gpu_jobs=pool.max_concurrent_gpu_jobs,
        b_auth_usd=pool.b_auth_usd,
        g_active=pool.g_active,
        g_usd=pool.g_usd + delta_usd,
    )


def release_quota(pool: QuotaPoolState, *, active: bool, usd: int) -> QuotaPoolState:
    """Idempotently release held quota for a finalized or reverted job."""
    dec_active = 1 if active else 0
    dec_usd = usd if active or usd > 0 else 0
    return QuotaPoolState(
        max_concurrent_gpu_jobs=pool.max_concurrent_gpu_jobs,
        b_auth_usd=pool.b_auth_usd,
        g_active=max(0, pool.g_active - dec_active),
        g_usd=max(0, pool.g_usd - dec_usd),
    )


def repair_quota_counters(pool: QuotaPoolState, jobs: Sequence[JobState]) -> QuotaPoolState:
    """Recompute exact global active & USD counters from authoritative per-job acct_* fields."""
    live_active = sum(1 for j in jobs if j.acct_active and not is_terminal(j))
    live_usd = sum(j.acct_usd for j in jobs if j.acct_active and not is_terminal(j))
    return QuotaPoolState(
        max_concurrent_gpu_jobs=pool.max_concurrent_gpu_jobs,
        b_auth_usd=pool.b_auth_usd,
        g_active=live_active,
        g_usd=live_usd,
    )


class ReconcilerKernel:
    """Namespace grouping pure functional control-plane transition operations."""

    reconcile_step = staticmethod(reconcile_step)
    derive_manifest_status = staticmethod(derive_manifest_status)
    canonicalize_status_events = staticmethod(canonicalize_status_events)
    compute_refund_class = staticmethod(compute_refund_class)
    dispatch_step = staticmethod(dispatch_step)
    revert_step = staticmethod(revert_step)
    reap_stale_batches = staticmethod(reap_stale_batches)
