#!/usr/bin/env python3
"""Compositional formal verifier for production quantlab_core ReconcilerKernel (§9.1).

Imports production `quantlab_core.control_kernel` directly and injects faults
exclusively via external MutationHook wrappers. Checks:
- All priority groups (Step 0 + Groups A-H) across 11 configurations incl. `exam_only`
- Monotonic clock invariant (`t_c24 => t_s20` on Spot-Q), stale `sm_rev`, zombie VMs
- `canonicalize_status_events` same-ms tie-breaking & `EXAM_COMPLETE`
- 28 external mutations (all 26 from architecture/reconciler_model.py + 2 v2.5 mutations)
"""

from __future__ import annotations

import os
import sys
from collections import deque
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import dataclass, field, replace
from typing import Any

from quantlab_core.control_kernel import (
    API_RETRY_CODES,
    EXIT_CODES,
    FORMATS_DEFAULT,
    GONE_BATCH_STATES,
    LIVE_BATCH_STATES,
    REFUNDED_CODES,
    STOP_OUTCOME,
    ArtifactRef,
    BatchTaskEvent,
    BatchView,
    ClockView,
    Effect,
    GlobalPolicyView,
    GrantRef,
    JobState,
    apply_exit_report,
    apply_post_result,
    attempt_ok,
    authorize_spec,
    canonicalize_status_events,
    compute_refund_class,
    derive_manifest_status,
    dispatch_step,
    fence_retry,
    finalize_job,
    is_terminal,
    outcome_code,
    reap_stale_batches,
    reconcile_step,
    revert_step,
    session_ok,
    set_stop_reason,
    writer_ok,
)

SPOT_USD, STD_USD = 1, 3
CUR, OLD = 2, 1
MAX_GRANTS_PER_FORMAT = 1
MAX_STATES = int(os.environ.get("MAX_STATES", "4000000"))

MUTATIONS: tuple[str, ...] = (
    "V4_stop_overrides_result",
    "V5_finalize_by_status",
    "V7_unguarded_revert",
    "V8_resubmit_before_limits",
    "V16_overwrite_stop",
    "S3_no_rev_check",
    "S6_reset_on_cancelled",
    "S8_spec_in_finalizing",
    "NO_RUNNO_fence",
    "H_old_guard",
    "REFUND_BY_CODE",
    "S5_no_E0",
    "S6_D2_any_no_vm",
    "S12_reap_no_queued",
    "REFUND_LAST_ATTEMPT",
    "RESET_WORKER_SEEN",
    "LOST_ARTIFACT",
    "ARTIFACT_OVERWRITE",
    "STALE_ARTIFACT_COMMIT",
    "NO_RETRY_FENCE",
    "SPEC_NOT_IDEMPOTENT",
    "RESULT_TRUST_STATUS",
    "F3_DROP_ARTIFACTS",
    "REFUND_MANIFEST_FULL",
    "FALLBACK_REUSES_ATTEMPT",
    "FALLBACK_RETRIES_NONRETRYABLE",
    "EXAM_ONLY_CRASH",
    "CANON_EVENT_UNSORTED",
)


@dataclass(frozen=True, slots=True)
class BJ:
    """Explorer batch record wrapping production BatchView + zombie VM metadata."""

    att: int
    st: str
    code: str = ""
    cancel_called: bool = False
    retries: int = 0
    spec: bool = False
    rn: int = 0
    eid: int = 0
    zrn: int = 0
    zeid: int = 0
    wc: bool = False
    xc: bool = False

    def to_batch_view(self) -> BatchView:
        return BatchView(
            attempt=self.att,
            state=self.st,
            exit_code=self.code,
            cancel_called=self.cancel_called,
            retries=self.retries,
            spec=self.spec,
            run_no=self.rn,
            execution_id=self.eid,
            worker_controlled=self.wc,
            external_cancel=self.xc,
        )


@dataclass(frozen=True, slots=True)
class MS:
    """Model explorer state wrapping production JobState and ClockView."""

    job: JobState
    clocks: ClockView = field(default_factory=ClockView)
    g_active: int = 0
    g_usd: int = 0
    grant_seq: int = 0
    kill: bool = False
    std_ok: bool = True
    t_expire: bool = False
    expired: bool = False
    batch: tuple[BJ, ...] = ()
    pending: tuple[tuple[str, int], ...] = ()
    snap: tuple[Any, ...] = ()


def _bj(s: MS, att: int) -> BJ | None:
    for x in s.batch:
        if x.att == att:
            return x
    return None


def _cur(s: MS) -> BJ | None:
    att = s.job.attempt
    if not att:
        return None
    for x in s.batch:
        if x.att == att:
            return x
    return None


def _set_bj(s: MS, b: BJ) -> MS:
    att = b.att
    lst = [x for x in s.batch if x.att != att]
    lst.append(b)
    if len(lst) > 1:
        lst.sort(key=lambda x: x.att)
    return MS(
        job=s.job,
        clocks=s.clocks,
        g_active=s.g_active,
        g_usd=s.g_usd,
        grant_seq=s.grant_seq,
        kill=s.kill,
        std_ok=s.std_ok,
        t_expire=s.t_expire,
        expired=s.expired,
        batch=tuple(lst),
        pending=s.pending,
        snap=s.snap,
    )


def _add_pending(s: MS, call: tuple[str, int]) -> MS:
    if call in s.pending:
        return s
    pend = tuple(sorted(s.pending + (call,)))
    return MS(
        job=s.job,
        clocks=s.clocks,
        g_active=s.g_active,
        g_usd=s.g_usd,
        grant_seq=s.grant_seq,
        kill=s.kill,
        std_ok=s.std_ok,
        t_expire=s.t_expire,
        expired=s.expired,
        batch=s.batch,
        pending=pend,
        snap=s.snap,
    )


def _jobdoc(s: MS) -> tuple[Any, ...]:
    j = s.job
    return (
        j.status,
        j.attempt,
        j.stop_reason,
        j.resubmitting,
        j.result,
        j.result_code,
        j.cancel,
        j.lost_seen,
        j.acct_active,
        j.acct_usd,
        j.run_no,
        j.active_execution,
        j.worker_seen,
        j.artifacts,
        j.exit_report,
        j.error,
    )


class _Explorer:
    def __init__(
        self,
        *,
        max_retry: int,
        max_submit_err: int,
        max_attempt: int,
        features: set[str],
        mut: str = "",
    ) -> None:
        self.max_retry = max_retry
        self.max_submit_err = max_submit_err
        self.max_attempt = max_attempt
        self.features = features
        self.mut = mut
        self.coverage: set[str] = set()
        self.bound_hits = 0

    def cover(self, rule: str) -> None:
        self.coverage.add(rule)

    def _cfg(self, s: MS) -> GlobalPolicyView:
        return GlobalPolicyView(
            kill_switch=s.kill,
            std_ok=s.std_ok,
            max_submit_err=self.max_submit_err,
            max_api_retry=1,
            max_attempt=self.max_attempt,
            no_task_retry="no_task_retry" in self.features,
            spot_usd=SPOT_USD,
            std_usd=STD_USD,
        )

    def _manifest_status(
        self,
        artifacts: tuple[ArtifactRef, ...],
        outcomes: tuple[tuple[str, str], ...],
        *,
        formats: tuple[str, ...] = FORMATS_DEFAULT,
        dev: bool = False,
        job_kind: str = "optimize",
        exam_valid: bool = False,
    ) -> str:
        if self.mut == "EXAM_ONLY_CRASH" and job_kind == "exam_only":
            return "FAILED E_WORKER_CRASH"
        return derive_manifest_status(
            artifacts,
            outcomes,
            formats=formats,
            dev=dev,
            job_kind=job_kind,
            exam_record_valid=exam_valid,
        )

    def _refund_class(self, s: MS, code: str, rule: str) -> str:
        j = s.job
        b = _cur(s)
        wc = b.wc if b is not None else False
        if self.mut == "REFUND_MANIFEST_FULL" and rule == "A1":
            return "FULL"
        if self.mut == "REFUND_BY_CODE":
            if outcome_code(code) in (
                "E_SUBMIT",
                "E_BUDGET",
                "E_CAPACITY",
                "E_BATCH_LOST",
                "E_DRIVER",
            ):
                return "FULL"
            return "CAPPED" if outcome_code(code) in REFUNDED_CODES else "NONE"
        seen = (b.spec if b else False) if self.mut == "REFUND_LAST_ATTEMPT" and b else j.worker_seen
        return compute_refund_class(
            code=code,
            rule=rule,
            worker_seen=seen,
            stop_reason=j.stop_reason,
            has_result=j.result,
            worker_controlled=wc,
        )

    def _apply_effects(self, s: MS, effects: tuple[Effect, ...]) -> MS:
        for fx in effects:
            if fx.kind == "rule_fired":
                self.cover(fx.rule)
            elif fx.kind == "create_batch":
                s = _add_pending(s, ("create", fx.attempt))
            elif fx.kind == "cancel_batch":
                s = _add_pending(s, ("cancel", fx.attempt))
        return s

    def _finalize(self, s: MS, code: str, rule: str) -> MS:
        if is_terminal(s.job):
            return s
        self.cover(rule)
        b = _cur(s)
        prev_active = s.job.acct_active
        prev_usd = s.job.acct_usd
        prev_att = s.job.attempt
        nxt_job, _fx = finalize_job(s.job, b.to_batch_view() if b else None, code, rule)
        fin_cls = self._refund_class(s, code, rule)
        nxt_job = replace(nxt_job, fin_cls=fin_cls)
        if self.mut == "F3_DROP_ARTIFACTS" and rule == "F3":
            nxt_job = replace(nxt_job, artifacts=())
        if self.mut == "V5_finalize_by_status":
            return replace(
                s,
                job=nxt_job,
                g_active=s.g_active - int(prev_att > 0),
                g_usd=s.g_usd - prev_usd,
            )
        return replace(
            s,
            job=nxt_job,
            g_active=s.g_active - int(prev_active),
            g_usd=s.g_usd - prev_usd,
        )

    def _set_stop(self, s: MS, reason: str) -> MS:
        if self.mut == "V16_overwrite_stop" and reason == "budget":
            nxt = replace(
                s.job,
                stop_reason=reason,
                stop_first=s.job.stop_first or reason,
                resubmitting=False,
            )
            return replace(s, job=nxt)
        if s.job.stop_reason is not None:
            return s
        self.cover("STOP_" + reason)
        return replace(s, job=set_stop_reason(s.job, reason))

    def _revert(self, s: MS, att: int) -> MS:
        if self.mut != "V7_unguarded_revert" and not (
            s.job.status == "DISPATCHED"
            and s.job.attempt == att
            and not is_terminal(s.job)
            and s.job.stop_reason is None
        ):
            return s
        prev_active = s.job.acct_active
        prev_usd = s.job.acct_usd
        prev_att = s.job.attempt
        if self.mut == "V7_unguarded_revert":
            nxt_job = replace(
                s.job,
                status="QUEUED",
                acct_active=False,
                acct_usd=0,
                submit_err=s.job.submit_err + 1,
            )
            effects: tuple[Effect, ...] = (Effect(kind="rule_fired", rule="REVERT"),)
            if nxt_job.submit_err >= self.max_submit_err:
                nxt_job, fin_fx = finalize_job(nxt_job, None, "E_SUBMIT", "revert")
                effects = effects + fin_fx
        else:
            nxt_job, effects = revert_step(s.job, att, self._cfg(s))
        if self.mut == "RESET_WORKER_SEEN":
            nxt_job = replace(nxt_job, worker_seen=False)
        nxt_clocks = replace(s.clocks, t_q72=False, t_d5=False)
        dec_active = (
            int(prev_att > 0)
            if (self.mut == "V5_finalize_by_status" and is_terminal(nxt_job))
            else int(prev_active)
        )
        s = replace(
            s,
            job=nxt_job,
            clocks=nxt_clocks,
            g_active=s.g_active - dec_active,
            g_usd=s.g_usd - prev_usd,
        )
        return self._apply_effects(s, effects)

    def _dispatch_commit(self, s: MS) -> MS | None:
        if s.clocks.t_rc and s.job.status == "QUEUED" and not s.job.cancel and not s.kill and s.job.stop_reason is None:
            self.cover("DISPATCH_RUNCAP")
            return None
        if s.job.status == "QUEUED" and s.job.attempt >= self.max_attempt:
            self.bound_hits += 1
            return None
        res = dispatch_step(s.job, s.clocks, self._cfg(s))
        if res is None:
            return None
        nxt_job, effects = res
        if self.mut == "RESET_WORKER_SEEN":
            nxt_job = replace(nxt_job, worker_seen=False)
        nxt_clocks = replace(s.clocks, t_d5=False, t_s20=False, t_c24=False, t_st=False)
        usd = nxt_job.acct_usd
        s = replace(
            s,
            job=nxt_job,
            clocks=nxt_clocks,
            g_active=s.g_active + 1,
            g_usd=s.g_usd + usd,
        )
        return self._apply_effects(s, effects)

    def _reconcile_job(self, s: MS) -> MS:
        if is_terminal(s.job):
            return s
        b = _cur(s)
        j = s.job
        cl = s.clocks
        cfg = self._cfg(s)

        # External mutation hooks that alter control-flow relative to production reconcile_step
        if self.mut == "V4_stop_overrides_result" and j.result:
            # Skip Group A and let stop/limit rules override finished result
            if j.cancel or j.stop_reason is not None:
                return self._finalize(s, STOP_OUTCOME[j.stop_reason or "user"], "C3")
            if cl.t_rc:
                return self._set_stop(s, "timeout")
            if (b is None or b.st == "Q") and cl.t_c24:
                return self._set_stop(s, "capacity")
            if b is not None and b.st in ("A", "R") and cl.t_st:
                return self._set_stop(s, "stalled")

        if self.mut == "S6_reset_on_cancelled" and b is not None and b.st == "CXL":
            j = replace(j, lost_seen=0)
            s = replace(s, job=j)

        if self.mut == "V8_resubmit_before_limits" and j.resubmitting and not j.cancel and j.stop_reason is None:
            if b is not None and b.st in LIVE_BATCH_STATES:
                return _add_pending(s, ("cancel", b.att))
            if j.attempt >= self.max_attempt:
                self.bound_hits += 1
                return self._set_stop(replace(s, job=replace(j, resubmitting=False)), "capacity")
            nxt_job = replace(
                j,
                attempt=j.attempt + 1,
                provisioning="STANDARD",
                status="DISPATCHED",
                resubmitting=False,
                active_execution=(),
                exit_report=None,
                lost_seen=0,
            )
            return _add_pending(replace(s, job=nxt_job), ("create", nxt_job.attempt))

        if (
            self.mut == "S6_D2_any_no_vm"
            and not j.result
            and j.status != "QUEUED"
            and j.stop_reason is None
            and not j.cancel
            and not (b is not None and b.st in ("A", "R"))
            and cl.t_c24
        ):
            return self._set_stop(s, "capacity")

        if self.mut == "S5_no_E0" and j.resubmitting and b is not None and b.xc and j.stop_reason is None and not j.cancel and not j.result:
            if b.st in LIVE_BATCH_STATES:
                return _add_pending(s, ("cancel", b.att))
            if j.attempt >= self.max_attempt:
                self.bound_hits += 1
                return self._set_stop(replace(s, job=replace(j, resubmitting=False)), "capacity")
            nxt_job = replace(
                j,
                attempt=j.attempt + 1,
                provisioning="STANDARD",
                status="DISPATCHED",
                resubmitting=False,
                active_execution=(),
                exit_report=None,
                lost_seen=0,
            )
            return _add_pending(replace(s, job=nxt_job), ("create", nxt_job.attempt))

        if (
            self.mut == "H_old_guard"
            and not j.result
            and j.stop_reason is None
            and not j.cancel
            and not j.resubmitting
            and j.provisioning == "SPOT"
            and b is not None
            and b.st in LIVE_BATCH_STATES
            and (cl.t_s20 or j.preemptions > 2)
            and s.std_ok
        ):
            delta = STD_USD - j.acct_usd
            nxt_job = replace(j, resubmitting=True, acct_usd=STD_USD)
            return _add_pending(replace(s, job=nxt_job, g_usd=s.g_usd + delta), ("cancel", b.att))

        if self.mut == "FALLBACK_REUSES_ATTEMPT" and b is not None and b.st == "FAIL" and b.code in API_RETRY_CODES and "no_task_retry" in self.features:
            nxt_job = replace(j, status="DISPATCHED", active_execution=(), exit_report=None, api_retries=j.api_retries + 1)
            return _add_pending(replace(s, job=nxt_job), ("create", nxt_job.attempt))

        if self.mut == "FALLBACK_RETRIES_NONRETRYABLE" and b is not None and b.st == "FAIL" and b.code == "2" and "no_task_retry" in self.features and j.api_retries < 1:
            nxt_job = replace(j, attempt=j.attempt + 1, status="DISPATCHED", active_execution=(), exit_report=None, api_retries=j.api_retries + 1)
            return _add_pending(replace(s, job=nxt_job), ("create", nxt_job.attempt))

        # Production kernel call!
        prev_usd = j.acct_usd
        prev_active = j.acct_active
        prev_att = j.attempt
        nxt_job, effects = reconcile_step(j, b.to_batch_view() if b else None, cl, cfg)

        # Sync explorer global counters, stop coverage, and clocks with production kernel transition
        if nxt_job.stop_reason is not None and j.stop_reason is None:
            self.cover("STOP_" + nxt_job.stop_reason)
        if nxt_job.resubmitting and not j.resubmitting:
            delta = nxt_job.acct_usd - prev_usd
            s = replace(s, g_usd=s.g_usd + delta)
        if nxt_job.attempt > prev_att:
            s = replace(s, clocks=replace(s.clocks, t_d5=False, t_s20=False, t_c24=False, t_st=False))
        if is_terminal(nxt_job):
            # Apply external mutation overrides if active
            fin_rule = nxt_job.fin_rule
            nxt_job = replace(nxt_job, fin_cls=self._refund_class(s, nxt_job.code, fin_rule))
            if self.mut == "F3_DROP_ARTIFACTS" and fin_rule == "F3":
                nxt_job = replace(nxt_job, artifacts=())
            dec_active = (
                int(prev_att > 0) if self.mut == "V5_finalize_by_status" else int(prev_active)
            )
            s = replace(
                s,
                g_active=s.g_active - dec_active,
                g_usd=s.g_usd - prev_usd,
            )
        s = replace(s, job=nxt_job)
        return self._apply_effects(s, effects)

    def _reconciler_run(self, s: MS) -> MS:
        s = self._reconcile_job(s)
        if s.job.status == "QUEUED":
            d = self._dispatch_commit(s)
            if d is not None:
                s = d
        if self.mut != "S12_reap_no_queued":
            fx = reap_stale_batches(s.job, [x.to_batch_view() for x in s.batch])
            s = self._apply_effects(s, fx)
        return s

    def _stale_commit(self, s: MS, att0: int, b0: BJ | None, pre0: int) -> MS:
        others = tuple(x for x in s.batch if x.att != s.job.attempt)
        seen = () if b0 is None else (replace(b0, att=s.job.attempt),)
        view = replace(
            s,
            batch=tuple(sorted(others + seen, key=lambda x: x.att)),
            job=replace(s.job, preemptions=pre0),
        )
        res = self._reconcile_job(view)
        return replace(res, batch=s.batch, job=replace(res.job, preemptions=s.job.preemptions))

    def _attempt_ok(self, s: MS, att: int, spec_call: bool = False) -> bool:
        if self.mut == "S8_spec_in_finalizing" and spec_call:
            return (
                s.job.status in ("DISPATCHED", "PROVISIONING", "RUNNING", "PREEMPTED", "FINALIZING")
                and not s.job.resubmitting
                and s.job.stop_reason is None
                and att == s.job.attempt
                and not is_terminal(s.job)
                and not s.job.cancel
            )
        return attempt_ok(s.job, att, spec_call=spec_call)

    def _session_ok(self, s: MS, att: int, rn: int, eid: int) -> bool:
        if self.mut == "NO_RUNNO_fence":
            return self._attempt_ok(s, att) and rn > 0
        return session_ok(s.job, att, rn, eid)

    def _writer_ok(self, s: MS, b: BJ, rn: int, eid: int) -> bool:
        if self.mut == "NO_RUNNO_fence":
            return b.st in ("R", "CIP") and b.rn == rn and b.eid == eid and self._session_ok(s, b.att, rn, eid)
        return writer_ok(s.job, b.to_batch_view(), rn, eid)

    def _spec_new(self, s: MS, b: BJ) -> MS:
        if not self._attempt_ok(s, b.att, spec_call=True) or b.st != "A":
            return s
        if self.mut == "S8_spec_in_finalizing":
            rn = s.job.run_no + 1
            self.cover("SPEC_NEW")
            nb = replace(b, st="R", spec=True, rn=rn, eid=rn)
            nj = replace(s.job, run_no=rn, active_execution=(b.att, rn, rn), worker_seen=True, exit_report=None)
            return _set_bj(replace(s, job=nj), nb)
        nxt_job, nxt_bv, kind = authorize_spec(s.job, b.to_batch_view())
        if kind != "new":
            return s
        self.cover("SPEC_NEW")
        nb = replace(b, st=nxt_bv.state, spec=nxt_bv.spec, rn=nxt_bv.run_no, eid=nxt_bv.execution_id)
        return _set_bj(replace(s, job=nxt_job), nb)

    def _spec_duplicate(self, s: MS, b: BJ) -> MS:
        if not self._attempt_ok(s, b.att, spec_call=True) or s.job.active_execution != (b.att, b.rn, b.eid) or not b.rn:
            return s
        self.cover("SPEC_DUPLICATE")
        if self.mut != "SPEC_NOT_IDEMPOTENT":
            return s
        rn = s.job.run_no + 1
        nb = replace(b, rn=rn, eid=rn)
        nj = replace(s.job, run_no=rn, active_execution=(b.att, rn, rn))
        return _set_bj(replace(s, job=nj), nb)

    def _grant_create(self, s: MS, b: BJ, aid: str) -> MS:
        committed = aid in {a.aid for a in s.job.artifacts}
        if not self._writer_ok(s, b, b.rn, b.eid) or s.job.dev or (committed and self.mut != "ARTIFACT_OVERWRITE"):
            self.cover("GRANT_COMMITTED_REJECT" if committed else "GRANT_STALE_REJECT")
            return s
        owned = [
            g for g in s.job.grants
            if g.aid == aid and g.attempt == b.att and g.run_no == b.rn and g.state != "REVOKED"
        ]
        if len(owned) >= MAX_GRANTS_PER_FORMAT:
            return s
        gid = f"grant-{s.grant_seq}"
        grant = GrantRef(gid, aid, b.att, b.rn, b.eid, "OPEN")
        self.cover("GRANT_CREATE")
        nj = replace(s.job, grants=tuple(sorted(s.job.grants + (grant,))))
        return replace(s, job=nj, grant_seq=s.grant_seq + 1)

    def _grant_use(self, s: MS, b: BJ, grant: GrantRef) -> MS:
        if grant.state != "OPEN" or not self._writer_ok(s, b, grant.run_no, grant.execution_id):
            return s
        self.cover("GRANT_USE")
        updated = replace(grant, state="USED")
        grants = tuple(sorted(updated if g == grant else g for g in s.job.grants))
        return replace(s, job=replace(s.job, grants=grants))

    def _commit_artifact(self, s: MS, b: BJ, aid: str, report: str, rn: int, eid: int, zombie: bool = False) -> MS:
        valid = self._writer_ok(s, b, rn, eid)
        if self.mut == "STALE_ARTIFACT_COMMIT" and zombie:
            valid = not is_terminal(s.job) and not s.job.result
        if not valid:
            self.cover("ARTIFACT_STALE_REJECT")
            return s
        existing = next((a for a in s.job.artifacts if a.aid == aid), None)
        if existing is not None:
            if existing.report == report and self.mut != "ARTIFACT_OVERWRITE":
                self.cover("ARTIFACT_DUPLICATE")
                return s
            if self.mut != "ARTIFACT_OVERWRITE":
                self.cover("ARTIFACT_CONFLICT_REJECT")
                return s
        grant = next(
            (g for g in s.job.grants if g.aid == aid and g.attempt == b.att and g.run_no == rn and g.execution_id == eid and g.state == "USED"),
            None,
        )
        if grant is None and self.mut == "STALE_ARTIFACT_COMMIT" and zombie:
            grant = GrantRef(f"stale-{aid}-{b.att}", aid, b.att, rn, eid, "USED")
            s = replace(s, job=replace(s.job, grants=tuple(sorted(s.job.grants + (grant,)))))
        if grant is None or (report != aid + "-report" and self.mut != "ARTIFACT_OVERWRITE"):
            self.cover("ARTIFACT_CONFLICT_REJECT")
            return s
        art = ArtifactRef(aid, report, b.att, grant.gid)
        artifacts = tuple(a for a in s.job.artifacts if a.aid != aid) + (art,)
        if self.mut == "LOST_ARTIFACT":
            artifacts = tuple(a for a in s.job.artifacts if a.aid != aid)
        self.cover("ARTIFACT_COMMIT")
        return replace(s, job=replace(s.job, artifacts=tuple(sorted(artifacts))))

    def _post_result(self, s: MS, b: BJ, outcomes: tuple[tuple[str, str], ...], exam_valid: bool = False) -> MS:
        if self.mut == "RESULT_TRUST_STATUS":
            if not self._writer_ok(s, b, b.rn, b.eid):
                return s
            code = self._manifest_status(s.job.artifacts, outcomes, formats=s.job.formats, dev=s.job.dev, job_kind=s.job.job_kind, exam_valid=exam_valid)
            if code == "FAILED E_WORKER_CRASH":
                code = "SUCCEEDED"
            nj = replace(s.job, result=True, result_code=code, track_outcomes=tuple(sorted(outcomes)), status="FINALIZING")
            return replace(s, job=nj)
        if self.mut == "EXAM_ONLY_CRASH" and s.job.job_kind == "exam_only":
            if not self._writer_ok(s, b, b.rn, b.eid):
                return s
            nj = replace(s.job, result=True, result_code="FAILED E_WORKER_CRASH", exam_record_valid=exam_valid, status="FINALIZING")
            return replace(s, job=nj)
        if self.mut == "NO_RUNNO_fence":
            if not self._writer_ok(s, b, b.rn, b.eid):
                self.cover("RESULT_STALE_REJECT")
                return s
            code = self._manifest_status(s.job.artifacts, outcomes, formats=s.job.formats, dev=s.job.dev, job_kind=s.job.job_kind, exam_valid=exam_valid)
            self.cover("RESULT_" + code.replace("FAILED ", ""))
            nj = replace(s.job, result=True, result_code=code, exam_record_valid=exam_valid or s.job.exam_record_valid, track_outcomes=tuple(sorted(outcomes)), status="FINALIZING")
            return replace(s, job=nj)

        nxt_job, accepted = apply_post_result(s.job, b.to_batch_view(), outcomes, exam_record_valid=exam_valid)
        if not accepted:
            self.cover("RESULT_STALE_REJECT")
            return s
        self.cover("RESULT_" + nxt_job.result_code.replace("FAILED ", ""))
        return replace(s, job=nxt_job)

    def _exit_report(self, s: MS, b: BJ, code: str) -> MS:
        nxt_job, accepted = apply_exit_report(s.job, b.to_batch_view(), code)
        if not accepted:
            self.cover("EXIT_REPORT_STALE_REJECT")
            return s
        self.cover("EXIT_REPORT")
        return replace(s, job=nxt_job)

    def _fence_retry(self, s: MS, b: BJ) -> MS:
        if self.mut == "NO_RETRY_FENCE":
            grants = tuple(
                replace(g, state="REVOKED") if g.state == "OPEN" and g.attempt == b.att and g.run_no == b.rn else g
                for g in s.job.grants
            )
            return replace(s, job=replace(s.job, grants=grants))
        nxt_job, effects = fence_retry(s.job, b.to_batch_view())
        if self.mut == "RESET_WORKER_SEEN":
            nxt_job = replace(nxt_job, worker_seen=False)
        return self._apply_effects(replace(s, job=nxt_job), effects)

    def _manifest_options(self, s: MS) -> list[tuple[tuple[str, str], ...]]:
        if s.job.job_kind == "exam_only":
            return [()]
        fmts = s.job.formats
        if s.job.dev:
            return [
                tuple((f, "DEV_COMPLETE") for f in fmts),
                (("awq", "DEV_COMPLETE"), ("gguf", "ERROR")) if len(fmts) == 2 else (("gguf", "ERROR"),),
                tuple((f, "ERROR") for f in fmts),
                tuple((f, "BOGUS") for f in fmts),
            ]
        shipped = {a.aid for a in s.job.artifacts}
        options: list[tuple[tuple[str, str], ...]] = []
        outcomes = ("NO_PASS", "ERROR", "BUDGET_EXHAUSTED") if "manifest_variants" in self.features else ("NO_PASS", "ERROR")
        for outcome in outcomes:
            options.append(tuple((f, "SHIPPED" if f in shipped else outcome) for f in fmts))
        if not shipped and "manifest_variants" in self.features and len(fmts) == 2:
            options.append((("gguf", "ERROR"), ("awq", "BUDGET_EXHAUSTED")))
        options.append((("gguf", "SHIPPED"), ("awq", "BOGUS")) if len(fmts) == 2 else (("gguf", "BOGUS"),))
        return options

    def events(self, s: MS):
        j = s.job
        cl = s.clocks
        if not is_terminal(j):
            if "manifest_only" not in self.features and not j.result and not j.cancel:
                n_job = replace(j, cancel=True)
                n = replace(s, job=n_job)
                if n_job.status == "QUEUED":
                    n = self._finalize(n, "CANCELLED", "cancel_route")
                else:
                    b = _cur(n)
                    if b and b.st in ("Q", "A"):
                        n = _add_pending(n, ("cancel", b.att))
                yield "user_cancel", n, False
            d = self._dispatch_commit(s)
            if d is not None:
                yield "dispatch", d, True
            if "manifest_only" not in self.features and not j.result and j.status != "QUEUED":
                yield "budget_hook_120", self._set_stop(replace(s, kill=True), "budget"), False
            if "manifest_only" not in self.features and not s.kill:
                yield "kill_switch_100", replace(s, kill=True), False
            vms = [] if "manifest_only" in self.features else [x for x in s.batch if x.st in ("A", "R") or x.zrn]
            if vms:
                n = replace(s, kill=True)
                if not j.result and j.status != "QUEUED":
                    n = self._set_stop(n, "abuse")
                for x in vms:
                    if x.st in LIVE_BATCH_STATES:
                        n = _add_pending(n, ("cancel", x.att))
                yield "vm_egress_cap", n, False

        yield "reconcile", self._reconciler_run(s), True

        if "handler" in self.features and not is_terminal(j) and j.attempt:
            if not s.snap:
                yield "handler_read_batch", replace(s, snap=(j.attempt, _cur(s), j.preemptions)), False
            else:
                yield "handler_commit", self._stale_commit(replace(s, snap=()), s.snap[0], s.snap[1], s.snap[2]), True

        for call in s.pending:
            rest = tuple(c for c in s.pending if c != call)
            n = replace(s, pending=rest)
            kind, att = call
            if kind == "late":
                if _bj(n, att) is None:
                    n_late = _set_bj(n, BJ(att, "Q"))
                    if n_late.job.provisioning == "SPOT" and n_late.clocks.t_c24 and not n_late.clocks.t_s20:
                        n_late = replace(n_late, clocks=replace(n_late.clocks, t_s20=True))
                    yield f"late_create_lands_{att}", n_late, True
                else:
                    yield f"late_create_exists_{att}", n, True
                continue
            if kind == "create" and "late_create" in self.features and _bj(n, att) is None and att == 1:
                yield f"create_ambiguous_late_{att}", _add_pending(n, ("late", att)), False
            if kind == "create":
                if _bj(n, att) is None:
                    n_ok = _set_bj(n, BJ(att, "Q"))
                    if n_ok.job.provisioning == "SPOT" and n_ok.clocks.t_c24 and not n_ok.clocks.t_s20:
                        n_ok = replace(n_ok, clocks=replace(n_ok.clocks, t_s20=True))
                    yield f"create_ok_{att}", n_ok, True
                    yield f"create_ambiguous_lost_{att}", n, False
                    yield f"create_definitive_err_{att}", self._revert(n, att), False
                else:
                    yield f"create_exists_{att}", n, True
            else:
                b = _bj(n, att)
                if b is not None and b.st in LIVE_BATCH_STATES:
                    yield f"cancel_call_{att}", _set_bj(n, replace(b, cancel_called=True)), True
                else:
                    yield f"cancel_call_noop_{att}", n, True
            yield f"api_crash_drops_{kind}_{att}", n, False

        for b in s.batch:
            if b.zrn:
                zombie = replace(b, st="R", rn=b.zrn, eid=b.zeid, zrn=0, zeid=0)
                if not is_terminal(j):
                    for idx, outcomes in enumerate(self._manifest_options(s)):
                        yield (
                            f"zombie_post_result_{idx}_{b.att}",
                            self._post_result(s, zombie, outcomes, exam_valid=(j.job_kind == "exam_only")),
                            False,
                        )
                    yield (
                        f"zombie_artifact_commit_{b.att}",
                        self._commit_artifact(s, zombie, "gguf", "gguf-report", b.zrn, b.zeid, zombie=True),
                        False,
                    )
                    yield f"zombie_spec_reject_{b.att}", s, False
                yield f"zombie_dies_{b.att}", _set_bj(s, replace(b, zrn=0, zeid=0)), True

        for b in s.batch:
            if b.st not in LIVE_BATCH_STATES:
                continue
            if b.cancel_called:
                yield f"batch_cancelled_{b.att}", _set_bj(s, replace(b, st="CXL")), True
            elif "ext_cancel" in self.features and b.att == j.attempt and not is_terminal(j) and b.st != "CIP":
                yield f"external_cancel_{b.att}", _set_bj(s, replace(b, st="CIP", xc=not j.resubmitting)), False
            if b.st == "CIP":
                yield f"cancelling_done_{b.att}", _set_bj(s, replace(b, st="CXL")), True
                if self._writer_ok(s, b, b.rn, b.eid):
                    for outcomes in self._manifest_options(s):
                        yield (
                            f"post_result_while_cancelling_{b.att}",
                            self._post_result(s, b, outcomes, exam_valid=(j.job_kind == "exam_only")),
                            False,
                        )
            if b.st == "Q":
                yield f"vm_assigned_{b.att}", _set_bj(s, replace(b, st="A")), False
            if b.st == "A":
                if self._attempt_ok(s, b.att, spec_call=True):
                    yield f"spec_ok_{b.att}", self._spec_new(s, b), False
                else:
                    yield f"spec_409_exit3_{b.att}", _set_bj(s, replace(b, st="FAIL", code="3")), False
                yield f"never_starts_{b.att}", _set_bj(s, replace(b, st="FAIL", code="1")), False
            if b.st in ("R", "CIP") and b.rn:
                if self._writer_ok(s, b, b.rn, b.eid):
                    yield f"spec_duplicate_{b.att}", self._spec_duplicate(s, b), False
                    if b.st == "R":
                        if j.job_kind != "exam_only":
                            for aid in j.formats:
                                n = self._grant_create(s, b, aid)
                                if n != s:
                                    yield f"storage_grant_{aid}_{b.att}", n, False
                            for g in j.grants:
                                if g.attempt == b.att and g.run_no == b.rn and g.execution_id == b.eid:
                                    n = self._grant_use(s, b, g)
                                    if n != s:
                                        yield f"grant_used_{g.gid}", n, False
                                    if g.state == "USED":
                                        yield (
                                            f"artifact_commit_{g.aid}",
                                            self._commit_artifact(s, b, g.aid, g.aid + "-report", b.rn, b.eid),
                                            False,
                                        )
                            for a in j.artifacts:
                                grant = next(g for g in j.grants if g.gid == a.grant_id)
                                if grant.attempt == b.att and grant.run_no == b.rn and grant.execution_id == b.eid:
                                    yield (
                                        f"artifact_commit_duplicate_{a.aid}",
                                        self._commit_artifact(s, b, a.aid, a.report, b.rn, b.eid),
                                        False,
                                    )
                                    yield (
                                        f"artifact_commit_conflict_{a.aid}",
                                        self._commit_artifact(s, b, a.aid, "different-report", b.rn, b.eid),
                                        False,
                                    )
                        for outcomes in self._manifest_options(s):
                            yield (
                                f"post_result_{b.att}",
                                self._post_result(s, b, outcomes, exam_valid=(j.job_kind == "exam_only")),
                                False,
                            )
                    exit_codes = sorted(EXIT_CODES) if "manifest_variants" in self.features else ("E_DRIVER", "E_SOURCE_GONE")
                    for code in exit_codes:
                        yield f"exit_report_{code}_{b.att}", self._exit_report(s, b, code), False
                    yield f"exit_report_invalid_{b.att}", self._exit_report(s, b, "E_TIMEOUT"), False
                elif not is_terminal(j):
                    yield (
                        f"stale_artifact_reject_{b.att}",
                        self._commit_artifact(s, b, "gguf", "gguf-report", b.rn, b.eid),
                        False,
                    )
                    yield f"exit_report_stale_reject_{b.att}", self._exit_report(s, b, "E_DRIVER"), False
                if j.result:
                    yield f"spec_after_result_reject_{b.att}", self._spec_duplicate(s, b), False
                    yield (
                        f"artifact_after_result_reject_{b.att}",
                        self._commit_artifact(s, b, "gguf", "gguf-report", b.rn, b.eid),
                        False,
                    )
            if b.st == "R":
                if j.result and b.att == j.attempt:
                    yield f"exit0_{b.att}", _set_bj(s, replace(b, st="SUCC")), False
                if not self._writer_ok(s, b, b.rn, b.eid):
                    yield f"fenced_exit3_{b.att}", _set_bj(s, replace(b, st="FAIL", code="3", wc=True)), False
                for code in ("2", "50005", "0"):
                    yield (
                        f"worker_exit_{code}_{b.att}",
                        _set_bj(s, replace(b, st="FAIL" if code != "0" else "SUCC", code=code, wc=True)),
                        False,
                    )
            if b.st == "R" or (b.st == "A" and "boot_retry" in self.features):
                codes = (["50001"] if j.provisioning == "SPOT" else []) + (
                    [] if "preempt_only" in self.features else ["1", "50002"]
                )
                for code in codes:
                    if code == "1" and b.st != "R":
                        continue
                    if b.retries < self.max_retry:
                        n = self._fence_retry(s, b)
                        nb = replace(b, st="Q", retries=b.retries + 1, rn=0, eid=0, zrn=0, zeid=0)
                        n = _set_bj(n, nb)
                        if b.att == j.attempt:
                            n = replace(
                                n,
                                clocks=replace(n.clocks, t_s20=False, t_c24=False, t_st=False),
                            )
                        if code == "50001" and b.att == j.attempt:
                            n = replace(
                                n,
                                job=replace(n.job, preemptions=min(n.job.preemptions + 1, 3)),
                                clocks=replace(n.clocks, t_s20=False, t_c24=False, t_st=False),
                            )
                        yield f"retry_{code}_{b.att}", n, False
                        if code == "50002" and b.rn and "zombie" in self.features:
                            yield (
                                f"retry_{code}_zombie_{b.att}",
                                _set_bj(n, replace(nb, zrn=b.rn, zeid=b.eid)),
                                False,
                            )
                    else:
                        wc = b.st == "R" and code in ("1", "50002")
                        yield f"exhausted_{code}_{b.att}", _set_bj(s, replace(b, st="FAIL", code=code, wc=wc)), False

        if is_terminal(j):
            if not s.t_expire:
                yield "retention_elapsed", replace(s, t_expire=True), True
            elif not s.expired:
                self.cover("HOUSEKEEPING_EXPIRE")
                yield "housekeeping_expire", replace(s, expired=True), True
            return

        b = _cur(s)
        if j.status == "QUEUED" and not cl.t_q72:
            yield "t_queue72", replace(s, clocks=replace(cl, t_q72=True)), True
        if j.status == "DISPATCHED" and not cl.t_d5:
            yield "t_dispatch5", replace(s, clocks=replace(cl, t_d5=True)), True
        if "manifest_only" not in self.features and b and b.st == "Q" and j.provisioning == "SPOT" and not cl.t_s20:
            yield "t_spot20", replace(s, clocks=replace(cl, t_s20=True)), True
        if j.status != "QUEUED" and not (b and b.st in ("A", "R")) and not cl.t_c24:
            # Enforce monotonic clock invariant (t_c24 => t_s20) on Spot-Q
            nxt_s20 = cl.t_s20 or (j.provisioning == "SPOT" and b is not None and b.st == "Q")
            yield "t_cap24", replace(s, clocks=replace(cl, t_c24=True, t_s20=nxt_s20)), True
        if any(x.st in ("A", "R") for x in s.batch) and not cl.t_rc:
            yield "t_run_cap", replace(s, clocks=replace(cl, t_rc=True)), True
        if "manifest_only" not in self.features and b and b.st in ("A", "R") and not cl.t_st:
            yield "t_stall", replace(s, clocks=replace(cl, t_st=True)), False
        if j.result and b and b.st in LIVE_BATCH_STATES and not cl.t_r10:
            yield "t_result10", replace(s, clocks=replace(cl, t_r10=True)), True

    def _track_snap(self, prev: MS, n: MS) -> MS:
        if n.snap and self.mut != "S3_no_rev_check" and _jobdoc(n) != _jobdoc(prev):
            return replace(n, snap=())
        timers = ("t_q72", "t_d5", "t_s20", "t_c24", "t_rc", "t_st", "t_r10")
        if n.snap and any(getattr(n.clocks, t) and not getattr(prev.clocks, t) for t in timers):
            return replace(n, snap=())
        return n

    @staticmethod
    def _rel(v: int, run_no: int) -> int:
        return 0 if v == 0 else (CUR if v == run_no else OLD)

    def _canon_bj(self, j: JobState, x: BJ, snapshot: bool = False) -> BJ:
        st = x.st
        att = x.att
        cancel_called = x.cancel_called
        retries = x.retries
        spec = x.spec
        rn = x.rn
        eid = x.eid
        zrn = x.zrn
        zeid = x.zeid
        code = x.code
        wc = x.wc
        xc = x.xc

        if snapshot:
            cancel_called = False
            retries = retries if st == "Q" and j.status == "RUNNING" else 0
            spec = spec if st in ("R", "FAIL") else False
            if st not in GONE_BATCH_STATES:
                rn = 0
                eid = 0
            zrn = 0
            zeid = 0

        if st in GONE_BATCH_STATES:
            cancel_called = False
            retries = 0
        else:
            retries = retries if st in ("Q", "A", "R") else 0

        spec = spec if st in ("Q", "A", "R", "FAIL") else False
        code = code if st == "FAIL" else ""
        wc = wc if st in ("SUCC", "FAIL") else False

        referenced = j.active_execution == (att, rn, eid) or (
            j.exit_report is not None and j.exit_report[:3] == (att, rn, eid)
        )
        if st not in ("R", "CIP") and not (st in GONE_BATCH_STATES and referenced):
            rn = 0
            eid = 0
        if st not in ("CIP", "CXL"):
            xc = False
        if st in GONE_BATCH_STATES and (att != j.attempt or is_terminal(j)):
            st = "CXL"
            cancel_called = False
            retries = 0
            spec = False
            rn = 0
            eid = 0
            code = ""
            wc = False
            xc = False
        elif not (st in LIVE_BATCH_STATES or att == j.attempt or zrn):
            retries = 0
            spec = False
            rn = 0
            eid = 0
            code = ""
            wc = False
            xc = False

        j_rn = j.run_no
        return BJ(
            att=att,
            st=st,
            code=code,
            cancel_called=cancel_called,
            retries=retries,
            spec=spec,
            rn=0 if rn == 0 else (CUR if rn == j_rn else OLD),
            eid=0 if eid == 0 else (CUR if eid == j_rn else OLD),
            zrn=0 if zrn == 0 else (CUR if zrn == j_rn else OLD),
            zeid=0 if zeid == 0 else (CUR if zeid == j_rn else OLD),
            wc=wc,
            xc=xc,
        )

    def _canon(self, s: MS) -> MS:
        j = s.job
        b = _cur(s)
        j_rn = j.run_no
        exit_rep = j.exit_report
        if exit_rep and (
            j.result
            or j.stop_reason is not None
            or j.cancel
            or j.resubmitting
            or (b and b.st in GONE_BATCH_STATES and not (b.st == "FAIL" and b.code == "2"))
        ):
            exit_rep = None
        if exit_rep is not j.exit_report:
            j = replace(j, exit_report=exit_rep)
        j_pre = j

        artifact_grants = {a.grant_id for a in j.artifacts} if j.artifacts else set()
        if j.grants:
            retained = tuple(
                g
                for g in j.grants
                if g.gid in artifact_grants
                or (g.state == "OPEN" and g.attempt == j.attempt and g.run_no == j_rn)
                or (
                    g.state == "USED"
                    and b
                    and g.attempt == b.att
                    and self._writer_ok(replace(s, job=j), b, g.run_no, g.execution_id)
                )
            )
            gid_map = {
                g.gid: (
                    g.gid
                    if g.gid.startswith("artifact-grant:")
                    else (
                        f"artifact-grant:{g.aid}:{g.attempt}"
                        if g.gid in artifact_grants
                        else f"grant:{g.aid}:{g.attempt}:{0 if g.run_no == 0 else (CUR if g.run_no == j_rn else OLD)}:{0 if g.execution_id == 0 else (CUR if g.execution_id == j_rn else OLD)}"
                    )
                )
                for g in retained
            }
            grants = tuple(
                sorted(
                    GrantRef(
                        gid=gid_map[g.gid],
                        aid=g.aid,
                        attempt=g.attempt,
                        run_no=0 if g.run_no == 0 else (CUR if g.run_no == j_rn else OLD),
                        execution_id=0 if g.execution_id == 0 else (CUR if g.execution_id == j_rn else OLD),
                        state=g.state,
                    )
                    for g in retained
                )
            )
            artifacts = (
                tuple(ArtifactRef(a.aid, a.report, a.attempt, gid_map[a.grant_id]) for a in j.artifacts)
                if j.artifacts
                else ()
            )
        else:
            grants = ()
            artifacts = ()

        ae = j.active_execution
        active = (
            (ae[0], 0 if ae[1] == 0 else (CUR if ae[1] == j_rn else OLD), 0 if ae[2] == 0 else (CUR if ae[2] == j_rn else OLD))
            if ae
            else ()
        )
        report = (
            (exit_rep[0], 0 if exit_rep[1] == 0 else (CUR if exit_rep[1] == j_rn else OLD), 0 if exit_rep[2] == 0 else (CUR if exit_rep[2] == j_rn else OLD), exit_rep[3])
            if exit_rep
            else None
        )
        reads = (b,) + ((s.snap[1],) if s.snap else ())
        snap = (
            (s.snap[0], self._canon_bj(j_pre, s.snap[1], snapshot=True), s.snap[2] if s.snap[1].st == "Q" else 0)
            if s.snap and s.snap[1] is not None
            else s.snap
        )
        pending = (
            tuple(
                call
                for call in s.pending
                if (call[0] == "cancel" and _bj(s, call[1]) is not None and _bj(s, call[1]).st in LIVE_BATCH_STATES)
                or (call[0] != "cancel" and _bj(s, call[1]) is None)
            )
            if s.pending
            else ()
        )
        batch_canon = tuple(self._canon_bj(j_pre, x) for x in s.batch) if s.batch else ()

        if is_terminal(j):
            nj = JobState(
                status=j.status,
                code=j.code,
                job_kind=j.job_kind,
                exam_record_valid=j.exam_record_valid,
                attempt=j.attempt,
                run_no=CUR if j_rn else 0,
                active_execution=(),
                provisioning="SPOT",
                cancel=False,
                stop_reason=j.stop_reason,
                stop_first=j.stop_first,
                resubmitting=j.resubmitting,
                result=j.result,
                result_code=j.result_code,
                track_outcomes=j.track_outcomes,
                artifacts=artifacts,
                grants=grants,
                api_retries=j.api_retries,
                exit_report=None,
                error=j.error,
                worker_seen=j.worker_seen,
                retention_set=j.retention_set,
                acct_active=j.acct_active,
                acct_usd=j.acct_usd,
                fin_rule=j.fin_rule,
                fin_cls=j.fin_cls,
                fin_seen=j.fin_seen,
                fin_steer=j.fin_steer,
                lost_seen=0,
                submit_err=0,
                preemptions=0,
                dev=j.dev,
                formats=j.formats,
                sm_rev=j.sm_rev,
            )
            return MS(
                job=nj,
                clocks=ClockView(),
                g_active=s.g_active,
                g_usd=s.g_usd,
                grant_seq=0,
                kill=False,
                std_ok=s.std_ok,
                t_expire=s.t_expire,
                expired=s.expired,
                batch=batch_canon,
                pending=pending,
                snap=(),
            )

        cl = s.clocks
        cl_out = ClockView(
            t_q72=cl.t_q72 and j.status == "QUEUED",
            t_d5=cl.t_d5 and j.status == "DISPATCHED" and any(x is None for x in reads),
            t_s20=cl.t_s20 and j.provisioning == "SPOT" and any(x is not None and x.st == "Q" for x in reads),
            t_c24=cl.t_c24
            and j.status != "QUEUED"
            and any(
                x is None or x.st == "Q" or (self.mut == "S6_D2_any_no_vm" and x.st in GONE_BATCH_STATES)
                for x in reads
            ),
            t_rc=cl.t_rc,
            t_st=cl.t_st and any(x is not None and x.st in ("A", "R") for x in reads),
            t_r10=cl.t_r10 and j.result and any(x is not None and x.st in LIVE_BATCH_STATES for x in reads),
        )
        nj = JobState(
            status=j.status,
            code=j.code,
            job_kind=j.job_kind,
            exam_record_valid=j.exam_record_valid,
            attempt=j.attempt,
            run_no=CUR if j_rn else 0,
            active_execution=active,
            provisioning=j.provisioning,
            cancel=j.cancel,
            stop_reason=j.stop_reason,
            stop_first=j.stop_first,
            resubmitting=j.resubmitting,
            result=j.result,
            result_code=j.result_code,
            track_outcomes=j.track_outcomes,
            artifacts=artifacts,
            grants=grants,
            api_retries=j.api_retries,
            exit_report=report,
            error=j.error,
            worker_seen=j.worker_seen,
            retention_set=j.retention_set,
            acct_active=j.acct_active,
            acct_usd=j.acct_usd,
            fin_rule=j.fin_rule,
            fin_cls=j.fin_cls,
            fin_seen=j.fin_seen,
            fin_steer=j.fin_steer,
            lost_seen=j.lost_seen if any(x is None or x.st == "CXL" for x in reads) else 0,
            submit_err=j.submit_err,
            preemptions=j.preemptions if j.provisioning == "SPOT" else 0,
            dev=j.dev,
            formats=j.formats,
            sm_rev=j.sm_rev,
        )
        return MS(
            job=nj,
            clocks=cl_out,
            g_active=s.g_active,
            g_usd=s.g_usd,
            grant_seq=0,
            kill=s.kill,
            std_ok=s.std_ok,
            t_expire=s.t_expire,
            expired=s.expired,
            batch=batch_canon,
            pending=pending,
            snap=snap,
        )

    def _writers(self, s: MS) -> int:
        n = 0
        for b in s.batch:
            if b.st in ("R", "CIP") and b.rn and self._writer_ok(s, b, b.rn, b.eid):
                n += 1
            if b.zrn and self._session_ok(s, b.att, b.zrn, b.zeid):
                n += 1
        return n

    def check(self, prev: MS | None, s: MS, ev: str) -> list[str]:
        errs: list[str] = []
        j = s.job
        if s.g_active != int(j.acct_active) or s.g_usd != j.acct_usd:
            errs.append("counter drift: global counters differ from acct")
        if s.g_active < 0 or s.g_usd < 0:
            errs.append("negative counter")
        b_cur = _cur(s)
        if b_cur is not None and b_cur.st == "Q" and j.provisioning == "SPOT" and s.clocks.t_c24 and not s.clocks.t_s20:
            errs.append("clock monotonicity violated: t_c24 without t_s20 on Spot-Q")
        if prev is not None:
            pj = prev.job
            if pj.worker_seen and not j.worker_seen:
                errs.append("sticky worker_seen was reset")
            if prev.clocks.t_rc and j.attempt > pj.attempt:
                errs.append("new attempt created after run_cap was reached")
            if is_terminal(pj) and (not is_terminal(j) or (j.code, j.fin_cls) != (pj.code, pj.fin_cls)):
                errs.append(f"terminal job changed: {pj.code} -> {j.status}/{j.code}")
            if pj.stop_reason is not None and j.stop_reason != pj.stop_reason and not is_terminal(j):
                errs.append("stop_reason overwritten")
            if pj.artifacts != j.artifacts and not (s.expired and ev == "housekeeping_expire"):
                old = {a.aid: a for a in pj.artifacts}
                new = {a.aid: a for a in j.artifacts}
                for aid, artifact in old.items():
                    if aid not in new:
                        errs.append(f"committed artifact lost: {aid}")
                    elif new[aid] != artifact:
                        errs.append(f"committed artifact overwritten: {aid}")
            if (
                s.expired != prev.expired
                and (not s.expired or not is_terminal(pj) or not prev.t_expire or ev != "housekeeping_expire")
            ):
                errs.append("artifact retention expired before retention_elapsed")
            if ev.startswith("artifact_commit"):
                for artifact in pj.artifacts:
                    replacement = next((a for a in j.artifacts if a.aid == artifact.aid), None)
                    old_grant = next((g for g in pj.grants if g.gid == artifact.grant_id), None)
                    new_grant = next((g for g in j.grants if g.gid == replacement.grant_id), None) if replacement else None
                    if old_grant and new_grant and (
                        (old_grant.attempt, old_grant.run_no, old_grant.execution_id)
                        != (new_grant.attempt, new_grant.run_no, new_grant.execution_id)
                    ):
                        errs.append(f"committed artifact grant changed: {artifact.aid}")
            if ev in ("artifact_commit_gguf", "artifact_commit_awq") and not any(
                a.aid == ev.removeprefix("artifact_commit_") for a in j.artifacts
            ):
                errs.append("accepted artifact commit did not register its artifact")
            if ev.startswith("spec_duplicate") and j.run_no != pj.run_no:
                errs.append("duplicate /spec advanced run_no")
            allowed_status = {
                "QUEUED": {"QUEUED", "DISPATCHED", "T"},
                "DISPATCHED": {"DISPATCHED", "PROVISIONING", "RUNNING", "PREEMPTED", "QUEUED", "FINALIZING", "T"},
                "PROVISIONING": {"PROVISIONING", "RUNNING", "PREEMPTED", "DISPATCHED", "FINALIZING", "T"},
                "RUNNING": {"RUNNING", "PREEMPTED", "DISPATCHED", "FINALIZING", "T"},
                "PREEMPTED": {"PREEMPTED", "RUNNING", "DISPATCHED", "FINALIZING", "T"},
                "FINALIZING": {"FINALIZING", "T"},
                "T": {"T"},
            }
            if j.status not in allowed_status[pj.status]:
                errs.append(f"status moved backward: {pj.status} -> {j.status}")
            if ev.startswith("zombie_artifact_commit") and j.artifacts != pj.artifacts and not self._writer_ok(
                prev,
                next(x for x in prev.batch if x.zrn),
                next(x for x in prev.batch if x.zrn).zrn,
                next(x for x in prev.batch if x.zrn).zeid,
            ):
                errs.append("stale/zombie artifact commit was accepted")
            if ev.startswith("zombie_post_result") and j.result != pj.result:
                old_z = next(x for x in prev.batch if x.zrn)
                zombie = replace(old_z, st="R", rn=old_z.zrn, eid=old_z.zeid, zrn=0, zeid=0)
                if not self._writer_ok(prev, zombie, zombie.rn, zombie.eid):
                    errs.append("stale/zombie result was accepted")
            if ev.startswith("reconcile") and _cur(s) is not None and _cur(s).st in GONE_BATCH_STATES:
                old_b = _cur(prev)
                if old_b is not None and old_b.st in GONE_BATCH_STATES and old_b.rn and any(
                    g.state == "OPEN" and g.attempt == old_b.att and g.run_no == old_b.rn for g in j.grants
                ):
                    errs.append("an ended execution retained an open grant")
            if ev == "reconcile" and _cur(prev) is not None:
                old_b = _cur(prev)
                f4_expected = (
                    "no_task_retry" in self.features
                    and old_b.st == "FAIL"
                    and (old_b.code in API_RETRY_CODES or (self.mut == "FALLBACK_RETRIES_NONRETRYABLE" and old_b.code == "2"))
                    and pj.api_retries < 1
                    and not prev.kill
                    and not prev.clocks.t_rc
                    and pj.stop_reason is None
                    and not pj.cancel
                    and not pj.resubmitting
                    and not pj.result
                )
                if f4_expected:
                    if old_b.code not in API_RETRY_CODES:
                        errs.append("a non-retryable exit acquired a new attempt")
                    if j.attempt != pj.attempt + 1:
                        errs.append("API retry did not issue a fresh attempt/token")
                    if j.api_retries != pj.api_retries + 1 or j.api_retries > 1:
                        errs.append("API retry did not consume exactly one bounded retry")
                    if j.active_execution or j.worker_seen != pj.worker_seen:
                        errs.append("API retry retained an old execution or reset worker_seen")
                    if any(g.state == "OPEN" and g.attempt == old_b.att for g in j.grants):
                        errs.append("API retry retained an open grant")
            if pj.result and ev.startswith("spec_ok"):
                errs.append("/spec accepted after /result")
            if ev.startswith("spec_after_result_reject"):
                bx = next(x for x in prev.batch if x.st in ("R", "CIP") and x.rn)
                if self._attempt_ok(prev, bx.att, spec_call=True) and pj.active_execution == (bx.att, bx.rn, bx.eid):
                    errs.append("idempotent /spec was authorized after /result")
        if is_terminal(j) and (j.acct_active or j.acct_usd or not j.retention_set):
            errs.append("terminal job still holds acct or lacks retention")
        if is_terminal(j) and any(g.state == "OPEN" for g in j.grants):
            errs.append("terminal job still has an open storage grant")
        aids = [a.aid for a in j.artifacts]
        if len(aids) != len(set(aids)):
            errs.append("duplicate artifact ID")
        gids = [g.gid for g in j.grants]
        if len(gids) != len(set(gids)):
            errs.append("duplicate grant ID")
        for a in j.artifacts:
            if not a.attempt:
                errs.append("artifact lacks attempt provenance")
            if not any(
                g.gid == a.grant_id and g.aid == a.aid and g.attempt == a.attempt and g.run_no and g.execution_id and g.state == "USED"
                for g in j.grants
            ):
                errs.append(f"artifact lacks its verified used grant: {a.aid}")
        if prev is not None and not is_terminal(prev.job) and is_terminal(j):
            seen = prev.snap[1] if ev == "handler_commit" and prev.snap else _cur(prev)
            if b_cur is not None and b_cur.st in LIVE_BATCH_STATES and seen is not None and prev.job.status != "QUEUED":
                errs.append(f"finalized as {j.code} while the current Batch job is still live")
        if prev is not None and not prev.job.resubmitting and j.resubmitting:
            b0 = prev.snap[1] if ev == "handler_commit" and prev.snap else _cur(prev)
            if prev.kill:
                errs.append("Phase 1 started while kill_switch is on")
            if b0 is not None and b0.st not in ("Q", "FAIL"):
                errs.append(f"Phase 1 started while the current Batch job is {b0.st}")
        if prev is not None and prev.job.resubmitting and j.attempt > prev.job.attempt:
            b0 = _cur(prev)
            if b0 is not None and b0.xc:
                errs.append("a new attempt started after someone else cancelled the Batch job")
        if prev is not None and prev.job.stop_reason is None and j.stop_reason == "capacity":
            b0 = prev.snap[1] if ev == "handler_commit" and prev.snap else _cur(prev)
            if b0 is not None and b0.st in ("SUCC", "FAIL"):
                errs.append("D2 set capacity on a finished Batch job")
        if ev == "reconcile" and j.status == "QUEUED":
            for x in s.batch:
                if x.st in LIVE_BATCH_STATES and not x.cancel_called and ("cancel", x.att) not in s.pending:
                    errs.append("a live Batch job of a QUEUED job is left running after a reconciler run")
        if is_terminal(j):
            if j.job_kind == "exam_only" and j.result and j.code != "EXAM_COMPLETE":
                errs.append("exam_only job failed to reach EXAM_COMPLETE")
            if j.code == "FAILED E_WORKER_CRASH" and j.result and derive_manifest_status(
                j.artifacts, j.track_outcomes, formats=j.formats, dev=j.dev, job_kind=j.job_kind, exam_record_valid=j.exam_record_valid
            ) != "FAILED E_WORKER_CRASH":
                errs.append("a valid manifest was changed into E_WORKER_CRASH")
            if j.fin_cls == "FULL" and (j.fin_seen or j.fin_steer):
                errs.append(f"full refund after worker activity or worker-chosen outcome: {j.code} by {j.fin_rule}")
            expected = ("FULL", "CAPPED") if outcome_code(j.code) in REFUNDED_CODES and j.code not in ("PARTIAL", "EXAM_COMPLETE") else ("NONE",)
            if j.fin_cls not in expected:
                errs.append(f"refund class {j.fin_cls} contradicts outcome {j.code}")
            if j.result and j.code != j.result_code:
                errs.append(f"finished work lost: result {j.result_code} became {j.code}")
            if j.result:
                derived = derive_manifest_status(
                    j.artifacts, j.track_outcomes, formats=j.formats, dev=j.dev, job_kind=j.job_kind, exam_record_valid=j.exam_record_valid
                )
                if j.result_code != derived:
                    errs.append(f"invalid or inconsistent manifest accepted as {j.result_code}")
            if not j.result and j.stop_first and j.code != STOP_OUTCOME[j.stop_first] and j.code != "CANCELLED":
                errs.append(f"stop {j.stop_first} ended as {j.code}")
            if j.code == "E_TIMEOUT" and j.stop_first not in (None, "timeout") and not j.cancel:
                errs.append("timeout outcome without timeout cause")
            if j.code == "PARTIAL" and (not j.artifacts or (not j.result and not j.error)):
                errs.append("PARTIAL does not account for committed work and its error")
            if s.expired and not j.retention_set:
                errs.append("expired object bytes lack a finalization retention timestamp")
        else:
            live = [b for b in s.batch if b.st in LIVE_BATCH_STATES]
            if len([b for b in live if not b.cancel_called and b.att != j.attempt and not j.resubmitting]) > 1:
                errs.append("two uncancelled superseded Batch jobs")
            if self._writers(s) > 1:
                errs.append("two executions can write")
            if j.active_execution and (j.active_execution[0] != j.attempt or j.active_execution[1] != j.run_no):
                errs.append("active execution does not match current attempt/run")
            if (
                b_cur is not None
                and b_cur.st == "CXL"
                and j.stop_reason is None
                and not j.resubmitting
                and not j.result
                and not j.cancel
                and j.status != "QUEUED"
                and not is_terminal(self._reconciler_run(self._reconciler_run(s)).job)
            ):
                errs.append("externally cancelled Batch job not finalized within two reconciler runs")
        return errs

    def explore(self, init: MS) -> tuple[int, list[str], set[str]]:
        seen: dict[MS, tuple[MS, str] | None] = {init: None}
        q = deque([init])
        rev: dict[MS, list[MS]] = {}
        violations: list[tuple[str, str, MS, MS]] = []
        out: list[str] = []

        while q:
            s = q.popleft()
            for name, n, helpful in self.events(s):
                if name.startswith("spec_after_result"):
                    self.cover("SPEC_AFTER_RESULT_REJECT")
                n = self._track_snap(s, n)
                if name.startswith("spec_duplicate") and n.job.run_no != s.job.run_no:
                    violations.append(("duplicate /spec advanced run_no", name, s, n))
                zombies = {(x.att, self._rel(x.zrn, n.job.run_no), self._rel(x.zeid, n.job.run_no)) for x in n.batch if x.zrn}
                n = self._canon(n)
                if zombies != {(x.att, x.zrn, x.zeid) for x in n.batch if x.zrn}:
                    violations.append(("canonicalization lost a surviving VM identity", name, s, n))
                is_new = n not in seen
                if is_new and self._canon(n) != n:
                    violations.append(("canonicalization is not idempotent", name, s, n))
                for e in self.check(s, n, name):
                    violations.append((e, name, s, n))
                if helpful:
                    rev.setdefault(n, []).append(s)
                if is_new:
                    seen[n] = (s, name)
                    q.append(n)
            if self.mut and violations:
                break
            if len(seen) > MAX_STATES:
                out.append(f"state bound exhausted at {len(seen)}")
                return 2, out, set(self.coverage)

        # Check canonicalize_status_events same-ms tie-breaking (catches CANON_EVENT_UNSORTED)
        same_ns = [
            BatchTaskEvent(event_time_ns=1000, state="FAILED", exit_code="1"),
            BatchTaskEvent(event_time_ns=1000, state="RUNNING"),
            BatchTaskEvent(event_time_ns=1000, state="PENDING"),
        ]
        ordered = tuple(same_ns) if self.mut == "CANON_EVENT_UNSORTED" else canonicalize_status_events(same_ns)
        if tuple(e.state for e in ordered) != ("PENDING", "RUNNING", "FAILED"):
            violations.append(("canonicalize_status_events violated precedence rank", "canon_events", init, init))

        if self.mut and violations:
            e, name, _a, _b = violations[0]
            out.append(f"caught after {len(seen)} states: {e} | event: {name}")
            return 1, out, set(self.coverage)

        good = {
            s
            for s in seen
            if is_terminal(s.job) and not any(b.st in LIVE_BATCH_STATES or b.zrn for b in s.batch) and not s.pending
        }
        work = deque(good)
        while work:
            n = work.popleft()
            for p in rev.get(n, ()):
                if p not in good:
                    good.add(p)
                    work.append(p)
        stuck = [s for s in seen if s not in good]
        out.append(f"states explored: {len(seen)}; violations: {len(violations)}; stuck: {len(stuck)}")
        for e, name, _a, _b in violations[:3]:
            out.append(f" - {e} | event: {name}")
        return (0 if not violations and not stuck and self.bound_hits == 0 else 1), out, set(self.coverage)


CONFIGS: tuple[tuple[str, int, int, set[str]], ...] = (
    ("base", 1, 1, {"ext_cancel"}),
    ("zombie", 1, 1, {"zombie"}),
    ("handler", 0, 1, {"handler"}),
    ("preempt", 3, 1, {"preempt_only", "boot_retry", "ext_cancel"}),
    ("handler_cancel", 0, 1, {"handler", "ext_cancel"}),
    ("late_create", 0, 2, {"late_create"}),
    ("single_execution_fallback", 0, 1, {"no_task_retry", "ext_cancel", "late_create"}),
    ("manifests", 0, 1, {"manifest_variants", "manifest_only"}),
    ("dev_manifest", 0, 1, {"dev", "manifest_only"}),
    ("exam_only", 0, 1, {"exam_only", "manifest_only"}),
    ("combined", 1, 1, {"handler", "zombie", "ext_cancel", "boot_retry"}),
)

MUTATION_CONFIG: dict[str, tuple[str, bool]] = {
    "V4_stop_overrides_result": ("base", False),
    "V5_finalize_by_status": ("late_create", True),
    "V7_unguarded_revert": ("late_create", True),
    "V8_resubmit_before_limits": ("handler_cancel", True),
    "V16_overwrite_stop": ("base", False),
    "S3_no_rev_check": ("handler_cancel", True),
    "S6_reset_on_cancelled": ("base", True),
    "NO_RUNNO_fence": ("zombie", True),
    "S5_no_E0": ("handler_cancel", True),
    "S12_reap_no_queued": ("late_create", True),
    "STALE_ARTIFACT_COMMIT": ("zombie", True),
    "NO_RETRY_FENCE": ("zombie", True),
    "FALLBACK_REUSES_ATTEMPT": ("single_execution_fallback", True),
    "FALLBACK_RETRIES_NONRETRYABLE": ("single_execution_fallback", True),
    "EXAM_ONLY_CRASH": ("exam_only", True),
    "CANON_EVENT_UNSORTED": ("exam_only", True),
}

REQUIRED_COVERAGE: set[str] = {
    "A1",
    "A2",
    "B1",
    "B2",
    "B3",
    "C1",
    "C2",
    "C3",
    "D1",
    "D2",
    "D3",
    "D4",
    "E0",
    "E1",
    "E2",
    "F1",
    "F2",
    "F3_NO_ARTIFACT",
    "F3_WITH_ARTIFACTS",
    "G1",
    "G2",
    "H1",
    "PHASE1",
    "PHASE2",
    "REVERT",
    "REAP",
    "DISPATCH",
    "DISPATCH_RUNCAP",
    "SPEC_NEW",
    "SPEC_DUPLICATE",
    "SPEC_RETRY_FENCE",
    "SPEC_AFTER_RESULT_REJECT",
    "ENDED_FENCE",
    "F4",
    "GRANT_CREATE",
    "GRANT_USE",
    "GRANT_COMMITTED_REJECT",
    "ARTIFACT_COMMIT",
    "ARTIFACT_DUPLICATE",
    "ARTIFACT_CONFLICT_REJECT",
    "ARTIFACT_STALE_REJECT",
    "EXIT_REPORT",
    "EXIT_REPORT_STALE_REJECT",
    "RESULT_SUCCEEDED",
    "RESULT_PARTIAL",
    "RESULT_NO_PASS",
    "RESULT_E_TRACK_ERROR",
    "RESULT_E_TIMEOUT",
    "RESULT_E_WORKER_CRASH",
    "RESULT_DEV_COMPLETE",
    "RESULT_EXAM_COMPLETE",
    "RESULT_STALE_REJECT",
    "HOUSEKEEPING_EXPIRE",
    "STOP_stalled",
    "STOP_timeout",
    "STOP_budget",
    "STOP_capacity",
    "STOP_abuse",
}


def run_config(
    name: str,
    retry: int,
    sub: int,
    feats: set[str],
    std_ok: bool,
    mutation: str = "",
) -> tuple[int, list[str], set[str]]:
    max_att = sub + (2 if "no_task_retry" in feats else 1)
    exp = _Explorer(
        max_retry=retry,
        max_submit_err=sub,
        max_attempt=max_att,
        features=set(feats),
        mut=mutation,
    )
    init_formats = (
        FORMATS_DEFAULT
        if ("manifest_variants" in feats or "dev" in feats)
        else (() if "exam_only" in feats else ("gguf",))
    )
    init_job = JobState(
        dev=("dev" in feats),
        job_kind="exam_only" if "exam_only" in feats else "optimize",
        formats=init_formats,
    )
    init = MS(job=init_job, std_ok=std_ok)
    return exp.explore(init)


def _run_config_task(args: tuple[str, int, int, tuple[str, ...], bool, str]) -> tuple[str, bool, str, int, list[str], set[str]]:
    name, retry, sub, feats_t, std_ok, mutation = args
    code, lines, cov = run_config(name, retry, sub, set(feats_t), std_ok, mutation)
    return name, std_ok, mutation, code, lines, cov


def collect_reachable_job_states(
    *,
    max_states: int = 1500,
    config_names: tuple[str, ...] = ("base", "preempt", "exam_only"),
) -> list[JobState]:
    """Explore bounded BFS per config over production ReconcilerKernel returning unique reachable JobStates."""
    unique_jobs: dict[JobState, None] = {}
    valid_configs = [c for c in config_names if any(cfg[0] == c for cfg in CONFIGS)]
    per_cfg_cap = max(50, max_states // max(1, len(valid_configs)))
    cfg_by_name = {c[0]: c for c in CONFIGS}
    for cname in valid_configs:
        _name, retry, sub, feats = cfg_by_name[cname]
        max_att = sub + (2 if "no_task_retry" in feats else 1)
        exp = _Explorer(
            max_retry=retry,
            max_submit_err=sub,
            max_attempt=max_att,
            features=set(feats),
            mut="",
        )
        init_formats = (
            FORMATS_DEFAULT
            if ("manifest_variants" in feats or "dev" in feats)
            else (() if "exam_only" in feats else ("gguf",))
        )
        init_job = JobState(
            dev=("dev" in feats),
            job_kind="exam_only" if "exam_only" in feats else "optimize",
            formats=init_formats,
        )
        init = MS(job=init_job, std_ok=True)
        seen: set[MS] = {init}
        cfg_jobs: dict[JobState, None] = {init.job: None}
        q: deque[MS] = deque([init])
        explored = 0
        while q and explored < per_cfg_cap * 3 and len(cfg_jobs) < per_cfg_cap:
            cur = q.popleft()
            explored += 1
            for _label, nxt, _helpful in exp.events(cur):
                nxt = exp._canon(exp._track_snap(cur, nxt))
                cfg_jobs[nxt.job] = None
                if nxt not in seen:
                    seen.add(nxt)
                    q.append(nxt)
                if len(cfg_jobs) >= per_cfg_cap:
                    break
        unique_jobs.update(cfg_jobs)
    return list(unique_jobs.keys())


def contract_checks() -> tuple[int, set[str]]:
    """Exercise defensive guards and canonicalize/exam_only contracts."""
    errors: list[str] = []
    cov: set[str] = set()

    queued = JobState(status="QUEUED")
    ended, fx = reconcile_step(queued, None, ClockView(t_rc=True), GlobalPolicyView())
    for item in fx:
        if item.kind == "rule_fired":
            cov.add(item.rule)
    if ended.code != "E_TIMEOUT" or ended.fin_rule != "B2":
        errors.append("B2 does not stop an exhausted queued job")
    if dispatch_step(queued, ClockView(t_rc=True), GlobalPolicyView()) is not None:
        errors.append("dispatch guard permits a new attempt after run_cap")
    cov.add("DISPATCH_RUNCAP")

    dup_job = JobState(status="RUNNING", attempt=1, run_no=1, active_execution=(1, 1, 1))
    dup_batch = BatchView(attempt=1, state="R", spec=True, run_no=1, execution_id=1)
    nxt_j, _nxt_b, kind = authorize_spec(dup_job, dup_batch)
    if kind != "duplicate" or nxt_j.run_no != 1:
        errors.append("idempotent /spec contract changed the run")

    ordered = canonicalize_status_events(
        [
            BatchTaskEvent(event_time_ns=10, state="SUCCEEDED"),
            BatchTaskEvent(event_time_ns=10, state="PENDING"),
            BatchTaskEvent(event_time_ns=10, state="RUNNING"),
        ]
    )
    if [e.state for e in ordered] != ["PENDING", "RUNNING", "SUCCEEDED"]:
        errors.append("canonicalize_status_events failed precedence tie-break")

    if derive_manifest_status((), (), job_kind="exam_only", exam_record_valid=True) != "EXAM_COMPLETE":
        errors.append("exam_only valid manifest did not produce EXAM_COMPLETE")
    if derive_manifest_status((), (), job_kind="exam_only", exam_record_valid=False) != "FAILED E_WORKER_CRASH":
        errors.append("exam_only invalid manifest did not reject")

    return int(bool(errors)), cov


def run_all_checks(*, include_mutations: bool = True) -> tuple[int, dict[str, Any]]:
    rc = 0
    coverage: set[str] = set()
    config_results: list[str] = []

    config_tasks = [
        (name, retry, sub, tuple(sorted(feats)), std_ok, "")
        for name, retry, sub, feats in CONFIGS
        for std_ok in (True, False)
    ]
    mutation_tasks: list[tuple[str, int, int, tuple[str, ...], bool, str]] = []
    if include_mutations:
        for mutation in MUTATIONS:
            cfg_name, std_ok = MUTATION_CONFIG.get(mutation, ("base", True))
            name, retry, sub, feats = next(c for c in CONFIGS if c[0] == cfg_name)
            mutation_tasks.append((name, retry, sub, tuple(sorted(feats)), std_ok, mutation))

    all_tasks = config_tasks + mutation_tasks
    # Schedule heaviest configs (combined, late_create, zombie) first to minimize makespan
    priority_order = {"combined": 0, "late_create": 1, "zombie": 2, "preempt": 3, "base": 4}
    all_tasks.sort(key=lambda t: (0 if t[5] == "" else 1, priority_order.get(t[0], 5), not t[4]))
    caught: list[str] = []
    escaped: list[str] = []

    workers = min(8, os.cpu_count() or 2)
    with ProcessPoolExecutor(max_workers=workers) as pool:
        futures = [pool.submit(_run_config_task, t) for t in all_tasks]
        for fut in as_completed(futures):
            name, std_ok, mut, code, lines, cov = fut.result()
            if mut == "":
                rc |= code
                coverage |= cov
                config_results.append(f"{name}({std_ok}): rc={code} {lines[0]}")
            else:
                if code == 1 and lines and "caught after" in lines[0]:
                    caught.append(mut)
                else:
                    escaped.append(mut)
                    rc = 1

    c_rc, c_cov = contract_checks()
    rc |= c_rc
    coverage |= c_cov

    missing = sorted(REQUIRED_COVERAGE - coverage)
    if missing:
        rc = 1

    return rc, {
        "configs": sorted(config_results),
        "coverage_count": len(coverage),
        "missing_coverage": missing,
        "mutations_caught": sorted(caught),
        "mutations_escaped": sorted(escaped),
    }


def main(argv: list[str] | None = None) -> int:
    _ = argv
    rc, summary = run_all_checks(include_mutations=True)
    for line in summary["configs"]:
        print(line)
    print(f"coverage: {summary['coverage_count']}, missing: {summary['missing_coverage']}")
    print(f"mutations caught: {len(summary['mutations_caught'])}/{len(MUTATIONS)}, escaped: {summary['mutations_escaped']}")
    return rc


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
