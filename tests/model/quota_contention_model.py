#!/usr/bin/env python3
"""Exhaustive BFS verifier for 2 concurrent jobs racing quota & counter_repair (§9.1).

Imports production `quantlab_core.control_kernel` quota primitives directly and injects
faults exclusively via external MutationHook wrappers.
"""

from __future__ import annotations

import sys
from collections import deque
from dataclasses import dataclass, replace
from typing import Any

from quantlab_core.control_kernel import (
    JobState,
    QuotaPoolState,
    release_quota,
    repair_quota_counters,
    try_reserve_dispatch,
    try_reserve_phase1_delta,
)

MUTATIONS: tuple[str, ...] = (
    "NO_BUDGET_CHECK",
    "NO_GPU_CAP_CHECK",
    "PHASE1_FORGETS_DELTA",
    "DOUBLE_RELEASE_ON_REVERT",
    "REPAIR_ZEROES_LIVE_JOB",
    "STALE_CAS_OVERWRITE",
)

SPOT_USD = 1
STD_USD = 3


@dataclass(frozen=True)
class QState:
    pool: QuotaPoolState
    j0: JobState
    j1: JobState
    drifted: bool = False


def _job_at(s: QState, idx: int) -> JobState:
    return s.j0 if idx == 0 else s.j1


def _with_job(s: QState, idx: int, j: JobState) -> QState:
    return replace(s, j0=j) if idx == 0 else replace(s, j1=j)


class _QuotaExplorer:
    def __init__(self, mut: str = "") -> None:
        self.mut = mut

    def _reserve_dispatch(self, pool: QuotaPoolState, usd: int) -> QuotaPoolState | None:
        if self.mut == "NO_BUDGET_CHECK":
            if pool.g_active + 1 > pool.max_concurrent_gpu_jobs:
                return None
            return replace(pool, g_active=pool.g_active + 1, g_usd=pool.g_usd + usd)
        if self.mut == "NO_GPU_CAP_CHECK":
            if pool.g_usd + usd > pool.b_auth_usd:
                return None
            return replace(pool, g_active=pool.g_active + 1, g_usd=pool.g_usd + usd)
        return try_reserve_dispatch(pool, usd)

    def _reserve_phase1(self, pool: QuotaPoolState, delta: int) -> QuotaPoolState | None:
        if self.mut == "PHASE1_FORGETS_DELTA":
            return pool
        return try_reserve_phase1_delta(pool, delta)

    def _release(self, pool: QuotaPoolState, active: bool, usd: int) -> QuotaPoolState:
        p = release_quota(pool, active=active, usd=usd)
        if self.mut == "DOUBLE_RELEASE_ON_REVERT":
            p = release_quota(p, active=active, usd=usd)
        return p

    def _repair(self, s: QState) -> QState:
        if self.mut == "REPAIR_ZEROES_LIVE_JOB":
            return replace(s, pool=replace(s.pool, g_active=0, g_usd=0), drifted=False)
        repaired = repair_quota_counters(s.pool, (s.j0, s.j1))
        return replace(s, pool=repaired, drifted=False)

    def events(self, s: QState):
        for idx in (0, 1):
            j = _job_at(s, idx)
            if j.status == "QUEUED":
                np = self._reserve_dispatch(s.pool, SPOT_USD)
                if np is not None:
                    nj = replace(j, status="DISPATCHED", attempt=j.attempt + 1, acct_active=True, acct_usd=SPOT_USD)
                    yield f"dispatch_{idx}", _with_job(replace(s, pool=np), idx, nj), True
                if self.mut == "STALE_CAS_OVERWRITE":
                    # Bad mutation: stale transaction overwrites concurrent job's reservation
                    nj = replace(j, status="DISPATCHED", attempt=j.attempt + 1, acct_active=True, acct_usd=SPOT_USD)
                    stale_pool = replace(s.pool, g_active=1, g_usd=SPOT_USD)
                    yield f"stale_cas_dispatch_{idx}", _with_job(replace(s, pool=stale_pool), idx, nj), False
            elif j.status == "DISPATCHED":
                # Revert on submit error (bounded: attempt 2 finalizes E_SUBMIT, matching MAX_SUBMIT_ERR=2)
                np = self._release(s.pool, j.acct_active, j.acct_usd)
                if j.attempt < 2:
                    nj = replace(j, status="QUEUED", acct_active=False, acct_usd=0)
                    yield f"revert_{idx}", _with_job(replace(s, pool=np), idx, nj), True
                else:
                    nj = replace(j, status="T", code="E_SUBMIT", acct_active=False, acct_usd=0)
                    yield f"revert_final_{idx}", _with_job(replace(s, pool=np), idx, nj), True

                # Move to RUNNING
                nj_run = replace(j, status="RUNNING")
                yield f"start_{idx}", _with_job(s, idx, nj_run), True
            elif j.status == "RUNNING":
                if j.provisioning == "SPOT":
                    delta = STD_USD - j.acct_usd
                    np = self._reserve_phase1(s.pool, delta)
                    if np is not None:
                        nj = replace(j, provisioning="STANDARD", acct_usd=STD_USD, attempt=j.attempt + 1)
                        yield f"phase1_std_{idx}", _with_job(replace(s, pool=np), idx, nj), False
                # Finalize cleanly
                np = self._release(s.pool, j.acct_active, j.acct_usd)
                nj = replace(j, status="T", code="SUCCEEDED", acct_active=False, acct_usd=0)
                yield f"finalize_{idx}", _with_job(replace(s, pool=np), idx, nj), True

        # Simulated crash-induced counter drift + counter_repair()
        if not s.drifted and (s.pool.g_active > 0 or s.pool.g_usd > 0):
            drifted_pool = replace(s.pool, g_active=s.pool.g_active + 1, g_usd=s.pool.g_usd + 1)
            yield "inject_drift", replace(s, pool=drifted_pool, drifted=True), False
        if s.drifted:
            yield "counter_repair", self._repair(s), True

    def check(self, s: QState) -> list[str]:
        errs: list[str] = []
        p = s.pool
        if p.g_active < 0 or p.g_usd < 0:
            errs.append("negative global counter")
        if not s.drifted:
            if p.g_active > p.max_concurrent_gpu_jobs:
                errs.append(f"g_active exceeded cap: {p.g_active} > {p.max_concurrent_gpu_jobs}")
            if p.g_usd > p.b_auth_usd:
                errs.append(f"g_usd exceeded B_auth: {p.g_usd} > {p.b_auth_usd}")
            exp_active = int(s.j0.acct_active) + int(s.j1.acct_active)
            exp_usd = s.j0.acct_usd + s.j1.acct_usd
            if p.g_active != exp_active or p.g_usd != exp_usd:
                errs.append(f"counter drift without repair: pool=({p.g_active},{p.g_usd}) != jobs=({exp_active},{exp_usd})")
        if (
            s.j0.status == "T"
            and s.j1.status == "T"
            and not s.drifted
            and (p.g_active != 0 or p.g_usd != 0)
        ):
            errs.append("terminal jobs leaked global quota")
        return errs

    def explore(self, max_gpu: int = 2, b_auth: int = 4) -> tuple[int, str]:
        init = QState(
            pool=QuotaPoolState(max_concurrent_gpu_jobs=max_gpu, b_auth_usd=b_auth),
            j0=JobState(status="QUEUED"),
            j1=JobState(status="QUEUED"),
        )
        seen = {init}
        q = deque([init])
        rev: dict[QState, list[QState]] = {}
        violations: list[str] = []

        while q:
            s = q.popleft()
            for _ev, nxt, helpful in self.events(s):
                errs = self.check(nxt)
                if errs:
                    violations.extend(errs)
                    if self.mut:
                        return 1, f"caught {self.mut}: {errs[0]}"
                if helpful:
                    rev.setdefault(nxt, []).append(s)
                if nxt not in seen:
                    seen.add(nxt)
                    q.append(nxt)

        good = {
            s
            for s in seen
            if s.j0.status == "T" and s.j1.status == "T" and not s.drifted and s.pool.g_active == 0 and s.pool.g_usd == 0
        }
        work = deque(good)
        while work:
            n = work.popleft()
            for p in rev.get(n, ()):
                if p not in good:
                    good.add(p)
                    work.append(p)
        stuck = len(seen) - len(good)
        if violations or stuck:
            return 1, f"violations={violations[:3]}, stuck={stuck}"
        return 0, f"states={len(seen)}, violations=0, stuck=0"


def run_all_checks(*, include_mutations: bool = True) -> tuple[int, dict[str, Any]]:
    configs = ((1, 4), (2, 3), (2, 4))
    rc = 0
    msgs: list[str] = []
    for max_gpu, b_auth in configs:
        c_rc, c_msg = _QuotaExplorer().explore(max_gpu=max_gpu, b_auth=b_auth)
        rc |= c_rc
        msgs.append(f"({max_gpu},{b_auth}):{c_msg}")

    caught: list[str] = []
    escaped: list[str] = []
    if include_mutations:
        for mut in MUTATIONS:
            mut_caught = False
            for max_gpu, b_auth in configs:
                m_rc, _m_msg = _QuotaExplorer(mut=mut).explore(max_gpu=max_gpu, b_auth=b_auth)
                if m_rc != 0:
                    mut_caught = True
                    break
            if mut_caught:
                caught.append(mut)
            else:
                escaped.append(mut)
                rc = 1
    return rc, {
        "base": "; ".join(msgs),
        "mutations_caught": caught,
        "mutations_escaped": escaped,
    }


def main(argv: list[str] | None = None) -> int:
    _ = argv
    rc, summary = run_all_checks(include_mutations=True)
    print(f"quota_contention_model: {summary['base']}")
    print(f"mutations caught: {len(summary['mutations_caught'])}/{len(MUTATIONS)}, escaped: {summary['mutations_escaped']}")
    return rc


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
