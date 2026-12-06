#!/usr/bin/env python3
"""Exhaustive BFS verifier for 2-phase Idempotency-Key & STATE_MACHINE_VERSION rollout drain (§9.1)."""

from __future__ import annotations

import sys
from collections import deque
from dataclasses import dataclass, field, replace
from typing import Any

from quantlab_core.control_kernel import (
    IdemRecord,
    RolloutState,
    abort_idempotent_op,
    begin_idempotent_op,
    commit_idempotent_op,
    complete_active_rollout_job,
    dispatch_under_rollout,
    promote_sm_version,
)

MUTATIONS: tuple[str, ...] = (
    "ALLOW_DUPLICATE_RESOURCE",
    "IGNORE_PAYLOAD_MISMATCH",
    "ALLOW_DISPATCH_DURING_DRAIN",
    "MIXED_SM_VERSION_ACTIVE",
    "SKIP_PREPARING_LOCK",
    "LEAK_CROSS_OWNER_REPLAY",
)


@dataclass(frozen=True)
class IRState:
    slot_a: IdemRecord = field(default_factory=IdemRecord)
    rollout: RolloutState = field(default_factory=RolloutState)
    created_resources: tuple[str, ...] = ()
    in_flight: int = 0
    dispatched_during_drain: bool = False
    cross_owner_leaked: bool = False
    conflict_accepted: bool = False

    @property
    def drain_mode(self) -> bool:
        return self.rollout.drain_mode

    @property
    def sm_version(self) -> int:
        return self.rollout.sm_version

    @property
    def active_job_versions(self) -> tuple[int, ...]:
        return self.rollout.active_job_versions


class _IdemRolloutExplorer:
    def __init__(self, mut: str = "") -> None:
        self.mut = mut

    def _begin(self, slot: IdemRecord, owner: str, phash: str) -> tuple[IdemRecord, str]:
        if slot.state == "NONE" and self.mut == "SKIP_PREPARING_LOCK":
            return slot, "PROCEED"
        if slot.state != "NONE" and slot.owner != owner and self.mut == "LEAK_CROSS_OWNER_REPLAY":
            return slot, "REPLAY"
        if slot.state != "NONE" and slot.owner == owner and slot.payload_hash != phash and self.mut == "IGNORE_PAYLOAD_MISMATCH":
            return slot, "PROCEED" if slot.state == "COMPLETE" else "REJECT_409"
        if slot.state == "COMPLETE" and slot.owner == owner and slot.payload_hash == phash and self.mut == "ALLOW_DUPLICATE_RESOURCE":
            return slot, "PROCEED"

        dec = begin_idempotent_op(slot, owner=owner, payload_hash=phash, now_s=100.0, ttl_s=1000.0)
        return dec.next_record, dec.action

    def events(self, s: IRState):
        # 1. Owner A idempotent 2-phase upload/job create on key1
        for phash in ("h1", "h2"):
            ns, action = self._begin(s.slot_a, "owner_A", phash)
            if action == "PROCEED":
                conflict = s.slot_a.state == "COMPLETE" and s.slot_a.payload_hash != phash
                next_flight = (
                    s.in_flight + 1
                    if (self.mut == "SKIP_PREPARING_LOCK" and s.slot_a.state == "NONE" and s.in_flight < 2)
                    else s.in_flight
                )
                if self.mut == "SKIP_PREPARING_LOCK" and s.slot_a.state == "NONE" and s.in_flight >= 2:
                    continue
                yield (
                    f"begin_a_{phash}",
                    replace(
                        s,
                        slot_a=ns,
                        in_flight=next_flight,
                        conflict_accepted=s.conflict_accepted or conflict,
                    ),
                    phash == "h1" and s.slot_a.state == "NONE",
                )
            elif action == "REPLAY" and s.slot_a.payload_hash != phash:
                yield f"bad_replay_{phash}", replace(s, conflict_accepted=True), False

        if s.slot_a.state == "PREPARING":
            rid = f"res_{len(s.created_resources) + 1}"
            comp = commit_idempotent_op(s.slot_a, resource_id=rid, response_status=201)
            yield (
                "complete_a",
                replace(s, slot_a=comp, created_resources=s.created_resources + (rid,)),
                True,
            )
            aborted = abort_idempotent_op(s.slot_a)
            yield "abort_a", replace(s, slot_a=aborted or IdemRecord()), False
        elif self.mut == "SKIP_PREPARING_LOCK" and s.in_flight > 0:
            rid = f"res_{len(s.created_resources) + 1}"
            comp = IdemRecord(state="COMPLETE", owner="owner_A", payload_hash="h1", resource_id=rid, expires_at=1100.0)
            yield (
                "complete_unlocked_a",
                replace(
                    s,
                    slot_a=comp,
                    in_flight=s.in_flight - 1,
                    created_resources=s.created_resources + (rid,),
                ),
                True,
            )

        if self.mut == "ALLOW_DUPLICATE_RESOURCE" and s.slot_a.state == "COMPLETE":
            rid = f"res_{len(s.created_resources) + 1}"
            yield (
                "dup_create_a",
                replace(s, created_resources=s.created_resources + (rid,)),
                False,
            )

        # Cross-owner attempt on Owner A's slot
        if s.slot_a.state == "COMPLETE":
            _ns, act_b = self._begin(s.slot_a, "owner_B", s.slot_a.payload_hash)
            if act_b == "REPLAY":
                yield "cross_owner_replay", replace(s, cross_owner_leaked=True), False

        # 2. STATE_MACHINE_VERSION drain-and-verify deployment guard via idempotency_kernel
        if len(s.active_job_versions) < 2:
            if s.drain_mode and self.mut == "ALLOW_DISPATCH_DURING_DRAIN":
                yield (
                    "dispatch_job",
                    replace(
                        s,
                        rollout=replace(
                            s.rollout,
                            active_job_versions=s.rollout.active_job_versions + (s.sm_version,),
                        ),
                        dispatched_during_drain=True,
                    ),
                    False,
                )
            else:
                rdec = dispatch_under_rollout(s.rollout)
                if rdec.allowed:
                    yield "dispatch_job", replace(s, rollout=rdec.next_state), False

        if s.active_job_versions:
            yield (
                "finish_job",
                replace(s, rollout=complete_active_rollout_job(s.rollout)),
                True,
            )

        if not s.drain_mode and s.sm_version == 1:
            yield "enable_drain", replace(s, rollout=replace(s.rollout, drain_mode=True)), True
        elif s.drain_mode and s.sm_version == 1:
            if self.mut == "MIXED_SM_VERSION_ACTIVE" and s.active_job_versions:
                yield (
                    "promote_sm_v2",
                    replace(
                        s,
                        rollout=RolloutState(
                            sm_version=2,
                            drain_mode=False,
                            active_job_versions=s.active_job_versions,
                        ),
                    ),
                    True,
                )
            else:
                pdec = promote_sm_version(s.rollout, 2)
                if pdec.allowed:
                    yield "promote_sm_v2", replace(s, rollout=pdec.next_state), True

    def check(self, s: IRState) -> list[str]:
        errs: list[str] = []
        if len(s.created_resources) > 1 and s.slot_a.state == "COMPLETE":
            errs.append("duplicate resource created under same Idempotency-Key")
        if s.conflict_accepted:
            errs.append("payload mismatch accepted for existing Idempotency-Key")
        if s.cross_owner_leaked:
            errs.append("cross-owner idempotency replay leaked resource")
        if s.dispatched_during_drain:
            errs.append("dispatched new job while drain_mode=True")
        if len(set(s.active_job_versions)) > 1:
            errs.append(f"mixed STATE_MACHINE_VERSION active simultaneously: {s.active_job_versions}")
        return errs

    def explore(self) -> tuple[int, str]:
        init = IRState()
        seen = {init}
        q = deque([init])
        rev: dict[IRState, list[IRState]] = {}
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
            if s.sm_version == 2 and not s.drain_mode and not s.active_job_versions and s.slot_a.state == "COMPLETE"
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
    rc, msg = _IdemRolloutExplorer().explore()
    caught: list[str] = []
    escaped: list[str] = []
    if include_mutations:
        for mut in MUTATIONS:
            m_rc, _ = _IdemRolloutExplorer(mut=mut).explore()
            if m_rc != 0:
                caught.append(mut)
            else:
                escaped.append(mut)
                rc = 1
    return rc, {
        "base": msg,
        "mutations_caught": caught,
        "mutations_escaped": escaped,
    }


def main(argv: list[str] | None = None) -> int:
    _ = argv
    rc, summary = run_all_checks(include_mutations=True)
    print(f"idempotency_rollout_model: {summary['base']}")
    print(f"mutations caught: {len(summary['mutations_caught'])}/{len(MUTATIONS)}, escaped: {summary['mutations_escaped']}")
    return rc


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
