"""Pure functional 2-phase Idempotency-Key & STATE_MACHINE_VERSION rollout kernel (§7, §9.1)."""

from __future__ import annotations

from dataclasses import dataclass, replace
from typing import Literal

IdemPhase = Literal["NONE", "PREPARING", "COMPLETE"]


@dataclass(frozen=True, slots=True)
class IdemRecord:
    """Pure functional state of a single Idempotency-Key slot."""

    state: IdemPhase = "NONE"
    owner: str = ""
    payload_hash: str = ""
    resource_id: str = ""
    expires_at: float = 0.0
    response_status: int = 201


@dataclass(frozen=True, slots=True)
class IdemDecision:
    """Outcome of Phase 1 begin_idempotent_op() transition."""

    action: Literal["PROCEED", "REPLAY", "REJECT_403", "REJECT_409"]
    next_record: IdemRecord
    error_code: str = ""
    detail: str = ""


def begin_idempotent_op(
    existing: IdemRecord | None,
    *,
    owner: str,
    payload_hash: str,
    now_s: float,
    ttl_s: float = 86400.0,
) -> IdemDecision:
    """Atomically evaluate or reserve a 2-phase Idempotency-Key slot (NONE -> PREPARING)."""
    fresh = IdemRecord(
        state="PREPARING",
        owner=owner,
        payload_hash=payload_hash,
        resource_id="",
        expires_at=now_s + ttl_s,
    )
    if existing is None or existing.state == "NONE" or (existing.expires_at > 0.0 and existing.expires_at <= now_s):
        return IdemDecision(action="PROCEED", next_record=fresh)

    if existing.owner != owner:
        return IdemDecision(
            action="REJECT_403",
            next_record=existing,
            error_code="forbidden_idempotency_key",
            detail="Idempotency-Key belongs to another owner",
        )

    if existing.payload_hash != payload_hash:
        return IdemDecision(
            action="REJECT_409",
            next_record=existing,
            error_code="idempotency_payload_mismatch",
            detail="Idempotency-Key reused with different request payload",
        )

    if existing.state == "PREPARING":
        return IdemDecision(
            action="REJECT_409",
            next_record=existing,
            error_code="idempotency_in_progress",
            detail="Idempotent request is currently in progress",
        )

    return IdemDecision(action="REPLAY", next_record=existing)


def commit_idempotent_op(
    existing: IdemRecord,
    *,
    resource_id: str,
    response_status: int = 201,
) -> IdemRecord:
    """Finalize Phase 2 idempotency reservation (PREPARING -> COMPLETE)."""
    if existing.state != "PREPARING":
        raise ValueError(f"Cannot commit idempotency record in state {existing.state!r}")
    return replace(
        existing,
        state="COMPLETE",
        resource_id=resource_id,
        response_status=response_status,
    )


def abort_idempotent_op(existing: IdemRecord | None) -> IdemRecord | None:
    """Release an in-flight PREPARING reservation without disturbing COMPLETE records."""
    if existing is None or existing.state == "PREPARING":
        return None
    return existing


@dataclass(frozen=True, slots=True)
class RolloutState:
    """Pure functional STATE_MACHINE_VERSION & drain-and-verify deployment state."""

    sm_version: int = 1
    drain_mode: bool = False
    active_job_versions: tuple[int, ...] = ()


@dataclass(frozen=True, slots=True)
class RolloutDecision:
    """Result of evaluating dispatch or rollout promotion against STATE_MACHINE_VERSION rules."""

    allowed: bool
    next_state: RolloutState
    reason: str = ""


def can_dispatch_under_rollout(state: RolloutState) -> bool:
    """Disallow dispatching new executions while drain_mode is active."""
    return not state.drain_mode


def dispatch_under_rollout(state: RolloutState) -> RolloutDecision:
    """Record a newly dispatched job under the active sm_version iff drain_mode is False."""
    if not can_dispatch_under_rollout(state):
        return RolloutDecision(
            allowed=False,
            next_state=state,
            reason="dispatch_blocked_during_drain",
        )
    nxt = replace(
        state,
        active_job_versions=state.active_job_versions + (state.sm_version,),
    )
    return RolloutDecision(allowed=True, next_state=nxt)


def complete_active_rollout_job(state: RolloutState, version: int | None = None) -> RolloutState:
    """Remove one completed active job execution from the rollout tracker."""
    if not state.active_job_versions:
        return state
    if version is None:
        return replace(state, active_job_versions=state.active_job_versions[1:])
    items = list(state.active_job_versions)
    try:
        items.remove(version)
    except ValueError:
        return state
    return replace(state, active_job_versions=tuple(items))


def promote_sm_version(state: RolloutState, target_version: int) -> RolloutDecision:
    """Promote STATE_MACHINE_VERSION strictly after draining all active prior-version jobs."""
    if not state.drain_mode:
        return RolloutDecision(
            allowed=False,
            next_state=state,
            reason="drain_mode_required_before_promotion",
        )
    if state.active_job_versions:
        return RolloutDecision(
            allowed=False,
            next_state=state,
            reason="active_jobs_not_drained",
        )
    if target_version <= state.sm_version:
        return RolloutDecision(
            allowed=False,
            next_state=state,
            reason="non_monotonic_sm_version",
        )
    nxt = RolloutState(sm_version=target_version, drain_mode=False, active_job_versions=())
    return RolloutDecision(allowed=True, next_state=nxt)


def check_sm_version_write_allowed(record_sm_version: int, min_supported_version: int) -> bool:
    """Reject stale state-machine writes below min_supported_version."""
    return int(record_sm_version) >= int(min_supported_version)
