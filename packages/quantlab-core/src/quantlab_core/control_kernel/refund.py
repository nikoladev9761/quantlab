"""Pure refund classification kernel matching architecture/reconciler_model.py (§7)."""

from __future__ import annotations

from typing import Literal

from quantlab_core.control_kernel.manifest import REFUNDED_CODES


def outcome_code(code: str) -> str:
    """Normalize terminal code by stripping optional 'FAILED ' prefix."""
    return code.removeprefix("FAILED ")


def is_steerable(
    *,
    has_result: bool,
    stop_reason: str | None,
    worker_controlled: bool,
    rule: str,
) -> bool:
    """Return True when the worker could have influenced the terminal outcome."""
    if has_result:
        return True
    if rule == "F3":
        return worker_controlled
    return rule == "C3" and stop_reason == "stalled"


def compute_refund_class(
    *,
    code: str,
    rule: str,
    worker_seen: bool,
    stop_reason: str | None,
    has_result: bool,
    worker_controlled: bool,
) -> Literal["FULL", "CAPPED", "NONE"]:
    """Compute cumulative-worker_seen refund class: FULL, CAPPED, or NONE."""
    if code in ("PARTIAL", "EXAM_COMPLETE") or outcome_code(code) not in REFUNDED_CODES:
        return "NONE"
    if worker_seen or is_steerable(
        has_result=has_result,
        stop_reason=stop_reason,
        worker_controlled=worker_controlled,
        rule=rule,
    ):
        return "CAPPED"
    full_rules = ("revert", "B3", "F2", "F3", "G2")
    if rule in full_rules or (rule == "C3" and stop_reason in ("stalled", "budget", "capacity")):
        return "FULL"
    return "CAPPED" if rule in ("A1", "F3") else "NONE"
