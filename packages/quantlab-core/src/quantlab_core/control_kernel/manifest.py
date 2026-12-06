"""Pure manifest derivation and reconciler protocol constants (§7)."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

FORMATS_DEFAULT: tuple[str, ...] = ("gguf", "awq")

API_RETRY_CODES: frozenset[str] = frozenset({"1", "50001", "50002", "50003", "50004", "50006"})
LIVE_BATCH_STATES: frozenset[str] = frozenset({"Q", "A", "R", "CIP"})
GONE_BATCH_STATES: frozenset[str] = frozenset({"SUCC", "FAIL", "CXL"})

STOP_OUTCOME: dict[str, str] = {
    "user": "CANCELLED",
    "stalled": "E_STALLED",
    "timeout": "E_TIMEOUT",
    "budget": "E_BUDGET",
    "capacity": "E_CAPACITY",
    "abuse": "E_ABUSE",
}

REFUNDED_CODES: frozenset[str] = frozenset(
    {
        "E_STALLED",
        "E_BATCH_LOST",
        "E_SUBMIT",
        "E_DRIVER",
        "E_VERDICT_CHANGED",
        "E_CONFIG",
        "E_TRACK_ERROR",
        "E_WORKER_CRASH",
        "E_CAPACITY",
        "E_BUDGET",
    }
)

EXIT_CODES: frozenset[str] = frozenset(
    {
        "E_DRIVER",
        "E_VERDICT_CHANGED",
        "E_CONFIG",
        "E_SOURCE_GONE",
    }
)


def derive_manifest_status(
    artifacts: Sequence[Any],
    outcomes: Sequence[tuple[str, str]],
    *,
    formats: Sequence[str] = FORMATS_DEFAULT,
    dev: bool = False,
    job_kind: str = "optimize",
    exam_record_valid: bool = False,
) -> str:
    """Derive terminal manifest status authoritatively on the server; never trust worker status."""
    if job_kind == "exam_only":
        if exam_record_valid and not artifacts and not outcomes:
            return "EXAM_COMPLETE"
        return "FAILED E_WORKER_CRASH"

    try:
        pairs = tuple(sorted((str(fmt), str(out)) for fmt, out in outcomes))
        expected_formats = tuple(sorted(str(f) for f in formats))
        if tuple(f for f, _ in pairs) != expected_formats:
            return "FAILED E_WORKER_CRASH"
        if dev:
            if artifacts or any(v not in ("DEV_COMPLETE", "ERROR") for _, v in pairs):
                return "FAILED E_WORKER_CRASH"
            return "FAILED E_TRACK_ERROR" if any(v == "ERROR" for _, v in pairs) else "DEV_COMPLETE"
        shipped = {a.aid if hasattr(a, "aid") else str(a) for a in artifacts}
        for fmt, outcome in pairs:
            if outcome not in ("SHIPPED", "NO_PASS", "ERROR", "BUDGET_EXHAUSTED"):
                return "FAILED E_WORKER_CRASH"
            if (outcome == "SHIPPED") != (fmt in shipped):
                return "FAILED E_WORKER_CRASH"
    except (TypeError, ValueError):
        return "FAILED E_WORKER_CRASH"

    values = [v for _, v in pairs]
    if all(v == "SHIPPED" for v in values):
        return "SUCCEEDED"
    if not shipped and all(v == "NO_PASS" for v in values):
        return "NO_PASS"
    if not shipped and "ERROR" in values:
        return "FAILED E_TRACK_ERROR"
    if not shipped and "BUDGET_EXHAUSTED" in values:
        return "FAILED E_TIMEOUT"
    return "PARTIAL"
