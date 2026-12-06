"""In-RAM whole-task BaselineCache (0 B SSD writes in SSD_ENDURANCE, §5.1)."""

from __future__ import annotations

from collections.abc import Sequence

from quantlab_core.gate_kernel.constants import GATE_CONSTANTS
from quantlab_core.ir.report import PerItemOutcome


class BaselineCache:
    """Whole-task in-memory cache keyed by (model_fingerprint, numerics_key, task_id, split_id)."""

    def __init__(self) -> None:
        self._store: dict[tuple[str, str, str, str], tuple[PerItemOutcome, ...]] = {}

    def make_key(
        self,
        model_fingerprint: str,
        numerics_key: str,
        task_id: str,
        split_id: str | None = None,
    ) -> tuple[str, str, str, str]:
        sid = split_id or str(GATE_CONSTANTS["split_id"])
        return (model_fingerprint, numerics_key, task_id, sid)

    def get(
        self,
        model_fingerprint: str,
        numerics_key: str,
        task_id: str,
        split_id: str | None = None,
    ) -> list[PerItemOutcome] | None:
        key = self.make_key(model_fingerprint, numerics_key, task_id, split_id)
        val = self._store.get(key)
        return list(val) if val is not None else None

    def put(
        self,
        model_fingerprint: str,
        numerics_key: str,
        task_id: str,
        items: Sequence[PerItemOutcome],
        *,
        is_whole_task: bool = True,
        split_id: str | None = None,
    ) -> str | None:
        """Store whole-task outcomes in RAM; partial subsets never populate BaselineCache (§5.1)."""
        if not is_whole_task:
            return None
        key = self.make_key(model_fingerprint, numerics_key, task_id, split_id)
        self._store[key] = tuple(items)
        return ":".join(key)

    def clear(self) -> None:
        self._store.clear()
