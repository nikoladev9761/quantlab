"""Deterministic split-v1 qualification/scoring partition & within-stratum futility blocks."""

from __future__ import annotations

import hashlib
from collections.abc import Sequence
from dataclasses import dataclass
from typing import TypeVar

from quantlab_core.gate_kernel.constants import GATE_CONSTANTS

T = TypeVar("T")


def _stable_unit_float(seed: int, task_id: str, stratum: str, doc_id: int) -> float:
    raw = f"{seed}:{task_id}:{stratum}:{doc_id}".encode()
    digest = hashlib.sha256(raw).digest()
    val = int.from_bytes(digest[:8], "big")
    return val / float(1 << 64)


def _stratum_offset(seed: int, task_id: str, stratum: str) -> int:
    raw = f"{seed}:offset:{task_id}:{stratum}".encode()
    digest = hashlib.sha256(raw).digest()
    return int.from_bytes(digest[:4], "big") % 20


def assign_futility_block(slot_20: int) -> int:
    """Map a 0..19 slot into block index 0..3 for (15%, 35%, 65%, 100%)."""
    if slot_20 < 3:
        return 0
    if slot_20 < 7:
        return 1
    if slot_20 < 13:
        return 2
    return 3


@dataclass(frozen=True)
class PartitionedOutcomes:
    """Qualification and cumulative-block-ordered scoring outcomes for one task or topic."""

    qual_indices: tuple[int, ...]
    scoring_indices_by_block: tuple[tuple[int, ...], tuple[int, ...], tuple[int, ...], tuple[int, ...]]

    @property
    def all_scoring_indices(self) -> tuple[int, ...]:
        return (
            self.scoring_indices_by_block[0]
            + self.scoring_indices_by_block[1]
            + self.scoring_indices_by_block[2]
            + self.scoring_indices_by_block[3]
        )


def partition_task_outcomes[T](
    items: Sequence[T],
    *,
    task_id: str,
    get_doc_id: object | None = None,
    get_stratum: object | None = None,
    seed: int | None = None,
    qualification_fraction: float | None = None,
) -> PartitionedOutcomes:
    """Deterministically partition items into 20% qualification and 80% scoring blocks.

    Within each (task_id, stratum), items are ordered by sha256(seed, task_id, stratum, doc_id).
    Exactly floor/round 20% of items (or >=1 when n >= 5) form the qualification split;
    remaining scoring items are assigned round-robin across 20 slots -> 4 blocks (15/35/65/100%).
    """
    split_seed = GATE_CONSTANTS["split_seed"] if seed is None else seed
    q_frac = (
        float(GATE_CONSTANTS["qualification_fraction"])
        if qualification_fraction is None
        else qualification_fraction
    )

    by_stratum: dict[str, list[tuple[float, int, int]]] = {}
    for idx, item in enumerate(items):
        doc_id = get_doc_id(item) if callable(get_doc_id) else getattr(item, "doc_id", idx)
        stratum = get_stratum(item) if callable(get_stratum) else getattr(item, "stratum", "default")
        u = _stable_unit_float(split_seed, task_id, str(stratum), int(doc_id))
        by_stratum.setdefault(str(stratum), []).append((u, int(doc_id), idx))

    qual_indices: list[int] = []
    blocks: list[list[int]] = [[], [], [], []]

    for stratum in sorted(by_stratum.keys()):
        entries = sorted(by_stratum[stratum], key=lambda x: (x[0], x[1]))
        n = len(entries)
        n_qual = round(n * q_frac) if n >= 2 else 0
        if n >= 5 and n_qual == 0:
            n_qual = 1
        qual_part = entries[:n_qual]
        score_part = entries[n_qual:]
        qual_indices.extend(e[2] for e in qual_part)

        offset = _stratum_offset(split_seed, task_id, stratum)
        for pos, entry in enumerate(score_part):
            block_idx = assign_futility_block((pos + offset) % 20)
            blocks[block_idx].append(entry[2])

    return PartitionedOutcomes(
        qual_indices=tuple(qual_indices),
        scoring_indices_by_block=(
            tuple(blocks[0]),
            tuple(blocks[1]),
            tuple(blocks[2]),
            tuple(blocks[3]),
        ),
    )


def scoring_doc_ids_for_task(
    task_id: str,
    doc_entries: Sequence[tuple[int, str]],
    *,
    seed: int | None = None,
    qualification_fraction: float | None = None,
) -> list[int]:
    """Return all scoring-split doc_ids ordered by futility block (0 -> 1 -> 2 -> 3)."""
    part = partition_task_outcomes(
        doc_entries,
        task_id=task_id,
        get_doc_id=lambda x: x[0],
        get_stratum=lambda x: x[1],
        seed=seed,
        qualification_fraction=qualification_fraction,
    )
    return [doc_entries[i][0] for i in part.all_scoring_indices]
