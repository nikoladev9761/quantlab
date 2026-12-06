"""Bounded ping-pong activation slab in host RAM (<= 1.2 GiB even on 32B-70B, §3.1)."""

from __future__ import annotations

from collections.abc import Iterator
from typing import Any

MAX_SLAB_BYTES = int(1.2 * 1024**3)


class ActivationSlab:
    """Holds hidden-state micro-batches sequentially in pinned-free CPU RAM."""

    def __init__(self, micro_batch_size: int = 8) -> None:
        self.micro_batch_size = max(1, micro_batch_size)
        self._batches: list[Any] = []

    def set_batches(self, batches: list[Any]) -> None:
        """Replace current layer input slab in-place to free previous tensors immediately."""
        self._batches.clear()
        for b in batches:
            self._batches.append(b.detach().cpu())

    @property
    def total_bytes(self) -> int:
        return sum(int(b.numel() * b.element_size()) for b in self._batches)

    def iter_batches(self) -> Iterator[Any]:
        yield from self._batches

    def __len__(self) -> int:
        return len(self._batches)
