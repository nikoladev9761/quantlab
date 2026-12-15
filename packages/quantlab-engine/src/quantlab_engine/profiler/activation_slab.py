"""Bounded ping-pong activation slab in host RAM (<= 1.2 GiB even on 32B-70B, §3.1)."""

from __future__ import annotations

from collections.abc import Iterator
from typing import Any

MAX_SLAB_BYTES = int(1.2 * 1024**3)
MAX_SLAB_MICRO_BATCH_SEQS = 64


def compute_max_slab_sequences(
    seq_len: int,
    hidden_size: int,
    *,
    elem_bytes: int = 2,
    max_bytes: int = MAX_SLAB_BYTES,
    max_cap: int = MAX_SLAB_MICRO_BATCH_SEQS,
) -> int:
    """Compute max sequences per ping-pong slab chunk staying strictly <= max_bytes (cap 64)."""
    bytes_per_seq = max(1, int(seq_len) * int(hidden_size) * max(1, int(elem_bytes)))
    # Reserve 2x headroom so input + transient output micro-batch stay strictly <= max_bytes
    # even during ping-pong replacement on 32B-70B models.
    fit = max(1, int(max_bytes) // (2 * bytes_per_seq))
    return max(1, min(int(max_cap), fit))


class ActivationSlab:
    """Holds hidden-state micro-batches sequentially in pinned-free CPU RAM (<= 1.2 GiB cap)."""

    def __init__(self, micro_batch_size: int = 8, *, max_bytes: int = MAX_SLAB_BYTES) -> None:
        self.micro_batch_size = max(1, micro_batch_size)
        self.max_bytes = max(1, int(max_bytes))
        self._batches: list[Any] = []
        self._total_bytes: int = 0

    @staticmethod
    def _tensor_bytes(t: Any) -> int:
        return int(t.numel() * t.element_size())

    def set_batches(self, batches: list[Any]) -> None:
        """Replace current layer input slab in-place, enforcing the 1.2 GiB RAM cap."""
        self._batches.clear()
        self._total_bytes = 0
        for b in batches:
            cpu_b = b.detach().cpu()
            nbytes = self._tensor_bytes(cpu_b)
            if self._total_bytes + nbytes > self.max_bytes:
                self._batches.clear()
                self._total_bytes = 0
                raise MemoryError(
                    f"ActivationSlab cap exceeded: {self._total_bytes + nbytes} > {self.max_bytes} bytes"
                )
            self._batches.append(cpu_b)
            self._total_bytes += nbytes

    def replace_batch(self, index: int, batch: Any) -> None:
        """In-place ping-pong slot update so old input tensor frees immediately before next slot."""
        cpu_b = batch.detach().cpu()
        old_bytes = self._tensor_bytes(self._batches[index])
        new_bytes = self._tensor_bytes(cpu_b)
        projected = self._total_bytes - old_bytes + new_bytes
        if projected > self.max_bytes:
            raise MemoryError(
                f"ActivationSlab cap exceeded on replace_batch({index}): "
                f"{projected} > {self.max_bytes} bytes"
            )
        self._batches[index] = cpu_b
        self._total_bytes = projected

    def clear(self) -> None:
        self._batches.clear()
        self._total_bytes = 0

    @property
    def total_bytes(self) -> int:
        return self._total_bytes

    def get_batch(self, index: int) -> Any:
        return self._batches[index]

    def iter_batches(self) -> Iterator[Any]:
        yield from self._batches

    def __len__(self) -> int:
        return len(self._batches)
