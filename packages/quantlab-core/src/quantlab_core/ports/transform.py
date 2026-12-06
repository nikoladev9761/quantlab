"""Weight-equivalent transform protocol (§3.2)."""

from __future__ import annotations

from typing import Any, Protocol, runtime_checkable

from quantlab_core.ir.recipe import TransformSpec
from quantlab_core.ir.topology import ModelTopology


@runtime_checkable
class TransformPass(Protocol):
    """Strictly algebraically weight-foldable transform requiring zero custom kernels."""

    kind: str

    def is_supported(self, topo: ModelTopology, codec_id: str) -> bool: ...

    def fold_layer(
        self,
        layer_idx: int,
        layer_tensors: dict[str, Any],
        diag_hessian: dict[str, Any],
        spec: TransformSpec,
    ) -> tuple[dict[str, Any], dict[str, Any]]: ...
