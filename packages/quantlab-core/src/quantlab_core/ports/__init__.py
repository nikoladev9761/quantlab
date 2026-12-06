"""Hexagonal port protocols and candidate handles."""

from quantlab_core.ports.codec import (
    DigestVerifiedRecipeHandle,
    LayerWeightBatch,
    QuantCodec,
    RawCandidateHandle,
    SharedModelAssets,
    ShmBufferHandle,
    StageContext,
)
from quantlab_core.ports.eval_port import EvalPort
from quantlab_core.ports.solver import (
    OptimizationSolver,
    StrategyContext,
    TrackPlan,
    redact_candidate_view,
)
from quantlab_core.ports.store import ArtifactStore
from quantlab_core.ports.transform import TransformPass

__all__ = [
    "ArtifactStore",
    "DigestVerifiedRecipeHandle",
    "EvalPort",
    "LayerWeightBatch",
    "OptimizationSolver",
    "QuantCodec",
    "RawCandidateHandle",
    "SharedModelAssets",
    "ShmBufferHandle",
    "StageContext",
    "StrategyContext",
    "TrackPlan",
    "TransformPass",
    "redact_candidate_view",
]
