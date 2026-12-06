"""M5 formal verification suite tests importing production quantlab_core kernels (§9.1)."""

from __future__ import annotations

from tests.model import (
    idempotency_rollout_model,
    pipeline_model,
    quota_contention_model,
    reconciler_model_v2,
)


def test_reconciler_model_v2_exhaustive_and_all_28_mutations() -> None:
    rc, summary = reconciler_model_v2.run_all_checks(include_mutations=True)
    assert rc == 0, f"reconciler_model_v2 failed: {summary}"
    assert summary["missing_coverage"] == []
    assert summary["mutations_escaped"] == []
    assert len(summary["mutations_caught"]) == len(reconciler_model_v2.MUTATIONS) == 28


def test_quota_contention_model_exhaustive_and_all_mutations() -> None:
    rc, summary = quota_contention_model.run_all_checks(include_mutations=True)
    assert rc == 0, f"quota_contention_model failed: {summary}"
    assert summary["mutations_escaped"] == []
    assert len(summary["mutations_caught"]) == len(quota_contention_model.MUTATIONS) == 6


def test_idempotency_rollout_model_exhaustive_and_all_mutations() -> None:
    rc, summary = idempotency_rollout_model.run_all_checks(include_mutations=True)
    assert rc == 0, f"idempotency_rollout_model failed: {summary}"
    assert summary["mutations_escaped"] == []
    assert len(summary["mutations_caught"]) == len(idempotency_rollout_model.MUTATIONS) == 6


def test_pipeline_model_still_passes_all_mutations() -> None:
    assert pipeline_model.main() == 0
