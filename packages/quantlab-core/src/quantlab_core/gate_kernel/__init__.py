"""Statistically verified GateKernel exports."""

from quantlab_core.gate_kernel.alpha_ledger import WeightedAlphaLedger
from quantlab_core.gate_kernel.bootstrap import paired_stratified_bootstrap
from quantlab_core.gate_kernel.constants import GATE_CONSTANTS
from quantlab_core.gate_kernel.decision import evaluate_gate, verify_publish_allowed
from quantlab_core.gate_kernel.futility import (
    check_block_futility,
    empirical_bernstein_upper_bound,
)
from quantlab_core.gate_kernel.split import (
    PartitionedOutcomes,
    assign_futility_block,
    partition_task_outcomes,
    scoring_doc_ids_for_task,
)
from quantlab_core.gate_kernel.topic_slices import (
    CANONICAL_MMLU_TASKS,
    TOPIC_TASK_PREFIXES,
    auto_enables_extended,
    collect_topic_items,
    required_tasks_for_topics,
)

__all__ = [
    "CANONICAL_MMLU_TASKS",
    "GATE_CONSTANTS",
    "TOPIC_TASK_PREFIXES",
    "PartitionedOutcomes",
    "WeightedAlphaLedger",
    "assign_futility_block",
    "auto_enables_extended",
    "check_block_futility",
    "collect_topic_items",
    "empirical_bernstein_upper_bound",
    "evaluate_gate",
    "paired_stratified_bootstrap",
    "partition_task_outcomes",
    "required_tasks_for_topics",
    "scoring_doc_ids_for_task",
    "verify_publish_allowed",
]
