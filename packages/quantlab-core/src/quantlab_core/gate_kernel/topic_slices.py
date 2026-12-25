"""Option A user TopicId mappings, slice extraction, and +extended rules (§2.2, §5.1)."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import TypeVar

from quantlab_core.ir.exam import TopicId

T = TypeVar("T")

CANONICAL_MMLU_TASKS: tuple[str, ...] = (
    "mmlu_abstract_algebra",
    "mmlu_anatomy",
    "mmlu_astronomy",
    "mmlu_business_ethics",
    "mmlu_clinical_knowledge",
    "mmlu_college_biology",
    "mmlu_college_chemistry",
    "mmlu_college_computer_science",
    "mmlu_college_mathematics",
    "mmlu_college_medicine",
    "mmlu_college_physics",
    "mmlu_computer_security",
    "mmlu_conceptual_physics",
    "mmlu_econometrics",
    "mmlu_electrical_engineering",
    "mmlu_elementary_mathematics",
    "mmlu_formal_logic",
    "mmlu_global_facts",
    "mmlu_high_school_biology",
    "mmlu_high_school_chemistry",
    "mmlu_high_school_computer_science",
    "mmlu_high_school_european_history",
    "mmlu_high_school_geography",
    "mmlu_high_school_government_and_politics",
    "mmlu_high_school_macroeconomics",
    "mmlu_high_school_mathematics",
    "mmlu_high_school_microeconomics",
    "mmlu_high_school_physics",
    "mmlu_high_school_psychology",
    "mmlu_high_school_statistics",
    "mmlu_high_school_us_history",
    "mmlu_high_school_world_history",
    "mmlu_human_aging",
    "mmlu_human_sexuality",
    "mmlu_international_law",
    "mmlu_jurisprudence",
    "mmlu_logical_fallacies",
    "mmlu_machine_learning",
    "mmlu_management",
    "mmlu_marketing",
    "mmlu_medical_genetics",
    "mmlu_miscellaneous",
    "mmlu_moral_disputes",
    "mmlu_moral_scenarios",
    "mmlu_nutrition",
    "mmlu_philosophy",
    "mmlu_prehistory",
    "mmlu_professional_accounting",
    "mmlu_professional_law",
    "mmlu_professional_medicine",
    "mmlu_professional_psychology",
    "mmlu_public_relations",
    "mmlu_security_studies",
    "mmlu_sociology",
    "mmlu_us_foreign_policy",
    "mmlu_virology",
    "mmlu_world_religions",
)

TOPIC_TASK_PREFIXES: dict[TopicId, tuple[str, ...]] = {
    "math_logic": (
        "gsm8k",
        "mmlu_abstract_algebra",
        "mmlu_college_mathematics",
        "mmlu_elementary_mathematics",
        "mmlu_high_school_mathematics",
        "mmlu_high_school_statistics",
        "mmlu_formal_logic",
        "mmlu_econometrics",
    ),
    "coding_cs": (
        "mbpp",
        "humaneval",
        "mmlu_high_school_computer_science",
        "mmlu_college_computer_science",
        "mmlu_computer_security",
        "mmlu_machine_learning",
        "mmlu_formal_logic",
        "mmlu_electrical_engineering",
    ),
    "science_engineering": (
        "arc_challenge",
        "mmlu_college_physics",
        "mmlu_high_school_physics",
        "mmlu_conceptual_physics",
        "mmlu_college_chemistry",
        "mmlu_high_school_chemistry",
        "mmlu_college_biology",
        "mmlu_high_school_biology",
        "mmlu_electrical_engineering",
        "mmlu_astronomy",
    ),
    "business_finance_law": (
        "mmlu_econometrics",
        "mmlu_professional_accounting",
        "mmlu_professional_law",
        "mmlu_management",
        "mmlu_marketing",
        "mmlu_business_ethics",
        "mmlu_high_school_macroeconomics",
        "mmlu_high_school_microeconomics",
    ),
    "medicine_health": (
        "mmlu_clinical_knowledge",
        "mmlu_professional_medicine",
        "mmlu_college_medicine",
        "mmlu_anatomy",
        "mmlu_virology",
        "mmlu_medical_genetics",
        "mmlu_nutrition",
    ),
    "history_humanities": (
        "mmlu_high_school_world_history",
        "mmlu_high_school_us_history",
        "mmlu_high_school_european_history",
        "mmlu_philosophy",
        "mmlu_moral_scenarios",
        "mmlu_moral_disputes",
        "mmlu_world_religions",
    ),
    "commonsense_reading": (
        "hellaswag",
        "winogrande",
    ),
}


def auto_enables_extended(user_topics: Sequence[str]) -> bool:
    """Return True if math_logic is selected (Option A automatically enables GSM8K)."""
    return "math_logic" in user_topics


def required_tasks_for_topics(user_topics: Sequence[TopicId]) -> tuple[str, ...]:
    """Return deduplicated ordered task list needed to evaluate selected TopicIds."""
    seen: list[str] = []
    for topic in user_topics:
        for task in TOPIC_TASK_PREFIXES[topic]:
            if task not in seen:
                seen.append(task)
    return tuple(seen)


def collect_topic_items[T](
    topic_id: TopicId,
    outcomes_by_task: Mapping[str, Sequence[T]],
) -> list[T]:
    """Collect matching outcomes for one user TopicId using exact task names or MMLU strata."""
    prefixes = set(TOPIC_TASK_PREFIXES[topic_id])
    collected: list[T] = []
    for task_name in sorted(outcomes_by_task.keys()):
        items = outcomes_by_task[task_name]
        if task_name in prefixes:
            collected.extend(items)
            continue
        if task_name == "mmlu":
            # Support consolidated "mmlu" task whose items carry stratum="mmlu_<subject>" or "<subject>"
            mmlu_subjects = {p[len("mmlu_") :] for p in prefixes if p.startswith("mmlu_")}
            for item in items:
                stratum = str(getattr(item, "stratum", ""))
                norm = stratum.removeprefix("mmlu_")
                if norm in mmlu_subjects:
                    collected.append(item)
    return collected
