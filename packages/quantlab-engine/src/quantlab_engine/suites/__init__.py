"""Evaluation suite loader supporting Option A auto-extended rules (§5.1)."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

from quantlab_core.gate_kernel.topic_slices import auto_enables_extended, required_tasks_for_topics
from quantlab_core.ir.exam import TopicId

_SUITES_DIR = Path(__file__).resolve().parent


@dataclass(frozen=True)
class SuiteSpec:
    """Resolved evaluation suite specification."""

    name: str
    description: str
    tasks: tuple[str, ...]
    suite_mode: str
    dev_limit_per_task: int | None = None


def _parse_simple_yaml(text: str) -> dict[str, object]:
    try:
        import yaml  # type: ignore[import-untyped]

        return dict(yaml.safe_load(text))
    except ImportError:
        pass

    data: dict[str, object] = {}
    current_list_key: str | None = None
    for raw in text.splitlines():
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        if line.startswith("- ") and current_list_key is not None:
            lst = data.setdefault(current_list_key, [])
            assert isinstance(lst, list)
            lst.append(line[2:].strip())
            continue
        current_list_key = None
        if ":" in line:
            k, v = line.split(":", 1)
            key = k.strip()
            val = v.strip()
            if not val:
                data[key] = []
                current_list_key = key
            elif val.isdigit():
                data[key] = int(val)
            else:
                data[key] = val
    return data


def load_suite(
    name: str = "core-v2",
    *,
    user_topics: Sequence[str] = (),
) -> SuiteSpec:
    """Load suite definition and auto-enable +extended (GSM8K) if math_logic selected."""
    eff_name = name
    if name == "core-v2" and auto_enables_extended(user_topics):
        eff_name = "extended-v2"

    path = _SUITES_DIR / f"{eff_name}.yaml"
    if not path.exists():
        raise FileNotFoundError(f"Unknown suite '{eff_name}' at {path}")
    parsed = _parse_simple_yaml(path.read_text(encoding="utf-8"))
    tasks = [str(t) for t in parsed.get("tasks", ())]  # type: ignore[union-attr]
    if auto_enables_extended(user_topics) and "gsm8k" not in tasks:
        tasks.append("gsm8k")
    # Include standalone non-MMLU required tasks for selected user topics (e.g. coding_cs -> mbpp) (F-12)
    valid_topics: list[TopicId] = [t for t in user_topics]  # type: ignore[misc]
    for req_t in required_tasks_for_topics(valid_topics):
        if not req_t.startswith("mmlu_") and req_t not in tasks and req_t != "humaneval":
            # Prefer running standalone benchmarks explicitly when user selects coding_cs etc.; keep humaneval optional
            tasks.append(req_t)
    dev_limit = parsed.get("dev_limit_per_task")
    return SuiteSpec(
        name=str(parsed.get("name", eff_name)),
        description=str(parsed.get("description", "")),
        tasks=tuple(tasks),
        suite_mode=str(parsed.get("suite_mode", "full")),
        dev_limit_per_task=int(dev_limit) if dev_limit is not None else None,
    )
