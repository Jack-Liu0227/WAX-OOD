from __future__ import annotations

import re
from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path

import yaml

from scripts.data_processing.partitions import SplitJob

_ALLOY_KEYS = {
    "al": "al",
    "hea": "hea",
    "matbenchsteels": "matbench_steel",
    "steel": "steel",
    "ti": "ti",
}
KNOWN_TASKS = frozenset(
    {
        "al_uts",
        "hea_el",
        "hea_uts",
        "hea_ys",
        "matbench_steel_ys",
        "steel_el",
        "steel_uts",
        "steel_ys",
        "ti_el",
        "ti_uts",
    }
)


def _normalized(value: object) -> str:
    return re.sub("[^a-z0-9]+", "", str(value).casefold())


def target_key(target: str) -> str:
    token = _normalized(target)
    if token in {"uts", "utsmpa", "ultimatetensilestrength"}:
        return "uts"
    if token in {"ys", "ysmpa", "yieldstrength"}:
        return "ys"
    if token in {"el", "elpercent", "elongation"}:
        return "el"
    raise ValueError(f"unsupported OOD target for task classification: {target!r}")


def task_id_for(alloy: str, target: str) -> str:
    alloy_token = _normalized(alloy)
    try:
        prefix = _ALLOY_KEYS[alloy_token]
    except KeyError as exc:
        raise ValueError(f"unsupported alloy for task classification: {alloy!r}") from exc
    return f"{prefix}_{target_key(target)}"


def job_task_id(job: SplitJob) -> str:
    return task_id_for(job.alloy, job.target)


def task_display_name(job: SplitJob) -> str:
    target = {"uts": "UTS", "ys": "YS", "el": "El"}[target_key(job.target)]
    alloy = "Matbench Steel" if _normalized(job.alloy) == "matbenchsteels" else job.alloy
    return f"{alloy} - {target}"


def base_strategy(strategy: str) -> str:
    value = strategy.removeprefix("hybrid_extrapolation_")
    return "random_cv" if value == "random_cv_baseline" else value


def strategy_family(strategy: str) -> str:
    value = base_strategy(strategy)
    if value == "random_cv":
        return "baseline"
    if value == "loco":
        return "composition"
    if value.startswith("sparse_x"):
        return "feature_space"
    return "target_space"


def normalized_subset(value: str) -> str:
    aliases = {
        "combined": "combined",
        "test_inner_ood": "inner_ood",
        "inner_ood": "inner_ood",
        "test_extrapolation_high20": "extrapolation",
        "extrapolation": "extrapolation",
    }
    return aliases.get(str(value), str(value))


@dataclass(frozen=True, slots=True)
class TaskScope:
    included_tasks: frozenset[str]
    excluded_tasks: frozenset[str]

    def allows(self, task_id: str) -> bool:
        if task_id in self.excluded_tasks:
            return False
        return not self.included_tasks or task_id in self.included_tasks


def load_task_scope(path: str | Path | None) -> TaskScope:
    if path is None:
        return TaskScope(frozenset(), frozenset())
    scope_path = Path(path)
    payload = yaml.safe_load(scope_path.read_text(encoding="utf-8")) or {}
    if not isinstance(payload, dict):
        raise ValueError(f"task scope must be a mapping: {scope_path}")  # noqa: TRY004 -- preserve the public input-validation exception
    included = frozenset(str(value) for value in payload.get("included_tasks", []))
    excluded = frozenset(str(value) for value in payload.get("excluded_tasks", []))
    overlap = sorted(included & excluded)
    if overlap:
        raise ValueError(f"task scope includes and excludes the same tasks: {overlap}")
    unknown = sorted((included | excluded) - KNOWN_TASKS)
    if unknown:
        raise ValueError(f"task scope references unknown tasks: {unknown}")
    return TaskScope(included, excluded)


def apply_task_scope(jobs: Iterable[SplitJob], scope: TaskScope) -> list[SplitJob]:
    materialized = list(jobs)
    selected: list[SplitJob] = []
    for job in materialized:
        try:
            task_id = job_task_id(job)
        except ValueError:
            if scope.included_tasks:
                continue
            raise
        if scope.allows(task_id):
            selected.append(job)
    if not selected:
        raise ValueError("task scope excludes every discovered split job")
    return selected
