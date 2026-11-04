from __future__ import annotations

"""Protocol, task, and style registries for the Y-X severity map."""
from pathlib import Path

import yaml


def load_publication_spec(path: Path | None = None) -> dict:
    path = path or Path(__file__).resolve().parents[2] / "configs/paper.yaml"
    payload = yaml.safe_load(path.read_text(encoding="utf-8"))
    spec = payload.get("publication_spec")
    if (
        not isinstance(spec, dict)
        or not spec.get("TASK_ORDER")
        or (not spec.get("STRATEGY_TO_METHOD"))
    ):
        raise ValueError(f"Invalid publication specification: {path}")
    return spec


PUBLICATION = load_publication_spec()
import hashlib
import re
from collections.abc import Iterable

METHOD_ORDER: tuple[str, ...] = tuple(PUBLICATION["METHOD_ORDER"])
BASELINE_METHOD = PUBLICATION["BASELINE_METHOD"]
STRATEGY_TO_METHOD: dict[str, str] = PUBLICATION["STRATEGY_TO_METHOD"]
METHOD_COLORS: dict[str, str] = PUBLICATION["METHOD_COLORS"]
TASK_ORDER: tuple[str, ...] = tuple(PUBLICATION["TASK_ORDER"])
EXCLUDED_TASKS = frozenset(PUBLICATION["EXCLUDED_TASKS"])
TASK_MARKERS: tuple[str, ...] = tuple(PUBLICATION["TASK_MARKERS"])
HIGH_SEVERITY_REGION: tuple[float, float] = tuple(PUBLICATION["HIGH_SEVERITY_REGION"])
REGION_FACE = PUBLICATION["REGION_FACE"]
REGION_EDGE = PUBLICATION["REGION_EDGE"]
ALLOY_DISPLAY: dict[str, str] = PUBLICATION["ALLOY_DISPLAY"]
TARGET_DISPLAY: dict[str, str] = PUBLICATION["TARGET_DISPLAY"]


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
    raise ValueError(f"unsupported severity-map target: {target!r}")


def task_id_for(alloy: str, target: str) -> str:
    """Return the figure-facing task label, e.g. ``Ti-UTS``."""
    token = _normalized(alloy)
    try:
        alloy_label = ALLOY_DISPLAY[token]
    except KeyError as exc:
        raise ValueError(f"unsupported severity-map alloy: {alloy!r}") from exc
    return f"{alloy_label}-{TARGET_DISPLAY[target_key(target)]}"


def method_for(strategy: str) -> str:
    """Map a pure-OOD split strategy onto its short protocol label."""
    base = str(strategy).removeprefix("hybrid_extrapolation_")
    if base == "random_cv":
        base = "random_cv_baseline"
    try:
        return STRATEGY_TO_METHOD[base]
    except KeyError as exc:
        raise ValueError(f"unsupported severity-map strategy: {strategy!r}") from exc


def method_rank(method: object) -> int:
    text = str(method)
    return METHOD_ORDER.index(text) if text in METHOD_ORDER else len(METHOD_ORDER)


def task_rank(task: object) -> int:
    text = str(task)
    return TASK_ORDER.index(text) if text in TASK_ORDER else len(TASK_ORDER)


def ordered_methods(methods: Iterable[object]) -> list[str]:
    unique = dict.fromkeys(str(method) for method in methods)
    return sorted(unique, key=lambda method: (method_rank(method), method))


def ordered_tasks(tasks: Iterable[object]) -> list[str]:
    unique = dict.fromkeys(str(task) for task in tasks)
    return sorted(unique, key=lambda task: (task_rank(task), task))


def task_marker_map(tasks: Iterable[object]) -> dict[str, str]:
    ordered = ordered_tasks(tasks)
    markers: dict[str, str] = {}
    for task in ordered:
        if task in TASK_ORDER:
            marker_index = TASK_ORDER.index(task)
        else:
            digest = hashlib.sha256(task.encode("utf-8")).digest()
            marker_index = int.from_bytes(digest[:8], byteorder="big") % len(TASK_MARKERS)
        markers[task] = TASK_MARKERS[marker_index]
    return markers


def safe_filename(value: object) -> str:
    text = re.sub("[^A-Za-z0-9._-]+", "_", str(value).strip())
    return text.strip("._-") or "unnamed"
