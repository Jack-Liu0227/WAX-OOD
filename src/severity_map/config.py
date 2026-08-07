"""Protocol, task, and style registries for the Y-X severity map."""

from __future__ import annotations

import hashlib
import re
from typing import Iterable

METHOD_ORDER: tuple[str, ...] = (
    "RandCV",
    "Extra.",
    "LOCO",
    "SX-sgl",
    "SX-cls",
    "SY-sgl",
    "SY-cls",
)
BASELINE_METHOD = "RandCV"

STRATEGY_TO_METHOD: dict[str, str] = {
    "random_cv_baseline": "RandCV",
    "target_extrapolation": "Extra.",
    "loco": "LOCO",
    "sparse_x_single": "SX-sgl",
    "sparse_x_cluster": "SX-cls",
    "sparse_y_single": "SY-sgl",
    "sparse_y_cluster": "SY-cls",
}

METHOD_COLORS: dict[str, str] = {
    "RandCV": "#666666",
    "Extra.": "#2F6DB0",
    "LOCO": "#D62728",
    "SX-sgl": "#F28E2B",
    "SX-cls": "#C65D00",
    "SY-sgl": "#2A9D8F",
    "SY-cls": "#147D75",
}

TASK_ORDER: tuple[str, ...] = (
    "Ti-UTS",
    "Ti-El",
    "Al-UTS",
    "HEA-UTS",
    "HEA-El",
    "Steel-UTS",
    "Steel-El",
    "Matbench Steel-YS",
    "Matbench Experimental Gap",
    "Matbench Dielectric-n",
    "Matbench JDFT2D-exfoliation",
    "Matbench log-GVRH",
    "Matbench log-KVRH",
    "Matbench MP-e_form",
    "Matbench MP-gap",
    "Matbench Perovskites-e_form",
    "Matbench Phonons-last_peak",
    "Al2-UTS",
)
EXCLUDED_TASKS = frozenset({"HEA-YS", "Steel-YS"})
TASK_MARKERS: tuple[str, ...] = (
    "o",
    "s",
    "^",
    "D",
    "P",
    "X",
    "v",
    "<",
    ">",
    "p",
    "h",
    "8",
    "H",
    "d",
    "+",
    "x",
    "1",
    "*",
)

HIGH_SEVERITY_REGION: tuple[float, float] = (8.0, 5.0)
REGION_FACE = "#D7E3F0"
REGION_EDGE = "#6B8097"

ALLOY_DISPLAY: dict[str, str] = {
    "ti": "Ti",
    "al": "Al",
    "al2": "Al2",
    "hea": "HEA",
    "steel": "Steel",
    "matbenchsteels": "Matbench Steel",
}
TARGET_DISPLAY: dict[str, str] = {"uts": "UTS", "ys": "YS", "el": "El"}


def _normalized(value: object) -> str:
    return re.sub(r"[^a-z0-9]+", "", str(value).casefold())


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
            # Keep unregistered task markers stable across processes and task subsets.
            digest = hashlib.sha256(task.encode("utf-8")).digest()
            marker_index = int.from_bytes(digest[:8], byteorder="big") % len(TASK_MARKERS)
        markers[task] = TASK_MARKERS[marker_index]
    return markers


def safe_filename(value: object) -> str:
    text = re.sub(r"[^A-Za-z0-9._-]+", "_", str(value).strip())
    return text.strip("._-") or "unnamed"
