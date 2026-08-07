"""Named severity-map task subsets and spreadsheet-ready summaries."""

from __future__ import annotations

from collections.abc import Iterable

import pandas as pd

from .config import METHOD_COLORS, METHOD_ORDER, ordered_tasks

CORE_METHODS: tuple[str, ...] = ("RandCV", "Extra.", "LOCO")
WIDE_METHOD_ORDER: tuple[str, ...] = (
    "LOCO",
    "Extra.",
    "SX-sgl",
    "SY-sgl",
    "SX-cls",
    "SY-cls",
)
VRH_TASKS = frozenset({"Matbench log-GVRH", "Matbench log-KVRH"})
TASK_SET_ORDER: tuple[str, ...] = ("8_tasks", "10_tasks", "11_tasks", "8_tasks_2")
REQUIRED_COLUMNS = frozenset({"task_id", "method_short", "Wy", "Wx", "Wz", "Ry", "Rx", "Rz"})


def build_named_task_sets(
    main_summary: pd.DataFrame,
    al2_summary: pd.DataFrame,
) -> dict[str, pd.DataFrame]:
    """Build the four published task subsets without modifying the source frames."""

    combined = pd.concat([main_summary, al2_summary], ignore_index=True)
    return {
        "8_tasks": main_summary.loc[~main_summary["task_id"].isin(VRH_TASKS)].copy(),
        "10_tasks": main_summary.copy(),
        "11_tasks": combined.copy(),
        "8_tasks_2": combined.loc[
            ~combined["task_id"].isin(VRH_TASKS | {"Al-UTS"})
        ].copy(),
    }


def ordered_method_summary(
    summary: pd.DataFrame,
    methods: Iterable[str],
) -> pd.DataFrame:
    """Filter and validate one method profile in deterministic figure order."""

    missing = REQUIRED_COLUMNS.difference(summary.columns)
    if missing:
        raise ValueError(f"severity summary is missing columns: {sorted(missing)}")
    method_order = tuple(dict.fromkeys(str(method) for method in methods))
    work = summary.loc[summary["method_short"].isin(method_order)].copy()
    if work.empty:
        raise ValueError("severity summary has no requested methods")

    expected = set(method_order)
    actual = work.groupby("task_id", sort=False)["method_short"].agg(set)
    incomplete = {str(task): sorted(expected - values) for task, values in actual.items() if values != expected}
    if incomplete:
        raise ValueError(f"tasks do not contain the complete method profile: {incomplete}")

    task_rank = {task: index for index, task in enumerate(ordered_tasks(work["task_id"]))}
    method_rank = {method: index for index, method in enumerate(method_order)}
    work["_task_rank"] = work["task_id"].map(task_rank)
    work["_method_rank"] = work["method_short"].map(method_rank)
    return (
        work.sort_values(["_task_rank", "_method_rank"], kind="stable")
        .drop(columns=["_task_rank", "_method_rank"])
        .reset_index(drop=True)
    )


def workbook_payload(summary: pd.DataFrame) -> dict[str, object]:
    """Return the all-method and core-method data consumed by the XLSX exporter."""

    sheets: list[dict[str, object]] = []
    for name, methods, wide_methods in (
        ("Pure OOD", METHOD_ORDER, WIDE_METHOD_ORDER),
        ("Core OOD", CORE_METHODS, ("LOCO", "Extra.")),
    ):
        work = ordered_method_summary(summary, methods)
        records = [
            {
                "task_id": str(row.task_id),
                "method_short": str(row.method_short),
                "Ry": float(row.Ry),
                "Rx": float(row.Rx),
                "Rz": float(row.Rz),
            }
            for row in work.itertuples(index=False)
        ]
        sheets.append(
            {
                "name": name,
                "methods": list(methods),
                "wide_methods": list(wide_methods),
                "records": records,
            }
        )
    return {"method_colors": METHOD_COLORS, "sheets": sheets}
