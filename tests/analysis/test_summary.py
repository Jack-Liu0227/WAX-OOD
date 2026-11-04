from __future__ import annotations

import pandas as pd
import pytest

from scripts._shared.specs import TASK_MARKERS, TASK_ORDER, method_for, task_id_for, task_marker_map
from scripts.analysis.severity import aggregate_folds, build_severity_summary, plottable_summary


def split_row(
    method: str,
    space: str,
    split_w: float,
    *,
    fold: str = "single",
    test_n: int = 100,
    task_id: str = "Ti-UTS",
    task_key: str = "Ti__titanium__UTS(MPa)",
) -> dict[str, object]:
    return {
        "task_key": task_key,
        "task_id": task_id,
        "alloy": "Ti",
        "dataset": "titanium",
        "target": "UTS(MPa)",
        "strategy": "loco" if method == "LOCO" else "random_cv_baseline",
        "method_short": method,
        "fold": fold,
        "space": space,
        "split_w": split_w,
        "train_n": 400,
        "test_n": test_n,
        "dimension": 15 if space == "X-space" else 1,
    }


def baseline_and(method: str, wy: float, wx: float) -> pd.DataFrame:
    rows = [split_row("RandCV", "Y-space", 0.2), split_row("RandCV", "X-space", 0.5)]
    if method != "RandCV":
        rows += [split_row(method, "Y-space", wy), split_row(method, "X-space", wx)]
    return pd.DataFrame(rows)


def test_ratios_are_relative_to_randcv() -> None:
    summary = build_severity_summary(baseline_and("LOCO", 1.0, 2.0))
    baseline = summary[summary["method_short"].eq("RandCV")].iloc[0]
    loco = summary[summary["method_short"].eq("LOCO")].iloc[0]
    assert baseline["Ry"] == pytest.approx(1.0)
    assert baseline["Rx"] == pytest.approx(1.0)
    assert loco["Ry"] == pytest.approx(5.0)
    assert loco["Rx"] == pytest.approx(4.0)


def test_xy_ratios_and_fold_weighting_are_relative_to_randcv() -> None:
    rows = [
        split_row("RandCV", "Y-space", 0.2, fold="fold_0", test_n=10),
        split_row("RandCV", "X-space", 0.5, fold="fold_0", test_n=10),
        split_row("RandCV", "Y-space", 0.2, fold="fold_1", test_n=30),
        split_row("RandCV", "X-space", 0.5, fold="fold_1", test_n=30),
        split_row("LOCO", "Y-space", 1.0),
        split_row("LOCO", "X-space", 2.0),
    ]
    summary = build_severity_summary(pd.DataFrame(rows))
    baseline = summary[summary["method_short"].eq("RandCV")].iloc[0]
    loco = summary[summary["method_short"].eq("LOCO")].iloc[0]
    assert baseline["Wy"] == pytest.approx(0.2)
    assert baseline["Wx"] == pytest.approx(0.5)
    assert loco["Ry"] == pytest.approx(5.0)
    assert loco["Rx"] == pytest.approx(4.0)


def test_folds_are_averaged_by_test_size() -> None:
    rows = [
        split_row("RandCV", "Y-space", 0.2, fold="fold_0", test_n=10),
        split_row("RandCV", "X-space", 0.5, fold="fold_0", test_n=10),
        split_row("RandCV", "Y-space", 0.6, fold="fold_1", test_n=30),
        split_row("RandCV", "X-space", 0.9, fold="fold_1", test_n=30),
    ]
    folded = aggregate_folds(pd.DataFrame(rows))
    y = folded[folded["space"].eq("Y-space")].iloc[0]
    assert y["split_w_mean"] == pytest.approx((0.2 * 10 + 0.6 * 30) / 40)
    assert y["n_folds"] == 2
    assert y["test_n"] == 40


def test_missing_space_drops_the_row() -> None:
    rows = [
        split_row("RandCV", "Y-space", 0.2),
        split_row("RandCV", "X-space", 0.5),
        split_row("LOCO", "Y-space", 1.0),
    ]
    summary = build_severity_summary(pd.DataFrame(rows))
    assert summary["method_short"].tolist() == ["RandCV"]


def test_task_without_baseline_raises() -> None:
    rows = [split_row("LOCO", "Y-space", 1.0), split_row("LOCO", "X-space", 2.0)]
    with pytest.raises(ValueError, match="without a positive RandCV baseline"):
        build_severity_summary(pd.DataFrame(rows))


def test_rows_follow_the_figure_order() -> None:
    frame = pd.concat(
        [baseline_and("SY-cls", 0.9, 0.7), baseline_and("Extra.", 3.0, 1.5)], ignore_index=True
    ).drop_duplicates()
    summary = build_severity_summary(frame)
    assert summary["method_short"].tolist() == ["RandCV", "Extra.", "SY-cls"]


def test_plottable_summary_drops_excluded_tasks() -> None:
    frame = pd.concat(
        [
            baseline_and("LOCO", 1.0, 2.0),
            pd.DataFrame(
                [
                    split_row("RandCV", "Y-space", 0.2, task_id="Steel-YS", task_key="Steel__YS"),
                    split_row("RandCV", "X-space", 0.5, task_id="Steel-YS", task_key="Steel__YS"),
                ]
            ),
        ],
        ignore_index=True,
    )
    summary = build_severity_summary(frame)
    assert "Steel-YS" in set(summary["task_id"])
    assert "Steel-YS" not in set(plottable_summary(summary)["task_id"])


def test_empty_input_returns_empty_frames() -> None:
    empty = pd.DataFrame(columns=list(baseline_and("LOCO", 1.0, 2.0).columns))
    assert aggregate_folds(empty).empty
    assert build_severity_summary(empty).empty


def test_label_helpers_match_the_figure_legend() -> None:
    assert task_id_for("Ti", "UTS(MPa)") == "Ti-UTS"
    assert task_id_for("MatbenchSteels", "yield strength") == "Matbench Steel-YS"
    assert method_for("sparse_y_cluster") == "SY-cls"
    assert method_for("target_extrapolation") == "Extra."
    with pytest.raises(ValueError):
        method_for("unknown_strategy")


def test_task_markers_are_global_and_subset_independent() -> None:
    full_map = task_marker_map(TASK_ORDER)
    subset = ("Ti-UTS", "Steel-El", "Matbench log-KVRH", "Al2-UTS")
    subset_map = task_marker_map(subset)
    singleton_map = task_marker_map(["Al2-UTS"])
    assert subset_map == {task: full_map[task] for task in subset}
    assert singleton_map["Al2-UTS"] == full_map["Al2-UTS"]


def test_all_configured_tasks_have_unique_markers() -> None:
    markers = task_marker_map(TASK_ORDER)
    assert len(TASK_MARKERS) >= len(TASK_ORDER)
    assert len(set(markers.values())) == len(TASK_ORDER)


def test_unknown_task_marker_is_stable_across_subsets() -> None:
    marker = task_marker_map(["Future Task"])["Future Task"]
    assert task_marker_map(["Ti-UTS", "Future Task"])["Future Task"] == marker
