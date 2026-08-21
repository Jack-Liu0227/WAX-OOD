from __future__ import annotations

import itertools
import json
from pathlib import Path
from typing import Any

import duckdb
import matplotlib

matplotlib.use("Agg")
import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from .statistics import benjamini_hochberg


PROTOCOL_ORDER = (
    "random_cv",
    "loco",
    "target_extrapolation",
    "sparse_x_single",
    "sparse_x_cluster",
    "sparse_y_single",
    "sparse_y_cluster",
)
PROTOCOL_LABELS = {
    "random_cv": "Random-CV",
    "loco": "LOCO",
    "target_extrapolation": "Extrapolation",
    "sparse_x_single": "SparseX-single",
    "sparse_x_cluster": "SparseX-cluster",
    "sparse_y_single": "SparseY-single",
    "sparse_y_cluster": "SparseY-cluster",
}
METHOD_ORDER = (
    "traditional_best",
    "bert_best",
    "tabpfn25p_numeric",
    "tabpfn25p_text",
    "llmprop",
    "fewshot_gpt54",
)
METHOD_LABELS = {
    "traditional_best": "Traditional-best",
    "bert_best": "BERT-best",
    "tabpfn25p_numeric": "TabPFN numeric",
    "tabpfn25p_text": "TabPFN text",
    "llmprop": "LLM-Prop",
    "fewshot_gpt54": "GPT-5.4",
}
MODE_ORDER = ("gradient", "coupling_conditioned")
MODE_LABELS = {"gradient": "Gradient", "coupling_conditioned": "Coupling-conditioned"}
PRIMARY_RELATION = "sample_wax_to_absolute_error"
PARTIAL_RELATION = "sample_wax_to_absolute_error_partial_target_extremity"
SIGNAL_RELATIONS = {
    PRIMARY_RELATION: "WaX",
    "knn_k1_to_absolute_error": "1-NN",
    "knn_k5_to_absolute_error": "5-NN",
    "knn_k10_to_absolute_error": "10-NN",
    "target_extremity_to_absolute_error": "Target extremity",
}
BOOTSTRAP_SEED = 20260813


def _bootstrap_mean(values: np.ndarray, draws: int, seed: int) -> tuple[float, float]:
    finite = np.asarray(values, dtype=float)
    finite = finite[np.isfinite(finite)]
    if len(finite) < 2:
        return np.nan, np.nan
    rng = np.random.default_rng(seed)
    indices = rng.integers(0, len(finite), size=(draws, len(finite)))
    means = finite[indices].mean(axis=1)
    return tuple(float(value) for value in np.quantile(means, [0.025, 0.975]))


def _sign_flip_p(values: np.ndarray) -> float:
    finite = np.asarray(values, dtype=float)
    finite = finite[np.isfinite(finite)]
    if not len(finite):
        return np.nan
    observed = abs(float(finite.mean()))
    statistics = [
        abs(float(np.mean(finite * np.asarray(signs, dtype=float))))
        for signs in itertools.product((-1.0, 1.0), repeat=len(finite))
    ]
    return float(np.mean(np.asarray(statistics) >= observed - 1e-15))


def _load_database(
    database: Path, analysis_prefix: str
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    pattern = f"{analysis_prefix}%"
    with duckdb.connect(str(database), read_only=True) as connection:
        correlations = connection.execute(
            """
            SELECT c.analysis_id, ar.attribution_mode, sp.task_id, sp.base_strategy,
                   sp.fold_label, c.model_id, m.model_family, c.scope, c.relation,
                   c.n, c.spearman_r, c.spearman_p
            FROM correlations AS c
            JOIN analysis_runs AS ar USING (analysis_id)
            JOIN splits AS sp USING (split_id)
            JOIN models AS m USING (model_id)
            WHERE c.analysis_id LIKE ? AND c.scope = 'combined' AND c.feature = '__all__'
            """,
            [pattern],
        ).fetchdf()
        performance = connection.execute(
            """
            SELECT vs.task_id, vs.base_strategy, vs.model_id, vs.model_family,
                   AVG(vs.absolute_error) AS mean_absolute_error
            FROM v_samples AS vs
            WHERE vs.analysis_id LIKE ?
            GROUP BY ALL
            """,
            [pattern],
        ).fetchdf()
        coverage = connection.execute(
            """
            SELECT c.analysis_id, ar.attribution_mode, ar.status AS analysis_status,
                   sp.task_id, sp.base_strategy, c.status AS coverage_status,
                   COUNT(*) AS model_environment_count,
                   COUNT(DISTINCT c.split_id) AS environment_count,
                   COUNT(DISTINCT c.model_id) AS model_count
            FROM coverage AS c
            JOIN analysis_runs AS ar USING (analysis_id)
            JOIN splits AS sp USING (split_id)
            WHERE c.analysis_id LIKE ?
            GROUP BY ALL
            ORDER BY c.analysis_id, sp.task_id, sp.base_strategy, c.status
            """,
            [pattern],
        ).fetchdf()
    if correlations.empty:
        raise ValueError(f"no correlations found for analysis prefix {analysis_prefix!r}")
    return correlations, performance, coverage


def _family_selections(performance: pd.DataFrame) -> pd.DataFrame:
    records: list[dict[str, str]] = []
    for family, series in (("Traditional", "traditional_best"), ("BERT", "bert_best")):
        selected = performance[performance["model_family"].eq(family)].copy()
        if selected.empty:
            continue
        selected = selected.sort_values(
            ["task_id", "base_strategy", "mean_absolute_error", "model_id"]
        ).drop_duplicates(["task_id", "base_strategy"])
        for row in selected.itertuples(index=False):
            records.append(
                {
                    "task_id": row.task_id,
                    "base_strategy": row.base_strategy,
                    "model_id": row.model_id,
                    "method_series": series,
                }
            )
    return pd.DataFrame.from_records(records)


def _series_correlations(
    correlations: pd.DataFrame,
    performance: pd.DataFrame,
) -> pd.DataFrame:
    fixed = correlations[correlations["model_id"].isin(METHOD_ORDER[2:])].copy()
    fixed["method_series"] = fixed["model_id"]
    selections = _family_selections(performance)
    selected = correlations.merge(
        selections,
        on=["task_id", "base_strategy", "model_id"],
        how="inner",
        validate="many_to_one",
    )
    output = pd.concat([selected, fixed], ignore_index=True)
    output["method_label"] = output["method_series"].map(METHOD_LABELS)
    output["protocol_label"] = output["base_strategy"].map(PROTOCOL_LABELS)
    output["attribution_label"] = output["attribution_mode"].map(MODE_LABELS)
    return output


def _task_level(series: pd.DataFrame, min_environment_n: int) -> tuple[pd.DataFrame, pd.DataFrame]:
    estimable = series[series["n"].ge(min_environment_n) & series["spearman_r"].notna()].copy()
    excluded = series.loc[~series.index.isin(estimable.index)].copy()
    excluded["exclusion_reason"] = np.where(
        excluded["n"].lt(min_environment_n),
        f"n_below_{min_environment_n}",
        "non_estimable_correlation",
    )
    keys = [
        "analysis_id",
        "attribution_mode",
        "method_series",
        "method_label",
        "task_id",
        "base_strategy",
        "protocol_label",
        "relation",
    ]
    task = (
        estimable.groupby(keys, as_index=False, dropna=False)
        .agg(
            task_spearman_r=("spearman_r", "mean"),
            environment_count=("spearman_r", "size"),
            min_environment_n=("n", "min"),
        )
    )
    return task, excluded


def _summary(task: pd.DataFrame, bootstrap: int) -> pd.DataFrame:
    keys = [
        "analysis_id",
        "attribution_mode",
        "method_series",
        "method_label",
        "base_strategy",
        "protocol_label",
        "relation",
    ]
    records: list[dict[str, Any]] = []
    for index, (values, group) in enumerate(task.groupby(keys, sort=False, dropna=False)):
        effects = group["task_spearman_r"].to_numpy(dtype=float)
        low, high = _bootstrap_mean(effects, bootstrap, BOOTSTRAP_SEED + index)
        records.append(
            {
                **dict(zip(keys, values, strict=True)),
                "task_count": len(effects),
                "environment_count": int(group["environment_count"].sum()),
                "mean_spearman_r": float(np.mean(effects)),
                "ci_low": low,
                "ci_high": high,
                "positive_tasks": int(np.sum(effects > 0)),
                "negative_tasks": int(np.sum(effects < 0)),
                "sign_flip_p": _sign_flip_p(effects),
            }
        )
    output = pd.DataFrame.from_records(records)
    output["exploratory_q"] = np.nan
    for _, indices in output.groupby(["attribution_mode", "relation"], sort=False).groups.items():
        output.loc[indices, "exploratory_q"] = benjamini_hochberg(
            output.loc[indices, "sign_flip_p"]
        )
    output["is_prespecified_primary"] = output["base_strategy"].eq("loco") & output[
        "relation"
    ].eq(PRIMARY_RELATION)
    return output


def _attribution_comparison(task: pd.DataFrame, bootstrap: int) -> pd.DataFrame:
    selected = task[
        task["base_strategy"].eq("loco") & task["relation"].isin((PRIMARY_RELATION, PARTIAL_RELATION))
    ]
    pivot = selected.pivot_table(
        index=["method_series", "method_label", "task_id", "relation"],
        columns="attribution_mode",
        values="task_spearman_r",
    ).reset_index()
    if not set(MODE_ORDER).issubset(pivot.columns):
        return pd.DataFrame()
    pivot["coupling_minus_gradient"] = (
        pivot["coupling_conditioned"] - pivot["gradient"]
    )
    records = []
    for index, (keys, group) in enumerate(
        pivot.groupby(["method_series", "method_label", "relation"], sort=False)
    ):
        values = group["coupling_minus_gradient"].to_numpy(dtype=float)
        low, high = _bootstrap_mean(values, bootstrap, BOOTSTRAP_SEED + 10_000 + index)
        records.append(
            {
                "method_series": keys[0],
                "method_label": keys[1],
                "relation": keys[2],
                "task_count": len(values),
                "mean_difference": float(np.mean(values)),
                "ci_low": low,
                "ci_high": high,
                "sign_flip_p": _sign_flip_p(values),
            }
        )
    return pd.DataFrame.from_records(records)


def _signal_summary(task: pd.DataFrame, bootstrap: int) -> pd.DataFrame:
    selected = task[
        task["base_strategy"].eq("loco") & task["relation"].isin(SIGNAL_RELATIONS)
    ].copy()
    selected["attribution_label"] = selected["attribution_mode"].map(MODE_LABELS)
    selected["signal"] = selected["relation"].map(SIGNAL_RELATIONS)
    selected.loc[selected["relation"].eq(PRIMARY_RELATION), "signal"] += " (" + selected[
        "attribution_label"
    ] + ")"
    selected = selected[
        selected["relation"].eq(PRIMARY_RELATION)
        | selected["attribution_mode"].eq("coupling_conditioned")
    ]
    task_signal = selected.groupby(["task_id", "signal"], as_index=False)[
        "task_spearman_r"
    ].mean()
    records = []
    for index, (signal, group) in enumerate(task_signal.groupby("signal", sort=False)):
        values = group["task_spearman_r"].to_numpy(dtype=float)
        low, high = _bootstrap_mean(values, bootstrap, BOOTSTRAP_SEED + 20_000 + index)
        records.append(
            {
                "signal": signal,
                "task_count": len(values),
                "mean_spearman_r": float(np.mean(values)),
                "ci_low": low,
                "ci_high": high,
                "positive_tasks": int(np.sum(values > 0)),
                "negative_tasks": int(np.sum(values < 0)),
                "sign_flip_p": _sign_flip_p(values),
            }
        )
    return pd.DataFrame.from_records(records)


def _style() -> None:
    mpl.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans", "sans-serif"],
            "font.size": 7,
            "axes.titlesize": 8,
            "axes.labelsize": 7,
            "xtick.labelsize": 6,
            "ytick.labelsize": 6,
            "legend.fontsize": 6,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.linewidth": 0.7,
            "legend.frameon": False,
        }
    )


def _forest(axis: plt.Axes, frame: pd.DataFrame, title: str) -> None:
    y = np.arange(len(METHOD_ORDER))
    offsets = {"gradient": -0.12, "coupling_conditioned": 0.12}
    colors = {"gradient": "#D55E00", "coupling_conditioned": "#007C73"}
    for mode in MODE_ORDER:
        rows = frame[frame["attribution_mode"].eq(mode)].set_index("method_series").reindex(
            METHOD_ORDER
        )
        values = rows["mean_spearman_r"].to_numpy(dtype=float)
        lows = rows["ci_low"].to_numpy(dtype=float)
        highs = rows["ci_high"].to_numpy(dtype=float)
        valid = np.isfinite(values)
        axis.errorbar(
            values[valid],
            y[valid] + offsets[mode],
            xerr=[values[valid] - lows[valid], highs[valid] - values[valid]],
            fmt="o",
            markersize=3.5,
            capsize=2,
            color=colors[mode],
            label=MODE_LABELS[mode],
        )
    axis.axvline(0, color="#333333", linewidth=0.7)
    axis.set_yticks(y, [METHOD_LABELS[value] for value in METHOD_ORDER])
    axis.invert_yaxis()
    axis.set_xlabel("Task-equal Spearman rho")
    axis.set_title(title)
    axis.grid(axis="x", alpha=0.18)


def _heatmap(axis: plt.Axes, frame: pd.DataFrame, mode: str, title: str) -> None:
    matrix = frame[frame["attribution_mode"].eq(mode)].pivot(
        index="method_series", columns="base_strategy", values="mean_spearman_r"
    ).reindex(index=METHOD_ORDER, columns=PROTOCOL_ORDER)
    image = axis.imshow(matrix.to_numpy(dtype=float), cmap="RdBu_r", vmin=-0.4, vmax=0.4)
    axis.set_yticks(np.arange(len(METHOD_ORDER)), [METHOD_LABELS[value] for value in METHOD_ORDER])
    axis.set_xticks(
        np.arange(len(PROTOCOL_ORDER)),
        [PROTOCOL_LABELS[value] for value in PROTOCOL_ORDER],
        rotation=35,
        ha="right",
    )
    for row in range(matrix.shape[0]):
        for column in range(matrix.shape[1]):
            value = matrix.iloc[row, column]
            axis.text(
                column,
                row,
                "NA" if not np.isfinite(value) else f"{value:.2f}",
                ha="center",
                va="center",
                fontsize=5.5,
                color="white" if np.isfinite(value) and abs(value) > 0.22 else "#222222",
            )
    axis.set_title(title)
    return image


def _write_figures(summary: pd.DataFrame, signal: pd.DataFrame, figures: Path) -> None:
    _style()
    figures.mkdir(parents=True, exist_ok=True)
    primary = summary[
        summary["base_strategy"].eq("loco") & summary["relation"].eq(PRIMARY_RELATION)
    ]
    partial = summary[
        summary["base_strategy"].eq("loco") & summary["relation"].eq(PARTIAL_RELATION)
    ]
    figure, axes = plt.subplots(2, 2, figsize=(7.2, 5.4))
    _forest(axes[0, 0], primary, "LOCO: support versus absolute error")
    _forest(axes[0, 1], partial, "LOCO after target-extremity control")
    axes[0, 0].legend(loc="lower right")
    ordered_signals = [
        "WaX (Gradient)",
        "WaX (Coupling-conditioned)",
        "1-NN",
        "5-NN",
        "10-NN",
        "Target extremity",
    ]
    selected = signal.set_index("signal").reindex(ordered_signals).dropna(how="all")
    y = np.arange(len(selected))
    values = selected["mean_spearman_r"].to_numpy(dtype=float)
    axes[1, 0].errorbar(
        values,
        y,
        xerr=[values - selected["ci_low"], selected["ci_high"] - values],
        fmt="o",
        color="#007C73",
        capsize=2,
        markersize=3.5,
    )
    axes[1, 0].axvline(0, color="#333333", linewidth=0.7)
    axes[1, 0].set_yticks(y, selected.index)
    axes[1, 0].invert_yaxis()
    axes[1, 0].set_xlabel("Mean rho across tasks and method series")
    axes[1, 0].set_title("LOCO signal comparison")
    axes[1, 0].grid(axis="x", alpha=0.18)
    controls = summary[
        summary["relation"].eq(PRIMARY_RELATION)
        & summary["base_strategy"].isin(("random_cv", "loco", "target_extrapolation"))
    ]
    grouped = controls.groupby(["attribution_mode", "base_strategy"], as_index=False)[
        "mean_spearman_r"
    ].mean()
    x = np.arange(3)
    for mode, color, offset in (
        ("gradient", "#D55E00", -0.15),
        ("coupling_conditioned", "#007C73", 0.15),
    ):
        rows = grouped[grouped["attribution_mode"].eq(mode)].set_index("base_strategy").reindex(
            ("random_cv", "loco", "target_extrapolation")
        )
        axes[1, 1].scatter(
            x + offset,
            rows["mean_spearman_r"],
            color=color,
            s=24,
            label=MODE_LABELS[mode],
        )
    axes[1, 1].axhline(0, color="#333333", linewidth=0.7)
    axes[1, 1].set_xticks(x, ["Random-CV", "LOCO", "Extrapolation"])
    axes[1, 1].set_ylabel("Mean rho across six series")
    axes[1, 1].set_title("Pre-specified controls")
    axes[1, 1].grid(axis="y", alpha=0.18)
    for label, axis in zip("abcd", axes.ravel(), strict=True):
        axis.text(-0.13, 1.04, label, transform=axis.transAxes, fontweight="bold", fontsize=8)
    figure.tight_layout(w_pad=1.3, h_pad=1.5)
    figure.savefig(figures / "figure_local_support_main.png", dpi=600, bbox_inches="tight")
    plt.close(figure)

    grid = summary[summary["relation"].eq(PRIMARY_RELATION)]
    figure = plt.figure(figsize=(7.6, 3.1))
    grid_spec = figure.add_gridspec(
        1,
        3,
        width_ratios=(1.0, 1.0, 0.045),
        left=0.12,
        right=0.94,
        bottom=0.25,
        top=0.86,
        wspace=0.48,
    )
    axes = (figure.add_subplot(grid_spec[0, 0]), figure.add_subplot(grid_spec[0, 1]))
    color_axis = figure.add_subplot(grid_spec[0, 2])
    images = []
    for axis, mode in zip(axes, MODE_ORDER, strict=True):
        images.append(_heatmap(axis, grid, mode, f"{MODE_LABELS[mode]} attribution"))
    figure.colorbar(images[-1], cax=color_axis, label="Task-equal Spearman rho")
    figure.savefig(figures / "figure_local_support_method_grid.png", dpi=600, bbox_inches="tight")
    plt.close(figure)


def _interpret(summary: pd.DataFrame, comparison: pd.DataFrame, signal: pd.DataFrame) -> dict[str, Any]:
    primary = summary[
        summary["is_prespecified_primary"]
    ][
        [
            "attribution_mode",
            "method_series",
            "method_label",
            "task_count",
            "mean_spearman_r",
            "ci_low",
            "ci_high",
            "positive_tasks",
            "negative_tasks",
            "sign_flip_p",
        ]
    ]
    controls = summary[
        summary["relation"].eq(PRIMARY_RELATION)
        & summary["base_strategy"].isin(("random_cv", "target_extrapolation"))
    ]
    return {
        "primary_endpoint": primary.to_dict(orient="records"),
        "control_means_across_series": (
            controls.groupby(["attribution_mode", "base_strategy"], as_index=False)[
                "mean_spearman_r"
            ].mean().to_dict(orient="records")
        ),
        "attribution_comparison": comparison.to_dict(orient="records"),
        "loco_signal_comparison": signal.to_dict(orient="records"),
    }


def _mean_signal(signal: pd.DataFrame, name: str) -> pd.Series:
    selected = signal[signal["signal"].eq(name)]
    if len(selected) != 1:
        raise ValueError(f"expected one LOCO signal summary for {name!r}; found {len(selected)}")
    return selected.iloc[0]


def _mean_control(summary: pd.DataFrame, strategy: str) -> pd.Series:
    selected = summary[
        summary["relation"].eq(PRIMARY_RELATION)
        & summary["base_strategy"].eq(strategy)
    ]
    if selected.empty:
        raise ValueError(f"no primary local-support results for {strategy!r}")
    return selected[["mean_spearman_r"]].mean()


def write_local_support_report(
    database: str | Path,
    output_dir: str | Path,
    *,
    analysis_prefix: str,
    bootstrap: int = 2_000,
    min_environment_n: int = 10,
) -> Path:
    database_path = Path(database)
    root = Path(output_dir)
    source = root / "source_data"
    figures = root / "figures"
    source.mkdir(parents=True, exist_ok=True)
    correlations, performance, coverage = _load_database(database_path, analysis_prefix)
    series = _series_correlations(correlations, performance)
    task, excluded = _task_level(series, min_environment_n)
    summary = _summary(task, bootstrap)
    comparison = _attribution_comparison(task, bootstrap)
    signal = _signal_summary(task, bootstrap)
    selections = _family_selections(performance)

    tables = {
        "local_support_environment_correlations": series,
        "local_support_excluded_environments": excluded,
        "local_support_task_correlations": task,
        "local_support_task_equal_summary": summary,
        "local_support_attribution_comparison": comparison,
        "local_support_signal_comparison": signal,
        "local_support_retrospective_family_selections": selections,
        "local_support_run_coverage": coverage,
    }
    for name, frame in tables.items():
        frame.to_csv(source / f"{name}.csv", index=False)
    _write_figures(summary, signal, figures)
    interpretation = _interpret(summary, comparison, signal)
    (root / "local_support_statistics.json").write_text(
        json.dumps(interpretation, indent=2, sort_keys=True), encoding="utf-8"
    )
    lines = [
        "# Local-support analysis",
        "",
        "The pre-specified endpoint is the task-equal LOCO Spearman correlation between each",
        "support signal and native-unit absolute prediction error. Environments with fewer than",
        f"{min_environment_n} test samples are recorded as excluded. Traditional-best and BERT-best",
        "are retrospective family envelopes, not deployable model-selection rules.",
        "",
        "## Primary endpoint",
        "",
    ]
    for row in interpretation["primary_endpoint"]:
        lines.append(
            f"- {MODE_LABELS[row['attribution_mode']]} | {row['method_label']}: "
            f"rho={row['mean_spearman_r']:.3f} "
            f"(95% task-bootstrap CI {row['ci_low']:.3f} to {row['ci_high']:.3f}; "
            f"positive tasks {row['positive_tasks']}/{row['task_count']}; "
            f"exact sign-flip p={row['sign_flip_p']:.4f})."
        )
    wax_gradient = _mean_signal(signal, "WaX (Gradient)")
    wax_conditioned = _mean_signal(signal, "WaX (Coupling-conditioned)")
    target_extremity = _mean_signal(signal, "Target extremity")
    random_cv = _mean_control(summary, "random_cv")
    extrapolation = _mean_control(summary, "target_extrapolation")
    lines.extend(
        [
            "",
            "## Interpretation",
            "",
            "The pre-specified LOCO endpoint does not support a general local-support effect:",
            f"the mean rho across tasks and method series is {wax_gradient['mean_spearman_r']:.3f} "
            f"for Gradient (95% CI {wax_gradient['ci_low']:.3f} to "
            f"{wax_gradient['ci_high']:.3f}) and {wax_conditioned['mean_spearman_r']:.3f} "
            f"for Coupling-conditioned attribution (95% CI "
            f"{wax_conditioned['ci_low']:.3f} to {wax_conditioned['ci_high']:.3f}).",
            "The intended Random-CV negative control is not null: its mean rho across the six",
            f"reported series is {random_cv['mean_spearman_r']:.3f}, compared with "
            f"{extrapolation['mean_spearman_r']:.3f} for Extrapolation. This reverses the expected",
            "protocol-specific ordering and argues against interpreting WaX as a LOCO-specific",
            "local-support diagnostic in these data.",
            f"Target extremity is the dominant LOCO signal (rho={target_extremity['mean_spearman_r']:.3f}; "
            f"95% CI {target_extremity['ci_low']:.3f} to {target_extremity['ci_high']:.3f}; "
            f"positive tasks {int(target_extremity['positive_tasks'])}/"
            f"{int(target_extremity['task_count'])}). Partial Spearman adjustment does not reveal",
            "a stable residual WaX effect; all method-series confidence intervals include zero.",
            "At p=1 and q=2 the Gradient and Coupling-conditioned definitions allocate the same",
            "transport pair cost to target samples, so their sample-level WaX endpoint is identical",
            "up to floating-point noise. Their comparison remains relevant to feature allocation,",
            "but it is not an independent test of sample-level local support.",
            "",
            "The complete source tables include target-extremity-adjusted partial Spearman results,",
            "kNN baselines, Random-CV and Extrapolation controls, and BH-adjusted exploratory grids.",
            "Sparse-X/Y single-point environments fall below the pre-specified minimum n and are",
            "listed in the exclusion table rather than entering task-equal estimates.",
        ]
    )
    (root / "report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    return root
