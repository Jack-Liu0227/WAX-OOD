from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from PIL import Image, ImageStat

from severity_map.representation_plotting import plot_performance_vs_extrapolation


def _unrelated_performance_inputs() -> tuple[pd.DataFrame, pd.DataFrame]:
    task_metrics = pd.DataFrame(
        {
            "task_id": ["orchard_yield", "river_flow", "canopy_heat", "soil_respiration"],
            "representation_id": [
                "sensor_grid",
                "sensor_grid",
                "spectral_signature",
                "spectral_signature",
            ],
            "pooled_r2": [0.61, 0.73, 0.82, 0.68],
            "pooled_nrmse": [0.59, 0.47, 0.38, 0.52],
            "extrapolation_rx": [1.4, 2.7, 3.2, 1.9],
        }
    )
    correlations = pd.DataFrame(
        {
            "subset": ["all_tasks", "all_tasks"],
            "metric": ["pooled_r2", "pooled_nrmse"],
            "n_tasks": [4, 4],
            "pearson_r": [0.42, -0.38],
            "spearman_rho": [0.40, -0.40],
        }
    )
    return task_metrics, correlations


def _unrelated_styles() -> dict[str, dict[str, str]]:
    return {
        "sensor_grid": {"color": "#3F8F95", "marker": "o", "label": "sensor grid"},
        "spectral_signature": {
            "color": "#7768D2",
            "marker": "s",
            "label": "spectral signature",
        },
    }


def test_performance_plot_is_dataset_agnostic_png_and_600dpi(tmp_path: Path) -> None:
    metrics, correlations = _unrelated_performance_inputs()
    for metric in ("pooled_r2", "pooled_nrmse"):
        output = plot_performance_vs_extrapolation(
            metrics,
            correlations,
            tmp_path / f"{metric}.png",
            metric=metric,
            connected_tasks=("orchard_yield", "river_flow"),
            correlation_subset="all_tasks",
            representation_styles=_unrelated_styles(),
        )
        assert output.stat().st_size > 0
        with Image.open(output) as image:
            assert image.format == "PNG"
            assert all(abs(value - 600) < 1 for value in image.info["dpi"])
            assert ImageStat.Stat(image.convert("L")).var[0] > 1e-6


@pytest.mark.parametrize(
    ("mutation", "match"),
    [
        ("missing_column", "missing columns"),
        ("nonfinite", "must be finite"),
        ("unknown_representation", "unknown performance-plot representation"),
    ],
)
def test_performance_plot_rejects_invalid_scientific_inputs(
    tmp_path: Path,
    mutation: str,
    match: str,
) -> None:
    metrics, correlations = _unrelated_performance_inputs()
    styles = _unrelated_styles()
    if mutation == "missing_column":
        metrics = metrics.drop(columns="extrapolation_rx")
    elif mutation == "nonfinite":
        metrics.loc[0, "pooled_r2"] = np.inf
    elif mutation == "unknown_representation":
        styles = None
    with pytest.raises(ValueError, match=match):
        plot_performance_vs_extrapolation(
            metrics,
            correlations,
            tmp_path / "invalid.png",
            metric="pooled_r2",
            correlation_subset="all_tasks",
            representation_styles=styles,
        )


@pytest.mark.parametrize(
    ("suffix", "dpi"),
    [(".svg", 600), (".png", 300)],
)
def test_performance_plot_requires_explicit_600dpi_png(
    tmp_path: Path,
    suffix: str,
    dpi: int,
) -> None:
    metrics, correlations = _unrelated_performance_inputs()
    with pytest.raises(ValueError, match="600-dpi PNG"):
        plot_performance_vs_extrapolation(
            metrics,
            correlations,
            tmp_path / f"invalid{suffix}",
            metric="pooled_r2",
            correlation_subset="all_tasks",
            representation_styles=_unrelated_styles(),
            dpi=dpi,
        )
