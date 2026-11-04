from __future__ import annotations

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pytest

import scripts.analysis.attribution_stability as sensitivity

ROOT = Path(__file__).resolve().parents[2]
DB_PATH = ROOT / "wax_error_relationship" / "data" / "results.duckdb"


def _toy_result(threshold: float, values: list[float]) -> sensitivity.ThresholdResult:
    feature_contributions = pd.DataFrame(
        {
            "task_id": "toy",
            "task_label": "Toy",
            "threshold": threshold,
            "feature_order": [0, 1, 2],
            "feature_name": ["alpha", "beta", "gamma"],
            "role": ["composition", "processing", "composition"],
            "active": [True, True, True],
            "exclusion_reason": ["", "", ""],
            "feature_wax_relevance": [0.6, 0.3, 0.1],
            "wax_distance": [1.0, 1.0, 1.0],
            "feature_share": [0.6, 0.3, 0.1],
            "contribution_pct": [60.0, 30.0, 10.0],
        }
    )
    sample_rows: list[dict[str, object]] = []
    sample_mass = {
        "alpha": 60.0 / len(values),
        "beta": 30.0 / len(values),
        "gamma": 10.0 / len(values),
    }
    for feature_order, feature in enumerate(("alpha", "beta", "gamma")):
        for sample_index, y_true in enumerate(values):
            direction = -1.0 if (sample_index + feature_order) % 2 else 1.0
            absolute = sample_mass[feature]
            sample_rows.append(
                {
                    "task_id": "toy",
                    "task_label": "Toy",
                    "threshold": threshold,
                    "sample_id": f"sample-{sample_index}",
                    "feature_order": feature_order,
                    "feature_name": feature,
                    "role": "composition",
                    "target": "property",
                    "y_true": y_true,
                    "raw_value": float(sample_index),
                    "scaled_value": float(sample_index),
                    "matched_scaled_value": 0.0,
                    "signed_deviation": direction,
                    "feature_wax_relevance": absolute / 100.0,
                    "global_feature_wax_relevance": sample_mass[feature] / 100.0,
                    "wax_distance": 1.0,
                    "absolute_contribution_pct": absolute,
                    "signed_contribution_pct": direction * absolute,
                }
            )
    membership = pd.DataFrame(
        {
            "task_id": "toy",
            "task_label": "Toy",
            "threshold": threshold,
            "sample_id": [f"sample-{index}" for index in range(len(values))],
            "ID": [f"sample-{index}" for index in range(len(values))],
            "source_order": np.arange(len(values)),
            "y_true": values,
            "partition": "test_high",
        }
    )
    return sensitivity.ThresholdResult(
        task_id="toy",
        task_label="Toy",
        target="property",
        threshold=threshold,
        train_count=20 - len(values),
        test_count=len(values),
        wax_distance=1.0,
        feature_contributions=feature_contributions,
        sample_contributions=pd.DataFrame.from_records(sample_rows),
        split_membership=membership,
    )


def test_threshold_parsing_and_filename_contract() -> None:
    assert sensitivity.parse_thresholds("0.05, 0.10,0.15,0.20") == (0.05, 0.1, 0.15, 0.2)
    assert sensitivity.threshold_key(0.05) == "top_05"
    with pytest.raises(ValueError, match="duplicates"):
        sensitivity.parse_thresholds("0.05,0.05")
    with pytest.raises(ValueError, match="ascending"):
        sensitivity.parse_thresholds("0.10,0.05")
    with pytest.raises(ValueError, match="whole percentages"):
        sensitivity.threshold_key(0.055)


def test_high_tail_splits_are_independent_nested_and_stable() -> None:
    frame = pd.DataFrame(
        {
            "ID": [f"row-{index}" for index in range(20)],
            "sample_id": [f"row-{index}" for index in range(20)],
            "source_order": np.arange(20),
            "target": [*range(18), 18, 18],
        }
    )
    previous: set[str] = set()
    for threshold, expected_count in zip(sensitivity.DEFAULT_THRESHOLDS, (1, 2, 3, 4)):
        train, test, membership = sensitivity.build_high_tail_split(frame, "target", threshold)
        current = set(test["sample_id"])
        assert len(test) == expected_count
        assert len(train) == 20 - expected_count
        assert previous.issubset(current)
        assert membership["partition"].eq("test_high").sum() == expected_count
        assert train["target"].max() <= test["target"].min()
        previous = current


def test_plot_preparation_conserves_mass_and_uses_common_scales() -> None:
    results = [
        _toy_result(0.05, [9.5, 10.0]),
        _toy_result(0.1, [9.0, 9.5, 10.0]),
        _toy_result(0.15, [8.5, 9.0, 9.5, 10.0]),
        _toy_result(0.2, [8.0, 8.5, 9.0, 9.5, 10.0]),
    ]
    scales = sensitivity.prepare_task_plot_data(results, feature_limit=2)
    assert scales.color_min == 8.0
    assert scales.color_max == 10.0
    assert len(scales.histogram_edges) >= 6
    assert scales.beeswarm_clip > 0.0
    for result in results:
        assert result.displayed_features is not None
        assert result.beeswarm is not None
        assert result.target_distribution is not None
        assert result.displayed_features["contribution_pct"].sum() == pytest.approx(100.0)
        assert result.sample_contributions["absolute_contribution_pct"].sum() == pytest.approx(
            100.0
        )
        assert set(result.beeswarm["feature_name"]) == {"alpha", "beta", "gamma"}
        assert set(result.beeswarm.loc[result.beeswarm["displayed"], "feature_name"]) == {
            "alpha",
            "beta",
        }
        assert result.beeswarm["absolute_contribution_pct"].sum() == pytest.approx(100.0)
        assert result.beeswarm.loc[~result.beeswarm["displayed"], "plot_y"].isna().all()
        assert result.beeswarm["y_true"].notna().all()
        assert result.target_median == pytest.approx(np.median(result.split_membership["y_true"]))
        assert result.kde_status == "ok"
        assert result.kde_integral == pytest.approx(1.0, abs=0.01)


def test_kde_fallback_records_insufficient_unique_values() -> None:
    result = _toy_result(0.05, [10.0, 10.0])
    scales = sensitivity.prepare_task_plot_data([result], feature_limit=2)
    assert scales.distribution_y_max > 0.0
    assert result.kde_status == "insufficient_unique_values"
    assert result.target_peak is None
    assert result.kde_integral is None
    assert not result.target_distribution["record_type"].eq("kde").any()


def test_variance_excluded_feature_is_explicit_and_not_plotted() -> None:
    spec = sensitivity.TaskSpec(
        task_id="toy",
        task_label="Toy",
        alloy_type="toy",
        target="target",
        random_state=42,
        raw_path=Path("unused.csv"),
        manifest_path=Path("unused.json"),
        feature_names=("varying", "constant"),
        feature_roles={"varying": "composition", "constant": "processing"},
        existing_test_ids=frozenset(),
        source_sha256="unused",
    )
    frame = pd.DataFrame(
        {
            "ID": [f"row-{index}" for index in range(10)],
            "sample_id": [f"row-{index}" for index in range(10)],
            "source_order": np.arange(10),
            "target": np.arange(10, dtype=float),
            "varying": np.arange(10, dtype=float),
            "constant": np.ones(10),
        }
    )
    with pytest.warns(UserWarning, match="variance policy"):
        result = sensitivity.compute_threshold_result(spec, frame, 0.2)
    constant = result.feature_contributions.set_index("feature_name").loc["constant"]
    assert bool(constant["active"]) is False
    assert constant["exclusion_reason"] == "zero_variance"
    assert constant["contribution_pct"] == pytest.approx(0.0)
    assert set(result.sample_contributions["feature_name"]) == {"varying"}
    assert result.sample_contributions["absolute_contribution_pct"].sum() == pytest.approx(100.0)


def test_render_and_export_are_png_only(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    result = _toy_result(0.2, [8.0, 8.5, 9.0, 9.5, 10.0])
    scales = sensitivity.prepare_task_plot_data([result], feature_limit=2)
    bundle = sensitivity.SensitivityBundle(
        thresholds=(0.2,),
        results={("toy", 0.2): result},
        scales={"toy": scales},
        summary=pd.DataFrame([{"task_id": "toy", "threshold": 0.2}]),
        audit_20pct={"performed": False, "tasks": []},
        settings={"thresholds": [0.2]},
    )
    monkeypatch.setattr(sensitivity, "TASK_ORDER", ("toy",))
    outputs = sensitivity.export_sensitivity_bundle(bundle, tmp_path, dpi=600)
    png = tmp_path / "figures" / "toy" / "figure_toy_top_20_wax_attribution.png"
    assert png.is_file()
    assert png in outputs
    assert not any(
        path.suffix.lower() in {".pdf", ".svg", ".tif", ".tiff", ".eps"} for path in outputs
    )
    manifest = json.loads((tmp_path / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["figure_count"] == 1
    figure = sensitivity.render_threshold_figure(result, scales)
    try:
        assert np.allclose(figure.get_size_inches(), [183 / 25.4, 100 / 25.4])
        labels = [
            text.get_text()
            for axis in figure.axes
            for text in axis.texts
            if text.get_text() in set("abc")
        ]
        assert labels == list("abc")
    finally:
        plt.close(figure)
