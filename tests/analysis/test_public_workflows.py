from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import yaml

from scripts.analysis.attribution import feature_pattern_descriptors
from scripts.analysis.run import analyze
from scripts.data_processing import OODSplitConfig, split_ood
from scripts.data_processing.representations import _representation_cache_path
from scripts.reproduce._pipeline import compare_csv

ROOT = Path(__file__).resolve().parents[2]


def test_unrelated_dataset_features_and_roles_control_the_split() -> None:
    rng = np.random.default_rng(8)
    frame = pd.DataFrame(
        {
            "ID": [f"batch-{i}" for i in range(30)],
            "porosity": rng.uniform(size=30),
            "residence": rng.normal(size=30),
            "permeability": rng.normal(size=30),
            "excluded_assay": rng.normal(size=30),
        }
    )
    config = OODSplitConfig(
        strategy="loco",
        target_col="permeability",
        loco_cluster_count=3,
        feature_columns=("porosity", "residence"),
        feature_roles={"porosity": "geometry", "residence": "process"},
    )
    folds = split_ood(frame, config)
    for fold in folds:
        assert fold.split.summary["x_space_feature_columns"] == ["porosity", "residence"]
        assert not set(fold.split.train_df.ID).intersection(fold.split.test_df.ID)


def test_raw_analysis_preserves_scientific_mass_and_sample_ids(tmp_path: Path) -> None:
    for side, ids, values in [
        ("train", ["a-001", "a-002", "a-003"], [0.0, 1.0, 2.0]),
        ("test", ["b-001", "b-002"], [3.0, 4.0]),
    ]:
        pd.DataFrame(
            {"ID": ids, "porosity": values, "permeability": np.array(values) * 3 + 2}
        ).to_csv(tmp_path / f"{side}.csv", index=False)
    spec = {
        "task_id": "membrane-flow",
        "dataset": "unrelated_membranes",
        "target": "permeability",
        "features": {"porosity": "geometry"},
        "train": "train.csv",
        "test": "test.csv",
    }
    path = tmp_path / "spec.yaml"
    path.write_text(yaml.safe_dump(spec), encoding="utf-8")
    result = analyze(path, tmp_path / "result", ROOT / "configs/wax.yaml")
    samples = pd.read_csv(tmp_path / "result/sample_contributions.csv")
    assert result["distance"] > 0
    assert samples.sample_wax_relevance.sum() == pytest.approx(result["distance"])
    assert set(samples.sample_id) == {"b-001", "b-002"}
    pd.DataFrame({"ID": ["a-001"], "porosity": [3.0], "permeability": [8.0]}).to_csv(
        tmp_path / "test.csv", index=False
    )
    with pytest.raises(ValueError, match="overlap"):
        analyze(path, tmp_path / "invalid", ROOT / "configs/wax.yaml")


def test_feature_descriptors_match_released_independent_records() -> None:
    features = pd.read_csv(
        ROOT / "Model_Results/v1/support/framework/panel_c_feature_contributions.csv"
    )
    descriptors = feature_pattern_descriptors(features, baseline_strategy="random_cv")
    expected = pd.read_csv(ROOT / "Model_Results/v1/support/framework/model_runs_raw_nrmse.csv")
    keys = ["task_id", "base_strategy", "fold_label"]
    fields = ["pattern_distance", "hhi", "top1_share", "composition_share"]
    expected = expected[keys + fields].drop_duplicates(keys)
    joined = descriptors.merge(expected, on=keys, validate="one_to_one", suffixes=("_new", "_ref"))
    assert len(joined) == len(expected)
    for field in fields:
        np.testing.assert_allclose(
            joined[field + "_new"], joined[field + "_ref"], rtol=1e-12, atol=1e-12
        )


def test_csv_identity_is_exact_even_when_numeric_cells_match(tmp_path: Path) -> None:
    expected = tmp_path / "expected.csv"
    actual = tmp_path / "actual.csv"
    expected.write_text("sample_id,value\n001,2.0\n", encoding="utf-8")
    actual.write_text("sample_id,value\n1,2.000000000001\n", encoding="utf-8")
    with pytest.raises(ValueError, match="CSV value mismatch"):
        compare_csv(actual, expected, contract={"numeric_columns": [1]})
    actual.write_text("sample_id,value\n001,2.000000000001\n", encoding="utf-8")
    assert compare_csv(actual, expected, contract={"numeric_columns": [1]})["status"] == "pass"


def test_representation_cache_identity_includes_sample_order(tmp_path: Path) -> None:
    frame = pd.DataFrame({"ID": ["001", "002"], "structure": ["same", "same"]})
    args = {
        "cache_dir": tmp_path,
        "backend": "composition",
        "structure_column": "structure",
        "text_column": "text",
        "random_state": 42,
        "pca_components": 20,
        "text_model": "unused",
    }
    assert _representation_cache_path(frame, **args) != _representation_cache_path(
        frame.iloc[::-1], **args
    )


def test_missing_derivation_cannot_pass_using_the_reference_copy(tmp_path: Path) -> None:
    import json

    from scripts._shared.contracts import InputBundle
    from scripts._shared.io import sha256
    from scripts.reproduce._pipeline import reproduce

    inputs = tmp_path / "inputs"
    table = inputs / "reference/Demo/source_data/result.csv"
    table.parent.mkdir(parents=True)
    table.write_text("sample_id,value\na,2\n", encoding="utf-8")
    (inputs / "manifest.json").write_text(
        json.dumps(
            {
                "schema_version": 1,
                "files": [
                    {
                        "path": table.relative_to(inputs).as_posix(),
                        "sha256": sha256(table),
                        "size_bytes": table.stat().st_size,
                    }
                ],
            }
        )
    )
    renderer = tmp_path / "render.py"
    renderer.write_text('raise AssertionError("must not render")\n')
    config = tmp_path / "config.yaml"
    config.write_text("figure_id: Demo\n")
    with pytest.raises(ValueError, match="Missing or unexpected derived tables"):
        reproduce(
            bundle=InputBundle(inputs),
            figures=["Demo"],
            output=tmp_path / "result",
            renderers={"Demo": renderer},
            configurations={"Demo": config},
            derive=lambda *args: {},
            table_specs={"Demo": {"result.csv": {"mode": "derived", "numeric_columns": [1]}}},
        )
