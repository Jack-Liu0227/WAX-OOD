"""Benchmark preparation preserves row identities and analytic response definitions."""

import numpy as np
import pandas as pd
import yaml

from scripts.data_processing.prepare_set_benchmarks import (
    MATBENCH_CAMPAIGN_TASKS,
    analytic_response,
    prepare_matbench_task,
    stratified_indices,
    synthetic_frame,
)


def test_stratified_sampling_is_deterministic_and_keeps_source_row_order():
    y = np.concatenate([np.zeros(550), np.arange(450, dtype=float)])
    selected = stratified_indices(y, 100, 5)
    assert len(selected) == len(set(selected)) == 100
    assert np.all(np.diff(selected) > 0)
    np.testing.assert_array_equal(selected, stratified_indices(y, 100, 5))
    assert 50 <= np.sum(y[selected] == 0) <= 60
    np.testing.assert_array_equal(stratified_indices(np.arange(50), 100, 5), np.arange(50))


def test_analytic_optima_and_unrelated_synthetic_task_names():
    np.testing.assert_allclose(analytic_response("ackley", np.zeros((1, 2))), [0], atol=1e-12)
    np.testing.assert_allclose(analytic_response("branin", np.array([[-np.pi, 12.275]])),
                               [-0.3978873577], atol=1e-9)
    spec = {"task_id": "Ceramic-Response", "kind": "island_void", "seed": 7,
            "n_samples": 100, "dimensions": 2}
    frame = synthetic_frame(spec)
    assert frame.sample_id.iloc[0] == "Ceramic-Response-000000"
    assert frame.response.iloc[-1] == 50
    assert frame.sample_id.is_unique
    assert frame.shape == (100, 4)


def test_prepare_matbench_composition_task_with_synthetic_data(tmp_path):
    source = tmp_path / "synthetic_oxide.csv"
    formulas = [f"Fe{1 + (i % 3)}O{2 + (i % 2)}Ti{i % 4}" for i in range(25)]
    pd.DataFrame({"composition": formulas, "bandgap": np.linspace(0.5, 4.5, 25)}).to_csv(
        source, index=False
    )
    output_csv = tmp_path / "prepared.csv"
    task_yaml = tmp_path / "task.yaml"
    result = prepare_matbench_task(
        source=source,
        output_csv=output_csv,
        task_yaml=task_yaml,
        task_id="Synthetic-Oxide-Comp",
        input_column="composition",
        target="bandgap",
        representation="composition",
        max_samples=20,
        sampling_seed=11,
        jobs=1,
    )
    assert result == task_yaml
    prepared = pd.read_csv(output_csv)
    assert len(prepared) == 20
    assert prepared["sample_id"].str.startswith("Synthetic-Oxide-Comp-row-").all()
    spec = yaml.safe_load(task_yaml.read_text(encoding="utf-8"))
    assert spec["task_id"] == "Synthetic-Oxide-Comp"
    assert spec["data"]["target"] == "bandgap"
    assert all(role == "composition" for role in spec["data"]["feature_roles"].values())
    assert len({item["task_id"] for item in MATBENCH_CAMPAIGN_TASKS}) == len(MATBENCH_CAMPAIGN_TASKS)
