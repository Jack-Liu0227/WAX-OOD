"""Protocol integrity tests asserting strict data isolation and auditability."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from threadpoolctl import threadpool_limits

from campaign import (
    CampaignSettings,
        initial_indices,
    make_cases,
    prepare_data,
    simulate,
)


@pytest.fixture
def ti_data():
    raw_path = "datasets/Ti_alloys/titanium.csv"
    raw_df = pd.read_csv(raw_path)
    spec = {
        "id_column": "ID",
        "target": "UTS(MPa)",
        "property_columns": ["UTS(MPa)", "El(%)"],
        "feature_roles": {
            "Al(wt%)": "composition",
            "Cr(wt%)": "composition",
            "Fe(wt%)": "composition",
            "Mo(wt%)": "composition",
            "Nb(wt%)": "composition",
            "Sn(wt%)": "composition",
            "Ti(wt%)": "composition",
            "V(wt%)": "composition",
            "Zr(wt%)": "composition",
            "Solution Temperature(℃)": "processing",
            "Solution Time(h)": "processing",
            "Aging Temperature(℃)": "processing",
            "Aging Time(h)": "processing",
            "Thermo-Mechanical Treatment Temperature(℃)": "processing",
            "Deformation(%)": "processing",
        },
        "identity_columns": [
            "Al(wt%)",
            "Cr(wt%)",
            "Fe(wt%)",
            "Mo(wt%)",
            "Nb(wt%)",
            "Sn(wt%)",
            "Ti(wt%)",
            "V(wt%)",
            "Zr(wt%)",
            "Solution Temperature(℃)",
            "Solution Time(h)",
            "Aging Temperature(℃)",
            "Aging Time(h)",
            "Thermo-Mechanical Treatment Temperature(℃)",
            "Deformation(%)",
            "Processing_Description",
        ],
        "top_fraction": 0.05,
        "high_quantile": 0.80,
        "clusters": {"count": 5, "seed": 42, "n_init": 10},
    }
    with threadpool_limits(limits=1):
        return prepare_data(raw_df, spec)


def test_ti_dataset_integrity(ti_data):
    # Titanium dataset has 233 unique records
    assert len(ti_data.ids) == 233
    # Top 5% of 233 is ceil(0.05 * 233) = 12
    assert int(ti_data.top.sum()) == 12
    # High threshold is 80th percentile
    assert int(ti_data.high.sum()) == int(np.sum(ti_data.targets >= ti_data.high_threshold))


def test_ti_cases_and_cluster_eligibility(ti_data):
    cases, _skipped = make_cases(ti_data, batch_size=5, scenarios=("S1", "S2", "S3"))
    # Check that S2 cases only hide clusters with >= 2*b samples and >= 1 top alloy
    for case in cases:
        if case["scenario"] in ("S2", "S3"):
            c = case["hidden_cluster"]
            cluster_size = np.sum(ti_data.clusters == c)
            assert cluster_size >= 10
            assert np.any(ti_data.top & (ti_data.clusters == c))


def test_label_isolation_in_closed_loop(ti_data, monkeypatch):
    case = {"case": "S1_top20", "scenario": "S1", "hidden_cluster": None}
    settings = CampaignSettings(
        batch_size=5,
        rounds=2,
        initial_fraction=0.30,
        pool_budget_fraction=0.50,
        neighbors=5,
    )
    initial = initial_indices(ti_data, case, seed=1, initial_fraction=0.30)
    model_spec = {"name": "rf", "parameters": {"n_estimators": 8, "max_depth": 3}}

    # Verify that fit_model is called exclusively with labelled IDs
    import campaign.engine as campaign_engine
    original_fit = campaign_engine.fit_model
    trained_sets = []

    def tracking_fit(spec, x, y, *, sample_ids, seed):
        trained_sets.append(set(sample_ids))
        return original_fit(spec, x, y, sample_ids=sample_ids, seed=seed)

    monkeypatch.setattr(campaign_engine, "fit_model", tracking_fit)

    result = simulate(
        ti_data,
        initial,
        case=case,
        seed=1,
        policy_name="state_aware",
        model_spec=model_spec,
        settings=settings,
        record_scores=True,
    )

    # Round 1 training set must exactly equal initial labelled set
    assert trained_sets[0] == set(ti_data.ids[initial])
    # Round 2 training set must equal initial + round 1 selections
    round_1_picks = set(result.selections.loc[result.selections["round"] == 1, "sample_id"])
    assert trained_sets[1] == set(ti_data.ids[initial]) | round_1_picks

    # Check that candidates score frame has no target leakage
    assert "actual_y" not in result.candidate_scores.columns

    # Audit training hashes
    for _, batch in result.selections.groupby("round"):
        expected_hash = batch.iloc[0]["train_ids_sha256"]
        # Must match
        assert batch["train_ids_sha256"].eq(expected_hash).all()
