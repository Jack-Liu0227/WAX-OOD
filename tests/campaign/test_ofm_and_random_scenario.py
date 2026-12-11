"""Contract tests for structure (OFM) feature roles and the random ID control scenario."""

from __future__ import annotations

from dataclasses import replace

import numpy as np
import pandas as pd

from campaign import CampaignSettings, initial_indices, make_cases, prepare_data, simulate
from campaign.evaluation import coverage_table, evaluate_campaign, hypothesis_tests


def _synthetic_structure_frame(n: int = 80) -> tuple[pd.DataFrame, dict]:
    rng = np.random.default_rng(123)
    x = rng.normal(size=(n, 6))
    y = 2.0 * x[:, 0] - 0.8 * x[:, 1] + 0.2 * rng.normal(size=n)
    cols = [f"ofm_{i:04d}" for i in range(6)]
    frame = pd.DataFrame(x, columns=cols)
    frame.insert(0, "sample_id", [f"crystal-{i:04d}" for i in range(n)])
    frame["structure_sha256"] = [f"sha-{i:04d}" for i in range(n)]
    frame["band_gap"] = y
    spec = {
        "id_column": "sample_id",
        "target": "band_gap",
        "property_columns": ["band_gap"],
        "feature_roles": dict.fromkeys(cols, "structure"),
        "identity_columns": [*cols, "structure_sha256"],
        "top_fraction": 0.05,
        "high_quantile": 0.80,
        "clusters": {"count": 5, "seed": 42, "n_init": 10},
    }
    return frame, spec


def test_structure_role_and_random_scenario_prepare_and_simulate() -> None:
    frame, spec = _synthetic_structure_frame()
    data = prepare_data(frame, spec)
    cases, skipped = make_cases(data, batch_size=5, scenarios=("random", "S1", "S2", "S3"))
    assert skipped == [] or all(item["scenario"] in {"S2", "S3"} for item in skipped)
    assert cases[0] == {"case": "random_split", "scenario": "random", "hidden_cluster": None}
    assert any(item["scenario"] == "S1" for item in cases)

    rand_case = cases[0]
    s1_case = next(item for item in cases if item["scenario"] == "S1")
    rand_initial = initial_indices(data, rand_case, seed=1, initial_fraction=0.30)
    s1_initial = initial_indices(data, s1_case, seed=1, initial_fraction=0.30)

    # Random scenario may draw above P80 while never including global Top samples in L0.
    assert not data.top[rand_initial].any()
    assert len(rand_initial) > len(s1_initial)
    assert data.high[rand_initial].any()
    assert not data.high[s1_initial].any()

    settings = CampaignSettings(batch_size=5, rounds=2, initial_fraction=0.30)
    rounds_list, selections_list = [], []
    for seed in range(1, 6):
        init = initial_indices(data, rand_case, seed=seed, initial_fraction=0.30)
        for policy in ("ei", "set_sa_bo"):
            res = simulate(
                data,
                init,
                case=rand_case,
                seed=seed,
                policy_name=policy,
                model_spec={"name": "rf", "parameters": {"n_estimators": 10, "max_depth": 3}},
                settings=settings,
                set_protocol=True,
                record_scores=False,
            )
            rounds_list.append(res.rounds.assign(task_id="Crystal-Gap", model_id="rf"))
            selections_list.append(res.selections.assign(task_id="Crystal-Gap", model_id="rf"))

    rounds_df = pd.concat(rounds_list, ignore_index=True)
    selections_df = pd.concat(selections_list, ignore_index=True)
    metrics = evaluate_campaign(rounds_df, selections_df)
    _, annotated = coverage_table(selections_df)
    tests = hypothesis_tests(metrics, annotated)
    id_tests = tests.loc[tests.scenario.eq("random")]
    assert not id_tests.empty
    assert set(id_tests.hypothesis) == {"ID_control"}
    assert set(id_tests.endpoint) == {"normalized_discovery_auc", "restricted_first_top_budget"}


def test_make_cases_skips_dominant_cluster_with_insufficient_outside_pool() -> None:
    frame, spec = _synthetic_structure_frame(n=60)
    data = prepare_data(frame, spec)
    dominant_clusters = np.zeros(len(data.ids), dtype=int)
    dominant_clusters[:4] = [1, 2, 3, 4]
    altered = replace(data, clusters=dominant_clusters)
    cases, skipped = make_cases(
        altered, batch_size=5, scenarios=("random", "S1", "S2", "S3"),
        initial_fraction=0.30, min_samples=5,
    )
    assert [c["case"] for c in cases] == ["random_split", "S1_top20"]
    assert any(item["reason"] == "insufficient_eligible_outside_cluster" for item in skipped)

    balanced = replace(data, clusters=np.repeat(np.arange(5), len(data.ids) // 5))
    cases_hi, skipped_hi = make_cases(
        balanced, batch_size=5, scenarios=("S2", "S3"),
        initial_fraction=0.30, min_samples=5, min_initial_samples=18,
    )
    assert cases_hi == []
    assert any(item["reason"] == "insufficient_eligible_outside_cluster" for item in skipped_hi)
