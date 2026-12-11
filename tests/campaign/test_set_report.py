"""The new set protocol can finish when a new method wins the benchmark."""

import pandas as pd

from scripts.campaign.report import generate_campaign_report


def test_set_report_names_winning_method_and_states_transport_definition(tmp_path):
    (tmp_path / "reported").mkdir()
    metrics = pd.DataFrame([{
        "task_id": "Ceramic-Response", "model_id": "gp", "scenario": "S3", "seed": 1,
        "policy": "set_sa_bo", "normalized_discovery_auc": 0.7, "hidden_discovery_auc": 0.6,
        "restricted_first_top_budget": 5.0, "restricted_first_top_in_cluster_budget": 10.0,
    }])
    manifest = {"protocol": "set_sa_bo", "finished_runs": 1, "expected_runs": 1,
                "seeds": [1], "result_scope": "subset"}
    generate_campaign_report(tmp_path, manifest, metrics, pd.DataFrame(), pd.DataFrame(), pd.DataFrame())
    text = (tmp_path / "diagnostics/campaign_report_zh.md").read_text(encoding="utf-8")
    assert "Full Set-Level SA-BO" in text
    assert "Ceramic-Response" in text
    assert "1-Wasserstein" in text
    assert "0.7000" in text
