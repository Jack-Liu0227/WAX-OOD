"""Synthetic contract tests for per-strategy residual and prediction-width control charts."""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import pytest
from PIL import Image

from scripts.campaign.plot_iteration_residual_width import (
    Z_90,
    generate_iteration_residual_width,
)


def _synthetic_selections(tmp_path: Path) -> Path:
    campaign = tmp_path / "synthetic_campaign"
    (campaign / "data").mkdir(parents=True)
    rows: list[dict] = []
    # Two unrelated synthetic tasks, two policies, two models, two scenarios, three seeds
    for task_id, base_scale in (("Ceramic-Modulus", 10.0), ("Polymer-Conductivity", 1.0)):
        for policy in ("ei", "set_sa_bo"):
            for model_id in ("surrogate_a", "surrogate_b"):
                for scenario in ("random", "S1"):
                    for seed in (1, 2, 3):
                        # Seed 2 gets coverage closest to the 3-seed average
                        for round_idx in (1, 2, 3):
                            batch_size = 5 if round_idx < 3 else 3
                            for rank in range(1, batch_size + 1):
                                sample_id = f"{task_id[:3]}_{seed}_{round_idx}_{rank}"
                                mu = 100.0 + round_idx
                                sigma_raw = base_scale * (0.6 if model_id == "surrogate_a" else 1.2)
                                bias = 0.2 * base_scale if policy == "set_sa_bo" else 0.0
                                mu_used = mu + bias
                                if policy == "set_sa_bo":
                                    cal_lo = mu_used - 2.2 * sigma_raw
                                    # Add one huge spike in round 2 rank 1 of Polymer-Conductivity
                                    spike = (
                                        500.0
                                        if (
                                            task_id == "Polymer-Conductivity"
                                            and round_idx == 2
                                            and rank == 1
                                        )
                                        else 1.0
                                    )
                                    cal_hi = mu_used + 2.4 * sigma_raw * spike
                                else:
                                    cal_lo = mu - Z_90 * sigma_raw
                                    cal_hi = mu + Z_90 * sigma_raw

                                # Make seed 1 miss almost everything, seed 2 moderate, seed 3 hit all
                                if seed == 1:
                                    actual_y = mu + 3.0 * sigma_raw
                                elif seed == 2:
                                    actual_y = mu + (2.0 * sigma_raw if rank == 1 else 0.4 * sigma_raw)
                                else:
                                    actual_y = mu + 0.3 * sigma_raw

                                covered_90 = bool(cal_lo <= actual_y <= cal_hi)
                                outside_2sigma = bool(abs(actual_y - mu) > 2.0 * sigma_raw)
                                rows.append(
                                    {
                                        "task_id": task_id,
                                        "model_id": model_id,
                                        "scenario": scenario,
                                        "case": f"{scenario}_case",
                                        "seed": seed,
                                        "policy": policy,
                                        "round": round_idx,
                                        "batch_rank": rank,
                                        "sample_id": sample_id,
                                        "actual_y": actual_y,
                                        "mu": mu,
                                        "mu_used": mu_used,
                                        "bias_correction": bias,
                                        "sigma_raw": sigma_raw,
                                        "sigma_used": sigma_raw,
                                        "interval_low": cal_lo,
                                        "interval_high": cal_hi,
                                        "interval_width": cal_hi - cal_lo,
                                        "normalized_interval_width": (cal_hi - cal_lo) / base_scale,
                                        "target_denominator": base_scale,
                                        "covered_90": covered_90,
                                        "outside_2sigma": outside_2sigma,
                                    }
                                )
    pd.DataFrame(rows).to_csv(campaign / "data" / "selections.csv", index=False)
    (campaign / "manifest.json").write_text(json.dumps({"status": "complete"}), encoding="utf-8")
    return campaign


def test_generates_per_strategy_folders_tables_and_pngs(tmp_path):
    campaign = _synthetic_selections(tmp_path)
    out_dir = tmp_path / "iteration_residual_width"

    manifest = generate_iteration_residual_width(
        campaign,
        out_dir,
        config_path=tmp_path / "nonexistent_matrix.yaml",
        jobs=1,
        chunksize=50,
    )

    assert manifest["status"] == "complete"
    assert manifest["figures_count"] == 4
    assert [item["policy"] for item in manifest["policies"]] == ["ei", "set_sa_bo"]
    assert {item["task_id"] for item in manifest["tasks"]} == {
        "Ceramic-Modulus",
        "Polymer-Conductivity",
    }

    reps = pd.read_csv(out_dir / "data" / "representative_replicates.csv")
    assert len(reps) == 2 * 2 * 2 * 2
    assert (reps["n_total"] == 13).all()
    assert (reps["seed"] == 2).all()
    # Weighted miss counts reflect partial final batch of size 3 (total 13 experiments)
    ei_rep = reps[(reps["policy"] == "ei") & (reps["model_id"] == "surrogate_a")].iloc[0]
    assert ei_rep["rep_raw_missed"] == 3
    assert ei_rep["rep_cal_missed"] == 3

    for policy in ("ei", "set_sa_bo"):
        strat_dir = out_dir / "strategies" / policy
        assert (strat_dir / "data" / "representative_75points.csv").is_file()
        assert (strat_dir / "data" / "round_summary_20seeds.csv").is_file()
        pts = pd.read_csv(strat_dir / "data" / "representative_75points.csv")
        assert len(pts) == 2 * 2 * 2 * 13
        for task_id in ("Ceramic-Modulus", "Polymer-Conductivity"):
            png = strat_dir / "figures" / f"{task_id}.png"
            assert png.is_file()
            with Image.open(png) as image:
                assert image.format == "PNG"
                assert min(image.info.get("dpi", (0, 0))) >= 599

    non_png = [
        p
        for p in out_dir.rglob("*")
        if p.is_file() and p.suffix.lower() in {".pdf", ".svg", ".tif", ".tiff", ".eps"}
    ]
    assert non_png == []


def test_rejects_writing_inside_source_campaign(tmp_path):
    campaign = _synthetic_selections(tmp_path)
    with pytest.raises(ValueError, match="source campaign bundle"):
        generate_iteration_residual_width(campaign, campaign / "nested", jobs=1)
