"""Export self-contained Figure, FigureS, Table, and TableS packages for SA-BO v12/v13."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy.stats import t, wilcoxon

from campaign.naming import method_label
from scripts._shared.io import atomic_json, sha256
from scripts.campaign._manuscript_plot_templates import FIGURE_TEMPLATES, GENERIC_TABLE_SCRIPT
from scripts.campaign.figure_data import STRATEGY_POLICIES, resolve_policies
from scripts.campaign.manuscript_package_io import (
    package_figure_bundle,
    package_table_bundle,
)

DEFAULT_CAMPAIGN = Path("output/campaign/strategy_comparison")
DEFAULT_FIGURES = Path("output/paper/set_sa_bo")
DEFAULT_FIXED_POOL = Path("output/campaign/fixed_pool")
DEFAULT_OUT = Path("output/campaign/manuscript_SA_BO")

ALLOY_ORIGINAL_TASKS = [
    "Ti-UTS", "Steel-UTS", "Al-UTS", "Ti-El", "Steel-El", "Matbench Steel-YS",
]
BOOTSTRAP_SEED = 20261205
BOOTSTRAP_REPEATS = 10000


def _bh_adjust(p_values: np.ndarray) -> np.ndarray:
    order = np.argsort(p_values, kind="stable")
    adjusted = np.minimum.accumulate(
        (p_values[order] * len(p_values) / np.arange(1, len(p_values) + 1))[::-1]
    )[::-1]
    result = np.empty(len(p_values), dtype=float)
    result[order] = np.minimum(adjusted, 1.0)
    return result


def _seed_mean_ci(values: pd.Series) -> tuple[float, float, float]:
    arr = values.dropna().astype(float)
    mean = float(arr.mean())
    half = float(t.ppf(0.975, len(arr) - 1) * arr.std(ddof=1) / np.sqrt(len(arr)))
    return mean, mean - half, mean + half


def _bootstrap_ci(differences: np.ndarray, key: list[Any]) -> tuple[float, float]:
    salt = int(hashlib.sha256(json.dumps(key, ensure_ascii=True).encode()).hexdigest()[:8], 16)
    rng = np.random.default_rng(BOOTSTRAP_SEED + salt)
    boot = rng.choice(differences, size=(BOOTSTRAP_REPEATS, len(differences))).mean(1)
    return float(np.quantile(boot, 0.025)), float(np.quantile(boot, 0.975))


def _load_validated_sources(campaign: Path) -> dict[str, Any]:
    manifest_path = campaign / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if manifest.get("status") != "complete" or manifest["finished_runs"] != manifest["expected_runs"]:
        raise ValueError("Campaign bundle must be complete before exporting manuscript packages")
    required = [
        "diagnostics/metrics.csv",
        "diagnostics/frontier_coverage.csv",
        "diagnostics/hypothesis_tests.csv",
        "diagnostics/skill_monitor.csv",
        "diagnostics/internal_split_audit.csv",
    ]
    for rel in required:
        full = campaign / rel
        if sha256(full) != manifest["artifacts_sha256"][rel]:
            raise ValueError(f"Hash mismatch for {full}")
    cal_dir = campaign / "reported/calibration_comparison"
    cal_manifest = json.loads((cal_dir / "manifest.json").read_text(encoding="utf-8"))
    if cal_manifest.get("status") != "complete":
        raise ValueError("Calibration comparison bundle must be complete")
    return {
        "manifest": manifest,
        "manifest_path": manifest_path,
        "cal_manifest": cal_manifest,
        "cal_dir": cal_dir,
        "metrics": pd.read_csv(campaign / "diagnostics/metrics.csv"),
        "coverage": pd.read_csv(campaign / "diagnostics/frontier_coverage.csv"),
        "tests": pd.read_csv(campaign / "diagnostics/hypothesis_tests.csv"),
        "skill": pd.read_csv(campaign / "diagnostics/skill_monitor.csv"),
        "audit": pd.read_csv(campaign / "diagnostics/internal_split_audit.csv"),
        "disc_summary": pd.read_csv(cal_dir / "discovery_summary.csv"),
        "disc_curves": pd.read_csv(cal_dir / "discovery_curves.csv"),
        "paired_cal": pd.read_csv(cal_dir / "paired_discovery_summary.csv"),
        "pred_summary": pd.read_csv(cal_dir / "selected_prediction_summary.csv"),
        "slope_summary": pd.read_csv(cal_dir / "slope_summary.csv"),
    }


def _compute_table_5(src: dict[str, Any]) -> tuple[pd.DataFrame, dict[str, Any]]:
    metrics = src["metrics"].copy()
    metrics["top5_recall_pct"] = 100.0 * metrics["top_found"] / metrics["top_total"]
    coverage = src["coverage"].loc[src["coverage"]["axis"].eq("realized_r_y")].copy()
    policies = resolve_policies(metrics, STRATEGY_POLICIES)

    id_cells = metrics.loc[metrics["scenario"].eq("random")].groupby(
        ["task_id", "model_id", "seed", "policy"], observed=True
    )["normalized_discovery_auc"].mean().reset_index()
    ood_raw = metrics.loc[metrics["scenario"].ne("random")]
    ood_cells = ood_raw.groupby(
        ["task_id", "model_id", "scenario", "seed", "policy"], observed=True
    )[["normalized_discovery_auc", "top5_recall_pct"]].mean().reset_index()

    ei_cells = ood_cells.loc[ood_cells["policy"].eq("ei")].set_index(
        ["task_id", "model_id", "scenario", "seed"]
    )["normalized_discovery_auc"]
    all_cells = metrics.groupby(
        ["task_id", "model_id", "scenario", "seed", "policy"], observed=True
    )["normalized_discovery_auc"].mean().reset_index()
    ei_all = all_cells.loc[all_cells["policy"].eq("ei")].set_index(
        ["task_id", "model_id", "scenario", "seed"]
    )["normalized_discovery_auc"]

    rows = []
    for pol in policies:
        id_seed = id_cells.loc[id_cells["policy"].eq(pol)].groupby("seed")["normalized_discovery_auc"].mean()
        id_m, id_lo, id_hi = _seed_mean_ci(id_seed)

        ood_p = ood_cells.loc[ood_cells["policy"].eq(pol)]
        ood_seed = ood_p.groupby("seed")["normalized_discovery_auc"].mean()
        ood_m, ood_lo, ood_hi = _seed_mean_ci(ood_seed)

        rec_seed = ood_p.groupby("seed")["top5_recall_pct"].mean()
        rec_m, rec_lo, rec_hi = _seed_mean_ci(rec_seed)

        cb_ood = ood_p.loc[ood_p["model_id"].eq("catboost_ensemble")].groupby("seed")["normalized_discovery_auc"].mean().mean()
        rf_ood = ood_p.loc[ood_p["model_id"].eq("rf")].groupby("seed")["normalized_discovery_auc"].mean().mean()

        cov_p = coverage.loc[coverage["policy"].eq(pol)]
        cov_m = 100.0 * float(cov_p["coverage_90"].mean())
        width_m = float(cov_p["normalized_mean_width"].mean())
        bins_ok = int(cov_p["in_85_95_band"].sum())

        if pol == "ei":
            wins_all, wins_ood = 0, 0
        else:
            p_all = all_cells.loc[all_cells["policy"].eq(pol)].set_index(["task_id", "model_id", "scenario", "seed"])["normalized_discovery_auc"]
            wins_all = int((p_all - ei_all).groupby(level=[0, 1, 2]).mean().gt(0).sum())
            p_ood = ood_p.set_index(["task_id", "model_id", "scenario", "seed"])["normalized_discovery_auc"]
            wins_ood = int((p_ood - ei_cells).groupby(level=[0, 1, 2]).mean().gt(0).sum())

        rows.append({
            "policy": pol,
            "method_name": method_label(pol),
            "id_auc_mean": id_m,
            "id_auc_ci95_low": id_lo,
            "id_auc_ci95_high": id_hi,
            "ood_auc_mean": ood_m,
            "ood_auc_ci95_low": ood_lo,
            "ood_auc_ci95_high": ood_hi,
            "catboost_ood_auc": float(cb_ood),
            "rf_ood_auc": float(rf_ood),
            "ood_top5_recall_pct": rec_m,
            "ood_top5_recall_ci95_low": rec_lo,
            "ood_top5_recall_ci95_high": rec_hi,
            "coverage_mean_pct": cov_m,
            "coverage_mean": cov_m / 100.0,
            "target_band_bins": bins_ok,
            "total_bins": len(cov_p),
            "mean_normalized_width": width_m,
            "wins_vs_ei_120": wins_all,
            "ood_wins_vs_ei_90": wins_ood,
        })
    df = pd.DataFrame(rows)
    cfg = {
        "table_id": "Table_5",
        "sheet_name": "Table_5",
        "data": {"raw_table": "source_data/Table_5_raw.csv"},
        "assertions": {"exact_rows": len(policies)},
        "columns": [
            {"source": "method_name", "header": "Strategy", "type": "str"},
            {"source": "id_auc_mean", "header": "ID AUC", "type": "float", "decimals": 4},
            {"source": "ood_auc_mean", "header": "OOD AUC", "type": "float", "decimals": 4},
            {"source": "catboost_ood_auc", "header": "CatBoost OOD AUC", "type": "float", "decimals": 4},
            {"source": "rf_ood_auc", "header": "RF OOD AUC", "type": "float", "decimals": 4},
            {"source": "ood_top5_recall_pct", "header": "OOD Top-5% Recall (%)", "type": "float", "decimals": 2},
            {"source": "coverage_mean_pct", "header": "90% Coverage (%)", "type": "float", "decimals": 1},
            {"source": "target_band_bins", "header": "Bins in 85-95% (/90)", "type": "int"},
            {"source": "mean_normalized_width", "header": "Width / d_y", "type": "float", "decimals": 2},
            {"source": "wins_vs_ei_120", "header": "Wins vs BO-EI (/120)", "type": "int"},
            {"source": "ood_wins_vs_ei_90", "header": "OOD Wins vs BO-EI (/90)", "type": "int"},
        ],
    }
    return df, cfg


def _compute_table_6(src: dict[str, Any]) -> tuple[pd.DataFrame, dict[str, Any]]:
    disc = src["disc_summary"].set_index(["model_id", "policy"])
    pred = src["pred_summary"].set_index(["model_id", "policy", "metric"])
    paired = src["paired_cal"].loc[src["paired_cal"]["scenario"].ne("random")]
    rows = []
    for model in ("catboost_ensemble", "rf"):
        for pol in ("set_ry_grid", "set_ry", "set_ry_bidir"):
            d = disc.loc[(model, pol)]
            mae = pred.loc[(model, pol, "mae_reduction_percent")]
            cov = pred.loc[(model, pol, "coverage_90")]
            wid = pred.loc[(model, pol, "mean_normalized_width")]
            win = pred.loc[(model, pol, "mean_normalized_winkler")]
            if pol == "set_ry_grid":
                contrast_label, q_wins, q_losses, mean_gain = "Reference", 0, 0, 0.0
            else:
                base = "set_ry_grid" if pol == "set_ry" else "set_ry"
                contrast_label = f"vs {method_label(base)}"
                sub = paired.loc[paired["model_id"].eq(model) & paired["strategy"].eq(pol) & paired["baseline"].eq(base)]
                q_wins = int((sub["mean_gain"].gt(0) & sub["q_value"].lt(0.05)).sum())
                q_losses = int((sub["mean_gain"].lt(0) & sub["q_value"].lt(0.05)).sum())
                mean_gain = float(sub["mean_gain"].mean())
            rows.append({
                "model_id": model,
                "model_label": "CatBoost ensemble" if model == "catboost_ensemble" else "Random forest",
                "policy": pol,
                "strategy": method_label(pol),
                "ood_auc": float(d["mean"]),
                "ood_auc_ci95_low": float(d["ci_low"]),
                "ood_auc_ci95_high": float(d["ci_high"]),
                "mae_reduction_pct": float(mae["mean"]),
                "coverage_pct": 100.0 * float(cov["mean"]),
                "mean_width_dy": float(wid["mean"]),
                "mean_winkler_dy": float(win["mean"]),
                "contrast": contrast_label,
                "mean_paired_gain": mean_gain,
                "bh_wins_45": q_wins,
                "bh_losses_45": q_losses,
            })
    df = pd.DataFrame(rows)
    cfg = {
        "table_id": "Table_6",
        "sheet_name": "Table_6",
        "data": {"raw_table": "source_data/Table_6_raw.csv"},
        "assertions": {"exact_rows": 6},
        "columns": [
            {"source": "model_label", "header": "Model", "type": "str"},
            {"source": "strategy", "header": "Strategy", "type": "str"},
            {"source": "ood_auc", "header": "OOD Discovery AUC", "type": "float", "decimals": 4},
            {"source": "mae_reduction_pct", "header": "MAE Reduction (%)", "type": "float", "decimals": 2},
            {"source": "coverage_pct", "header": "90% Coverage (%)", "type": "float", "decimals": 1},
            {"source": "mean_width_dy", "header": "Width / d_y", "type": "float", "decimals": 2},
            {"source": "mean_winkler_dy", "header": "Winkler / d_y", "type": "float", "decimals": 2},
            {"source": "contrast", "header": "Paired Contrast", "type": "str"},
            {"source": "mean_paired_gain", "header": "Mean OOD Gain", "type": "float", "decimals": 4, "signed": True},
            {"source": "bh_wins_45", "header": "BH Wins (/45)", "type": "int"},
            {"source": "bh_losses_45", "header": "BH Losses (/45)", "type": "int"},
        ],
    }
    return df, cfg


def _compute_table_7(src: dict[str, Any]) -> tuple[pd.DataFrame, dict[str, Any]]:
    mf = src["manifest"]
    n_models = len(mf.get("models", []))
    n_seeds = len(mf.get("seeds", []))
    n_policies = len(mf.get("method_names", {}))
    rows = []
    for item in mf["cases"]:
        tid = item["task_id"]
        c = item["campaign"]
        cases = item["cases"]
        counts = {s: sum(1 for x in cases if x["scenario"] == s) for s in ("random", "S1", "S2", "S3")}
        domain = "Alloy" if tid in ALLOY_ORIGINAL_TASKS else "Matbench"
        rep = "Composition" if "Comp" in tid else ("OFM" if "OFM" in tid else "Alloy features")
        rows.append({
            "task_id": tid,
            "domain": domain,
            "representation": rep,
            "samples": int(c["unique_rows"]),
            "features": int(c["feature_count"]),
            "top_count": int(c["top_count"]),
            "cases_total": len(cases),
            "random_cases": counts["random"],
            "s1_cases": counts["S1"],
            "s2_cases": counts["S2"],
            "s3_cases": counts["S3"],
            "budget": int(c["batch_size"] * c["rounds"]),
            "total_runs": len(cases) * n_models * n_seeds * n_policies,
        })
    df = pd.DataFrame(rows)
    cfg = {
        "table_id": "Table_7",
        "sheet_name": "Table_7",
        "data": {"raw_table": "source_data/Table_7_raw.csv"},
        "assertions": {"exact_rows": 15},
        "columns": [
            {"source": "task_id", "header": "Task", "type": "str"},
            {"source": "domain", "header": "Domain", "type": "str"},
            {"source": "representation", "header": "Representation", "type": "str"},
            {"source": "samples", "header": "Samples", "type": "int"},
            {"source": "features", "header": "Features", "type": "int"},
            {"source": "top_count", "header": "Top-5% Count", "type": "int"},
            {"source": "cases_total", "header": "Cases", "type": "int"},
            {"source": "s1_cases", "header": "S1", "type": "int"},
            {"source": "s2_cases", "header": "S2", "type": "int"},
            {"source": "s3_cases", "header": "S3", "type": "int"},
            {"source": "random_cases", "header": "Random", "type": "int"},
            {"source": "budget", "header": "Budget", "type": "int"},
            {"source": "total_runs", "header": "Campaign Runs", "type": "int"},
        ],
    }
    return df, cfg


def _compute_table_s14(src: dict[str, Any]) -> tuple[pd.DataFrame, dict[str, Any]]:
    metrics = src["metrics"]
    sub_m = metrics.loc[metrics["task_id"].isin(ALLOY_ORIGINAL_TASKS) & metrics["scenario"].ne("random")].copy()
    sub_m["top5_recall_pct"] = 100.0 * sub_m["top_found"] / sub_m["top_total"]
    cov = src["coverage"].loc[
        src["coverage"]["task_id"].isin(ALLOY_ORIGINAL_TASKS) & src["coverage"]["axis"].eq("realized_r_y")
    ]
    focus = ["ei", "ucb", "ei_global", "set_ry_grid", "set_ry", "set_ry_bidir", "set_sa_bo"]
    task_sc = sub_m.groupby(["task_id", "model_id", "scenario", "seed", "policy"], observed=True)[
        ["normalized_discovery_auc", "top5_recall_pct"]
    ].mean().reset_index()
    rows = []
    for tid in ALLOY_ORIGINAL_TASKS:
        for model in ("catboost_ensemble", "rf"):
            for pol in focus:
                part = task_sc.loc[
                    task_sc["task_id"].eq(tid) & task_sc["model_id"].eq(model) & task_sc["policy"].eq(pol)
                ]
                cov_p = cov.loc[cov["task_id"].eq(tid) & cov["model_id"].eq(model) & cov["policy"].eq(pol)]
                rows.append({
                    "task_id": tid,
                    "model_id": model,
                    "model_label": "CatBoost" if model == "catboost_ensemble" else "RF",
                    "policy": pol,
                    "strategy": method_label(pol),
                    "ood_auc": float(part.groupby("seed")["normalized_discovery_auc"].mean().mean()),
                    "ood_top5_recall_pct": float(part.groupby("seed")["top5_recall_pct"].mean().mean()),
                    "coverage_pct": 100.0 * float(cov_p["coverage_90"].mean()),
                    "mean_width_dy": float(cov_p["normalized_mean_width"].mean()),
                })
    df = pd.DataFrame(rows)
    cfg = {
        "table_id": "Table_S14",
        "sheet_name": "Table_S14",
        "data": {"raw_table": "source_data/Table_S14_raw.csv"},
        "assertions": {"exact_rows": len(ALLOY_ORIGINAL_TASKS) * 2 * len(focus)},
        "columns": [
            {"source": "task_id", "header": "Task", "type": "str"},
            {"source": "model_label", "header": "Model", "type": "str"},
            {"source": "strategy", "header": "Strategy", "type": "str"},
            {"source": "ood_auc", "header": "OOD AUC", "type": "float", "decimals": 4},
            {"source": "ood_top5_recall_pct", "header": "OOD Top-5% Recall (%)", "type": "float", "decimals": 2},
            {"source": "coverage_pct", "header": "90% Coverage (%)", "type": "float", "decimals": 1},
            {"source": "mean_width_dy", "header": "Width / d_y", "type": "float", "decimals": 2},
        ],
    }
    return df, cfg


def _compute_table_s15(src: dict[str, Any]) -> tuple[pd.DataFrame, dict[str, Any]]:
    metrics = src["metrics"].copy()
    metrics["top5_recall_pct"] = 100.0 * metrics["top_found"] / metrics["top_total"]
    per_seed = metrics.groupby(["task_id", "model_id", "scenario", "policy", "seed"], observed=True)[
        ["normalized_discovery_auc", "top5_recall_pct"]
    ].mean().reset_index()
    agg = per_seed.groupby(["task_id", "model_id", "scenario", "policy"], observed=True).agg(
        auc_mean=("normalized_discovery_auc", "mean"),
        auc_std=("normalized_discovery_auc", "std"),
        top5_recall_pct=("top5_recall_pct", "mean"),
        n_seeds=("seed", "nunique"),
    ).reset_index()
    agg["strategy"] = agg["policy"].map(method_label)
    agg["model_label"] = np.where(agg["model_id"].eq("catboost_ensemble"), "CatBoost", "RF")
    cfg = {
        "table_id": "Table_S15",
        "sheet_name": "Table_S15",
        "data": {"raw_table": "source_data/Table_S15_raw.csv"},
        "assertions": {"exact_rows": 15 * 4 * 2 * 11},
        "columns": [
            {"source": "task_id", "header": "Task", "type": "str"},
            {"source": "model_label", "header": "Model", "type": "str"},
            {"source": "scenario", "header": "Scenario", "type": "str"},
            {"source": "strategy", "header": "Strategy", "type": "str"},
            {"source": "auc_mean", "header": "Discovery AUC Mean", "type": "float", "decimals": 4},
            {"source": "auc_std", "header": "Discovery AUC SD", "type": "float", "decimals": 4},
            {"source": "top5_recall_pct", "header": "Top-5% Recall (%)", "type": "float", "decimals": 2},
            {"source": "n_seeds", "header": "Seeds", "type": "int"},
        ],
    }
    return agg, cfg


def _compute_table_s16(src: dict[str, Any]) -> tuple[pd.DataFrame, dict[str, Any]]:
    cal_ood = src["paired_cal"].loc[src["paired_cal"]["scenario"].ne("random")].copy()
    cal_ood["contrast"] = cal_ood.apply(
        lambda r: f"{method_label(r['strategy'])} vs {method_label(r['baseline'])}", axis=1
    )
    parts = [cal_ood[["task_id", "model_id", "scenario", "contrast", "n_paired_seeds", "mean_gain", "ci_low", "ci_high", "p_value", "q_value"]]]

    # Also compute paired contrasts against BO-EI for Set-Ry calibration, Set-Ry bidirectional, Full Set-SA-BO
    metrics = src["metrics"].loc[src["metrics"]["scenario"].ne("random")]
    seed_means = metrics.groupby(["task_id", "model_id", "scenario", "seed", "policy"], observed=True)[
        "normalized_discovery_auc"
    ].mean().unstack("policy")
    extra_rows = []
    for target in ("set_ry", "set_ry_bidir", "set_sa_bo"):
        contrast = f"{method_label(target)} vs {method_label('ei')}"
        rows_c = []
        for (tid, mid, scen), grp in seed_means.groupby(level=[0, 1, 2], sort=True):
            diffs = (grp[target] - grp["ei"]).to_numpy(dtype=float)
            lo, hi = _bootstrap_ci(diffs, [tid, mid, scen, target, "ei"])
            pval = float(wilcoxon(diffs, zero_method="wilcox", alternative="two-sided").pvalue) if np.any(diffs != 0) else 1.0
            rows_c.append({
                "task_id": tid, "model_id": mid, "scenario": scen, "contrast": contrast,
                "n_paired_seeds": len(diffs), "mean_gain": float(diffs.mean()),
                "ci_low": lo, "ci_high": hi, "p_value": pval,
            })
        cdf = pd.DataFrame(rows_c)
        cdf["q_value"] = _bh_adjust(cdf["p_value"].to_numpy(dtype=float))
        extra_rows.append(cdf)
    out = pd.concat([*parts, *extra_rows], ignore_index=True)
    out["model_label"] = np.where(out["model_id"].eq("catboost_ensemble"), "CatBoost", "RF")
    cfg = {
        "table_id": "Table_S16",
        "sheet_name": "Table_S16",
        "data": {"raw_table": "source_data/Table_S16_raw.csv"},
        "assertions": {"exact_rows": 5 * 45 * 2},
        "columns": [
            {"source": "task_id", "header": "Task", "type": "str"},
            {"source": "model_label", "header": "Model", "type": "str"},
            {"source": "scenario", "header": "Scenario", "type": "str"},
            {"source": "contrast", "header": "Contrast", "type": "str"},
            {"source": "n_paired_seeds", "header": "Seeds", "type": "int"},
            {"source": "mean_gain", "header": "Mean AUC Gain", "type": "float", "decimals": 4, "signed": True},
            {"source": "ci_low", "header": "95% CI Low", "type": "float", "decimals": 4, "signed": True},
            {"source": "ci_high", "header": "95% CI High", "type": "float", "decimals": 4, "signed": True},
            {"source": "p_value", "header": "Wilcoxon p", "type": "float", "decimals": 5},
            {"source": "q_value", "header": "BH q", "type": "float", "decimals": 5},
        ],
    }
    return out, cfg


def _compute_table_s17(src: dict[str, Any]) -> tuple[pd.DataFrame, dict[str, Any]]:
    cov = src["coverage"].loc[src["coverage"]["axis"].eq("realized_r_y")].copy()
    cov["strategy"] = cov["policy"].map(method_label)
    cov["model_label"] = np.where(cov["model_id"].eq("catboost_ensemble"), "CatBoost", "RF")
    cov["tertile_label"] = cov["bin"].map({0: "Near (T1)", 1: "Further (T2)", 2: "Furthest (T3)"})
    cov["coverage_pct"] = 100.0 * cov["coverage_90"]
    cov["beyond_coverage_pct"] = 100.0 * cov["beyond_calibration_coverage"]
    cfg = {
        "table_id": "Table_S17",
        "sheet_name": "Table_S17",
        "data": {"raw_table": "source_data/Table_S17_raw.csv"},
        "assertions": {"exact_rows": 15 * 2 * 11 * 3},
        "columns": [
            {"source": "task_id", "header": "Task", "type": "str"},
            {"source": "model_label", "header": "Model", "type": "str"},
            {"source": "strategy", "header": "Strategy", "type": "str"},
            {"source": "tertile_label", "header": "Realized Ry Tertile", "type": "str"},
            {"source": "n", "header": "Selected Picks", "type": "int"},
            {"source": "coverage_pct", "header": "90% Coverage (%)", "type": "float", "decimals": 1},
            {"source": "normalized_mean_width", "header": "Width / d_y", "type": "float", "decimals": 2},
            {"source": "beyond_calibration_n", "header": "Beyond Cal. (n)", "type": "int"},
            {"source": "beyond_coverage_pct", "header": "Beyond Cal. Cov (%)", "type": "float", "decimals": 1},
        ],
    }
    return cov, cfg


def _compute_table_s18(src: dict[str, Any], campaign: Path) -> tuple[pd.DataFrame, dict[str, Any], pd.DataFrame]:
    slope = src["slope_summary"].copy()
    audit = src["audit"].groupby(["task_id", "model_id", "policy"], observed=True).agg(
        total_splits_used=("n_internal_splits_used", "sum"),
        total_splits_skipped=("n_internal_splits_skipped", "sum"),
    ).reset_index()
    skill = src["skill"].groupby(["task_id", "model_id", "policy"], observed=True).agg(
        skill_supported_fraction=("supported", "mean"),
        mean_skill_advantage=("skill_advantage", "mean"),
    ).reset_index()
    merged = slope.merge(audit, on=["task_id", "model_id", "policy"], how="left").merge(
        skill, on=["task_id", "model_id", "policy"], how="left"
    )
    merged["strategy"] = merged["policy"].map(method_label)
    merged["model_label"] = np.where(merged["model_id"].eq("catboost_ensemble"), "CatBoost", "RF")
    merged["supported_pct"] = 100.0 * merged["skill_supported_fraction"]

    recoveries = []
    for rec in src["manifest"].get("execution_recovery_sources", []):
        for item in rec.get("recovered_runs", []):
            recoveries.append({
                "source_path": rec["source_path"],
                "fingerprint": rec["fingerprint"],
                "run_key": json.dumps(item["run_key"]),
                "recovered_fits": item["fits"],
                "retry_max_nfev": rec["identity"]["retry_max_nfev"],
            })
    rec_df = pd.DataFrame(recoveries) if recoveries else pd.DataFrame(
        columns=["source_path", "fingerprint", "run_key", "recovered_fits", "retry_max_nfev"]
    )
    cfg = {
        "table_id": "Table_S18",
        "sheet_name": "Table_S18",
        "data": {"raw_table": "source_data/Table_S18_raw.csv"},
        "assertions": {"exact_rows": 90},
        "columns": [
            {"source": "task_id", "header": "Task", "type": "str"},
            {"source": "model_label", "header": "Model", "type": "str"},
            {"source": "strategy", "header": "Strategy", "type": "str"},
            {"source": "rounds", "header": "Rounds", "type": "int"},
            {"source": "lambda_mean", "header": "Lambda Mean", "type": "float", "decimals": 3},
            {"source": "lambda_median", "header": "Lambda Median", "type": "float", "decimals": 3},
            {"source": "lambda_max", "header": "Lambda Max", "type": "float", "decimals": 3},
            {"source": "total_splits_used", "header": "Splits Used", "type": "int"},
            {"source": "total_splits_skipped", "header": "Splits Skipped", "type": "int"},
            {"source": "supported_pct", "header": "Skill Supported (%)", "type": "float", "decimals": 1},
            {"source": "mean_skill_advantage", "header": "Mean Skill Adv.", "type": "float", "decimals": 3},
        ],
    }
    return merged, cfg, rec_df


def _table_markdown(table_id: str, title: str, raw: pd.DataFrame, cfg: dict[str, Any], note: str) -> str:
    cols = [c["header"] for c in cfg["columns"]]
    srcs = [c["source"] for c in cfg["columns"]]
    preview = raw[srcs].head(25).copy()
    preview.columns = cols
    lines = [f"# {table_id} | {title}", "", note, "", "| " + " | ".join(cols) + " |", "| " + " | ".join(["---"] * len(cols)) + " |"]
    for row in preview.itertuples(index=False, name=None):
        lines.append("| " + " | ".join(str(x) for x in row) + " |")
    if len(raw) > 25:
        lines.append(f"\n*Showing first 25 of {len(raw)} rows; full table in `{table_id}.csv` and `{table_id}.xlsx`.*")
    return "\n".join(lines)


def export_all(
    *,
    campaign: Path = DEFAULT_CAMPAIGN,
    figures_dir: Path = DEFAULT_FIGURES,
    fixed_pool: Path = DEFAULT_FIXED_POOL,
    output: Path = DEFAULT_OUT,
) -> dict[str, Any]:
    src = _load_validated_sources(campaign)
    output.mkdir(parents=True, exist_ok=True)
    for sub in ("Figure", "FigureS", "Table", "TableS"):
        (output / sub).mkdir(exist_ok=True)

    results: list[dict[str, Any]] = []

    # ---- Tables (build Table_5 first because Figure_6a uses its summary) ----
    t5_raw, t5_cfg = _compute_table_5(src)
    t6_raw, t6_cfg = _compute_table_6(src)
    t7_raw, t7_cfg = _compute_table_7(src)
    ts14_raw, ts14_cfg = _compute_table_s14(src)
    ts15_raw, ts15_cfg = _compute_table_s15(src)
    ts16_raw, ts16_cfg = _compute_table_s16(src)
    ts17_raw, ts17_cfg = _compute_table_s17(src)
    ts18_raw, ts18_cfg, ts18_rec = _compute_table_s18(src, campaign)

    table_specs = [
        ("Table", "Table_5", "15-task expanded benchmark: 11-strategy summary",
         "Aggregated across 15 tasks (45,320 runs; equal cell weighting within 20 paired seeds).",
         t5_raw, t5_cfg, {"Table_5_raw": t5_raw}, [campaign / "diagnostics/metrics.csv", campaign / "diagnostics/frontier_coverage.csv"]),
        ("Table", "Table_6", "Grid CV vs continuous OOF Huber vs bidirectional Set-Ry comparison",
         "15 tasks, 20 paired seeds; MAE reduction and coverage computed on selected samples within each strategy.",
         t6_raw, t6_cfg, {"Table_6_raw": t6_raw}, [src["cal_dir"] / "discovery_summary.csv", src["cal_dir"] / "selected_prediction_summary.csv", src["cal_dir"] / "paired_discovery_summary.csv"]),
        ("Table", "Table_7", "Expanded 15-task benchmark matrix specification",
         "Deduplicated sample counts, feature dimensions, case counts, and run totals from strategy_comparison/manifest.json.",
         t7_raw, t7_cfg, {"Table_7_raw": t7_raw}, [src["manifest_path"]]),
        ("TableS", "Table_S14", "Six alloy benchmark bridge comparison across strategies",
         "Original 6 alloy tasks under the unified 45,320-run matrix (OOD S1-S3 mean).",
         ts14_raw, ts14_cfg, {"Table_S14_raw": ts14_raw}, [campaign / "diagnostics/metrics.csv", campaign / "diagnostics/frontier_coverage.csv"]),
        ("TableS", "Table_S15", "Full 15-task x 4-scenario x 2-model x 11-strategy breakdown",
         "1,320 cells across all configured tasks, scenarios, models, and strategies.",
         ts15_raw, ts15_cfg, {"Table_S15_raw": ts15_raw}, [campaign / "diagnostics/metrics.csv"]),
        ("TableS", "Table_S16", "Paired OOD statistical inference across 45 task-scenario cells",
         "Paired Wilcoxon signed-rank tests with Benjamini-Hochberg q-values and 10,000-bootstrap 95% CIs (seed 20261205).",
         ts16_raw, ts16_cfg, {"Table_S16_raw": ts16_raw}, [src["cal_dir"] / "paired_discovery_summary.csv", campaign / "diagnostics/metrics.csv"]),
        ("TableS", "Table_S17", "Empirical 90% coverage and width by realized target-severity tertile",
         "990 task x model x strategy x realized_r_y tertile bins from frontier_coverage.csv.",
         ts17_raw, ts17_cfg, {"Table_S17_raw": ts17_raw}, [campaign / "diagnostics/frontier_coverage.csv"]),
        ("TableS", "Table_S18", "Continuous OOF Huber slope, split audit, skill monitor, and solver recovery",
         "90 task x model x policy slope summaries plus 1 recovered solver event (max_nfev=2000).",
         ts18_raw, ts18_cfg, {"Table_S18_raw": ts18_raw, "Recovery_Events": ts18_rec}, [src["cal_dir"] / "slope_summary.csv", campaign / "diagnostics/internal_split_audit.csv", campaign / "diagnostics/skill_monitor.csv"]),
    ]

    for group, tid, title, note, raw_df, cfg, sheets, upstreams in table_specs:
        raw_tables = {f"{tid}_raw.csv": raw_df}
        if tid == "Table_S18":
            raw_tables["Table_S18_recovery_events.csv"] = ts18_rec
        res = package_table_bundle(
            output / group / tid,
            table_id=tid,
            yaml_config=cfg,
            script_source=GENERIC_TABLE_SCRIPT.format(table_id=tid),
            readme_text=f"# {tid} | {title}\n\n{note}\n\nRun standalone:\n```powershell\npython -B build_{tid.lower()}.py\n```\n",
            markdown_text=_table_markdown(tid, title, raw_df, cfg, note),
            raw_tables=raw_tables,
            workbook_sheets=sheets,
            upstream_paths=upstreams,
            provenance_extra={"campaign_fingerprint": src["manifest"]["fingerprint"]},
        )
        results.append(res)

    # ---- Figures ----
    fig_src = figures_dir / "figures/source_data"
    sup_src = figures_dir / "supplementary/source_data"

    task_order = [item["task_id"] for item in src["manifest"]["cases"]]
    task_rank = {tid: idx for idx, tid in enumerate(task_order)}

    fig6_a = t5_raw[["policy", "method_name", "ood_auc_mean", "ood_auc_ci95_low", "ood_auc_ci95_high", "coverage_mean"]].copy()
    fig6_b = src["disc_curves"].copy()
    fig6_c = src["pred_summary"].loc[src["pred_summary"]["metric"].isin(["mae_reduction_percent", "coverage_90"])].copy()
    fig6_d = pd.read_csv(fig_src / "fig3_b.csv")
    fig6_d = fig6_d.assign(_r=fig6_d["task_id"].map(task_rank)).sort_values(["_r", "scenario"]).drop(columns="_r")
    figs4_df = pd.read_csv(sup_src / "figS2_gains.csv")
    figs4_df = figs4_df.assign(_r=figs4_df["task_id"].map(task_rank)).sort_values(["model_id", "scenario", "_r", "policy"]).drop(columns="_r")

    figs6_a = t5_raw[["policy", "id_auc_mean", "ood_auc_mean", "method_name"]].rename(
        columns={"id_auc_mean": "id_auc", "ood_auc_mean": "ood_auc", "method_name": "method"}
    )
    figs6_b = pd.read_csv(sup_src / "figS5_b.csv")

    fig_specs = [
        ("Figure", "Figure_6",
         {"figure_id": "Figure_6", "canvas": {"width_mm": 183, "height_mm": 168, "facecolor": "white"},
          "font": {"family": ["Times New Roman"], "mathtext_family": "stix", "base_size": 7.5, "axis_label_size": 8.0, "title_size": 8.5, "tick_size": 7.0, "legend_size": 6.0},
          "data": {"panel_a": "source_data/Figure_6a.csv", "panel_b": "source_data/Figure_6b.csv", "panel_c": "source_data/Figure_6c.csv", "panel_d": "source_data/Figure_6d.csv"}},
         {"Figure_6a.csv": fig6_a, "Figure_6b.csv": fig6_b, "Figure_6c.csv": fig6_c, "Figure_6d.csv": fig6_d},
         {"a": fig6_a, "b": fig6_b, "c": fig6_c, "d": fig6_d},
         [campaign / "diagnostics/metrics.csv", src["cal_dir"] / "discovery_curves.csv", src["cal_dir"] / "selected_prediction_summary.csv", fig_src / "fig3_b.csv"],
         "Fig. 6 | Expanded 15-task benchmark and continuous/bidirectional Set-Ry calibration (45,320 campaigns).",
         "a, Mean OOD discovery AUC (with 95% seed intervals) and empirical 90% coverage across 15 tasks and 11 strategies. b, OOD discovery curves comparing Set-Ry (grid CV), continuous Set-Ry calibration, and signed bidirectional Set-Ry for CatBoost (solid) and random forest (dashed). c, Post-selection prediction MAE reduction (%) and empirical 90% coverage across the three calibration variants. d, Paired OOD discovery AUC gain (Full Set-SA-BO minus BO-EI) across all 15 tasks (S1-S3)."),

        ("FigureS", "Figure_S3",
         {"figure_id": "Figure_S3", "canvas": {"width_mm": 183, "height_mm": 155, "facecolor": "white"},
          "font": {"family": ["Times New Roman"], "mathtext_family": "stix", "base_size": 7.5, "axis_label_size": 8.0, "title_size": 8.5, "tick_size": 7.0, "legend_size": 6.0},
          "data": {"panel_a": "source_data/Figure_S3a.csv", "panel_b": "source_data/Figure_S3b.csv", "panel_c": "source_data/Figure_S3c.csv", "panel_d": "source_data/Figure_S3d.csv"}},
         {"Figure_S3a.csv": pd.read_csv(sup_src / "figS1_a.csv"), "Figure_S3b.csv": pd.read_csv(sup_src / "figS1_b.csv"),
          "Figure_S3c.csv": pd.read_csv(sup_src / "figS1_c.csv"), "Figure_S3d.csv": pd.read_csv(sup_src / "figS1_d.csv")},
         {"a": pd.read_csv(sup_src / "figS1_a.csv"), "b": pd.read_csv(sup_src / "figS1_b.csv"), "c": pd.read_csv(sup_src / "figS1_c.csv"), "d": pd.read_csv(sup_src / "figS1_d.csv")},
         [sup_src / "figS1_a.csv", sup_src / "figS1_b.csv", sup_src / "figS1_c.csv", sup_src / "figS1_d.csv"],
         "Supplementary Fig. S3 | Hidden-cluster discovery, adaptive spatial weight, and diversity-discovery trade-off across 15 tasks.",
         "a-b, Cumulative hidden-cluster Top-5% recall in S2 and S3. c, Adaptive batch diversity weight w_t across 15 rounds. d, OOD discovery AUC versus mean within-batch diversity."),

        ("FigureS", "Figure_S4",
         {"figure_id": "Figure_S4", "canvas": {"width_mm": 240, "height_mm": 205, "facecolor": "white"},
          "font": {"family": ["Times New Roman"], "mathtext_family": "stix", "base_size": 7.5, "axis_label_size": 8.0, "title_size": 8.5, "tick_size": 6.5, "legend_size": 6.0},
          "data": {"panel_all": "source_data/Figure_S4.csv"}},
         {"Figure_S4.csv": figs4_df},
         {"gains": figs4_df},
         [sup_src / "figS2_gains.csv"],
         "Supplementary Fig. S4 | Task- and scenario-resolved paired discovery AUC gain versus BO-EI across 15 tasks and both surrogates.",
         "Mean paired discovery AUC difference relative to BO-EI across all 15 tasks, four scenarios (Random, S1-S3), both surrogates, and ten comparator strategies."),

        ("FigureS", "Figure_S5",
         {"figure_id": "Figure_S5", "canvas": {"width_mm": 183, "height_mm": 100, "facecolor": "white"},
          "font": {"family": ["Times New Roman"], "mathtext_family": "stix", "base_size": 7.5, "axis_label_size": 8.0, "title_size": 8.5, "tick_size": 6.5, "legend_size": 5.5},
          "data": {"panel_ab": "source_data/Figure_S5ab.csv", "panel_c": "source_data/Figure_S5c.csv"}},
         {"Figure_S5ab.csv": pd.read_csv(sup_src / "figS4_a.csv"), "Figure_S5c.csv": pd.read_csv(sup_src / "figS4_c.csv")},
         {"coverage_width": pd.read_csv(sup_src / "figS4_a.csv"), "skill_monitor": pd.read_csv(sup_src / "figS4_c.csv")},
         [sup_src / "figS4_a.csv", sup_src / "figS4_c.csv"],
         "Supplementary Fig. S5 | 15-task empirical 90% coverage, normalized interval width, and surrogate skill monitor.",
         "a-b, Coverage and normalized interval width by realized target-severity tertile across 15 tasks. c, Surrogate skill monitor (MAE_mean / MAE_model) across supported and unsupported rounds."),

        ("FigureS", "Figure_S6",
         {"figure_id": "Figure_S6", "canvas": {"width_mm": 183, "height_mm": 100, "facecolor": "white"},
          "font": {"family": ["Times New Roman"], "mathtext_family": "stix", "base_size": 7.5, "axis_label_size": 8.0, "title_size": 8.5, "tick_size": 6.5, "legend_size": 6.0},
          "data": {"panel_a": "source_data/Figure_S6a.csv", "panel_b": "source_data/Figure_S6b.csv"}},
         {"Figure_S6a.csv": figs6_a, "Figure_S6b.csv": figs6_b},
         {"id_vs_ood": figs6_a, "cell_win_rate": figs6_b},
         [campaign / "diagnostics/metrics.csv", sup_src / "figS5_b.csv"],
         "Supplementary Fig. S6 | In-distribution versus OOD discovery efficiency and cell win rates across 120 task-model-scenario cells.",
         "a, Mean OOD discovery AUC (S1-S3) versus Random (ID) discovery AUC across 11 strategies. b, Fraction of 120 task-model-scenario cells outperforming BO-EI."),

        ("FigureS", "Figure_S7",
         {"figure_id": "Figure_S7", "canvas": {"width_mm": 183, "height_mm": 150, "facecolor": "white"},
          "font": {"family": ["Times New Roman"], "mathtext_family": "stix", "base_size": 7.5, "axis_label_size": 8.0, "title_size": 8.5, "tick_size": 6.5, "legend_size": 5.5},
          "data": {f"panel_{k}": f"source_data/Figure_S7{k}.csv" for k in "abcdef"}},
         {f"Figure_S7{k}.csv": pd.read_csv(fig_src / f"fig4_{k}.csv") for k in "abcdef"},
         {k: pd.read_csv(fig_src / f"fig4_{k}.csv") for k in "abcdef"},
         [fixed_pool / "manifest.json", *(fig_src / f"fig4_{k}.csv" for k in "abcdef")],
         "Supplementary Fig. S7 | Fixed-pool Scheme B Ry-weighted ensemble diagnostics and interval comparison on Ti-UTS.",
         "a, Internal OOF error versus predicted directional severity. b, Expert validation RMSE across target partitions. c, Partition weight mass by directional severity bin. d-f, Empirical 90% coverage, finite Winkler score, and unbounded weighted conformal interval fraction across 400 settings."),
    ]

    for group, fid, yaml_cfg, src_tables, wb_sheets, upstreams, cap_title, cap_body in fig_specs:
        res = package_figure_bundle(
            output / group / fid,
            figure_id=fid,
            yaml_config=yaml_cfg,
            script_source=FIGURE_TEMPLATES[fid],
            readme_text=f"# {fid}\n\n{cap_title}\n\n{cap_body}\n\nRun standalone:\n```powershell\npython -B plot_{fid.lower()}.py --dpi 600\n```\n",
            caption_text=f"**{cap_title}** {cap_body}",
            source_tables=src_tables,
            workbook_sheets=wb_sheets,
            upstream_paths=upstreams,
            provenance_extra={"campaign_fingerprint": src["manifest"]["fingerprint"]},
        )
        results.append(res)

    # Top-level README & reproduce_all.py
    (output / "README.md").write_text(
        "# Set-SA-BO Manuscript Assets (`output/campaign/manuscript_SA_BO`)\n\n"
        "Self-contained `Figure`, `FigureS`, `Table`, and `TableS` bundles formatted after "
        "`manuscript/paper/plot_GPT55/Figure_2` for updating `SA-BO-Paper-draft-v12.docx` -> `v13`.\n\n"
        f"- Source campaign fingerprint: `{src['manifest']['fingerprint']}` (`45,320` runs)\n"
        "- Figure export policy: **600 dpi PNG only** (`Times New Roman`)\n"
        "- Re-verify all packages from repository root:\n\n"
        "```powershell\npython -B output/campaign/manuscript_SA_BO/reproduce_all.py\n```\n",
        encoding="utf-8",
    )
    (output / "reproduce_all.py").write_text(
        '''"""Re-execute all standalone Figure, FigureS, Table, and TableS scripts."""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent


def main() -> int:
    env = dict(os.environ)
    env.pop("PYTHONPATH", None)
    for group in ("Figure", "FigureS", "Table", "TableS"):
        base = ROOT / group
        if not base.is_dir():
            continue
        for pkg in sorted(base.iterdir()):
            if not pkg.is_dir():
                continue
            scripts = sorted(pkg.glob("plot_*.py")) + sorted(pkg.glob("build_*.py"))
            for script in scripts:
                args = ["--dpi", "600"] if script.name.startswith("plot_") else []
                res = subprocess.run([sys.executable, "-B", str(script), *args], cwd=ROOT, env=env, check=False)
                if res.returncode != 0:
                    raise RuntimeError(f"Failed {script} ({res.returncode})")
    print("All manuscript_SA_BO bundles reproduced cleanly.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
''',
        encoding="utf-8",
    )
    index_path = output / "bundle_index.json"
    atomic_json(index_path, {"campaign_fingerprint": src["manifest"]["fingerprint"], "bundles": results})
    return {"output": str(output), "bundle_count": len(results), "index": str(index_path)}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--campaign", type=Path, default=DEFAULT_CAMPAIGN)
    parser.add_argument("--figures", type=Path, default=DEFAULT_FIGURES)
    parser.add_argument("--fixed-pool", type=Path, default=DEFAULT_FIXED_POOL)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUT)
    args = parser.parse_args()
    summary = export_all(
        campaign=args.campaign,
        figures_dir=args.figures,
        fixed_pool=args.fixed_pool,
        output=args.output,
    )
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
