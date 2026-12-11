"""Render supplementary Figure S1-S5 from unified multi-strategy campaign evidence."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import yaml
from PIL import Image

from scripts._shared.io import atomic_csv, atomic_json, sha256
from scripts.campaign.figure_data import (
    paired_strategy_effects,
    resolve_policies,
    seed_summary,
)
from scripts.campaign.plot_main import (
    BAR_BASELINE,
    BAR_HIGHLIGHT,
    SCENARIO_TITLES,
    _active_scenarios,
    _curve,
    _panel,
    _short_task,
    _style,
    policy_label,
    policy_style,
)

DEFAULT_CONFIG = Path("configs/campaign/figures_supplementary.yaml")


def _scatter_with_clean_labels(
    ax: Any,
    frame: pd.DataFrame,
    x_col: str,
    y_col: str,
    *,
    highlight_policy: str = "set_sa_bo",
    outlier_policy: str = "random",
) -> None:
    """Plot scatter points with non-overlapping leader-line labels; zoom past random outlier if distant."""
    has_outlier = outlier_policy in set(frame["policy"]) and len(frame) > 2
    main_df = frame.loc[~frame["policy"].eq(outlier_policy)].copy() if has_outlier else frame.copy()
    out_df = frame.loc[frame["policy"].eq(outlier_policy)] if has_outlier else frame.iloc[0:0]

    xs = main_df[x_col].to_numpy(dtype=float)
    ys = main_df[y_col].to_numpy(dtype=float)
    x_span = max(1e-3, float(xs.max() - xs.min()))
    y_span = max(1e-3, float(ys.max() - ys.min()))
    x_min, x_max = float(xs.min()) - 0.14 * x_span, float(xs.max()) + 0.68 * x_span
    y_min, y_max = float(ys.min()) - 0.18 * y_span, float(ys.max()) + 0.14 * y_span
    ax.set_xlim(x_min, x_max)
    ax.set_ylim(y_min, y_max)

    ordered = main_df.sort_values(y_col, ascending=False).reset_index(drop=True)
    y_anchors = np.linspace(float(ys.max()) + 0.08 * y_span, float(ys.min()) - 0.04 * y_span, len(ordered))
    label_x = float(xs.max()) + 0.16 * x_span

    for idx, row in enumerate(ordered.itertuples(index=False)):
        px = float(getattr(row, x_col))
        py = float(getattr(row, y_col))
        pol = str(row.policy)
        st = policy_style(pol, idx)
        ax.scatter(
            px,
            py,
            color=BAR_HIGHLIGHT if pol == highlight_policy else st["color"],
            marker=st["marker"],
            s=72 if pol == highlight_policy else 46,
            edgecolor="#111111",
            linewidth=0.55,
            zorder=5,
        )
        ax.annotate(
            policy_label(pol),
            xy=(px, py),
            xytext=(label_x, float(y_anchors[idx])),
            ha="left",
            va="center",
            fontsize=5.2,
            fontweight="bold" if pol == highlight_policy else "normal",
            arrowprops={"arrowstyle": "-", "color": "#888888", "lw": 0.55, "shrinkA": 1, "shrinkB": 3},
            zorder=6,
        )
    if not out_df.empty:
        orow = out_df.iloc[0]
        ax.text(
            0.97,
            0.04,
            f"Random (out of zoom): ({float(orow[x_col]):.2f}, {float(orow[y_col]):.3f})",
            transform=ax.transAxes,
            ha="right",
            va="bottom",
            fontsize=5.0,
            bbox={"boxstyle": "round,pad=0.25", "facecolor": "#F4F6F7", "edgecolor": "#CCCCCC", "lw": 0.5},
        )


class SupplementaryEvidence:
    def __init__(self, config_path: Path, output: Path | None = None):
        self.config_path = config_path
        self.config = yaml.safe_load(config_path.read_text(encoding="utf-8-sig"))
        if "simulation_output" in self.config or "simulation_bundles" in self.config:
            raise ValueError("Supplementary campaign figures must not mix simulation bundles")
        self.campaign_config_path = Path(self.config["campaign_config"])
        self.campaign_config = yaml.safe_load(
            self.campaign_config_path.read_text(encoding="utf-8-sig")
        )
        self.campaign_root = Path(self.config["campaign_output"])
        self.output = output or Path(self.config["figure_root"])
        self.output.mkdir(parents=True, exist_ok=True)
        self.sources: dict[str, str] = {}
        self.panels: dict[int, dict[str, Any]] = {}

    def read(self, path: Path, **kwargs: Any) -> pd.DataFrame:
        frame = pd.read_csv(path, **kwargs)
        self.sources[path.as_posix()] = sha256(path)
        return frame

    def task_order(self) -> list[str]:
        tasks = []
        for value in self.campaign_config["task_configs"]:
            path = Path(value)
            task = yaml.safe_load(path.read_text(encoding="utf-8-sig"))
            self.sources[path.as_posix()] = sha256(path)
            tasks.append(task["task_id"])
        return tasks

    def policy_order(self, frame: pd.DataFrame | None = None) -> list[str]:
        configured = list(self.campaign_config["policies"])
        if frame is None:
            return configured
        return resolve_policies(frame, configured)

    def table(self, number: int, panel: str, frame: pd.DataFrame, meaning: str) -> pd.DataFrame:
        path = self.output / "source_data" / f"figS{number}_{panel}.csv"
        atomic_csv(path, frame)
        self.panels.setdefault(number, {})[panel] = {
            "table": path.relative_to(self.output).as_posix(),
            "rows": len(frame),
            "sha256": sha256(path),
            "meaning": meaning,
        }
        return frame

    def save(self, number: int, fig: Any, caption: str) -> None:
        path = self.output / f"figS{number}.png"
        temporary = self.output / f"figS{number}.tmp.png"
        fig.savefig(temporary, dpi=600)
        plt.close(fig)
        with Image.open(temporary) as image:
            if min(image.info.get("dpi", (0, 0))) < 599:
                raise ValueError(f"Unexpected supplementary figure resolution: {temporary}")
            size = image.size
        os.replace(temporary, path)
        atomic_json(
            self.output / f"figS{number}_manifest.json",
            {
                "schema_version": 2,
                "status": "complete",
                "figure": path.name,
                "scope": "supplementary_campaign",
                "sha256": sha256(path),
                "pixels": size,
                "dpi": 600,
                "width_mm": 183,
                "backend": "Python_matplotlib",
                "panels": self.panels.get(number, {}),
                "input_hashes": self.sources,
                "config_sha256": sha256(self.config_path),
                "plot_script_sha256": sha256(Path(__file__)),
                "caption": caption,
            },
        )
        completed, captions = [], []
        for idx in range(1, 6):
            rec = self.output / f"figS{idx}_manifest.json"
            if rec.exists():
                m = json.loads(rec.read_text(encoding="utf-8"))
                completed.append(idx)
                captions.append(f"## Fig. S{idx}\n\n{m['caption']}\n")
        (self.output / "CAPTIONS.md").write_text("\n".join(captions), encoding="utf-8")
        atomic_json(
            self.output / "manifest.json",
            {
                "schema_version": 2,
                "status": "complete" if len(completed) == 5 else "in_progress",
                "completed_figures": completed,
                "required_figures": [1, 2, 3, 4, 5],
                "reproduce": "python -B -m scripts.campaign.plot_supplementary",
                "format": "PNG_only",
                "dpi": 600,
            },
        )
        print(f"Rendered {path}", flush=True)


def fig_s1_hidden_clusters_and_mechanism(ev: SupplementaryEvidence) -> None:
    """Fig. S1: Hidden-cluster recovery (S2/S3), adaptive weight w_t, and diversity trade-off across all policies."""
    rounds = ev.read(ev.campaign_root / "data/rounds.csv")
    metrics = ev.read(ev.campaign_root / "diagnostics/metrics.csv")
    policies = ev.policy_order(rounds)

    fig, axes = plt.subplots(2, 2, figsize=(183 / 25.4, 136 / 25.4), layout="constrained")
    hidden_scenarios = [s for s in ("S2", "S3") if s in set(rounds["scenario"])]
    handles, labels = None, None
    for idx, scenario in enumerate(hidden_scenarios[:2]):
        ax = axes[0, idx]
        part = rounds.loc[rounds.scenario.eq(scenario) & rounds.policy.isin(policies)]
        task_seed = (
            part.groupby(["task_id", "seed", "policy", "acquired"], observed=True, as_index=False)
            .hidden_top_fraction_found.mean()
        )
        seed_means = (
            task_seed.groupby(["seed", "policy", "acquired"], observed=True, as_index=False)
            .hidden_top_fraction_found.mean()
        )
        summary = seed_summary(seed_means, ["policy", "acquired"], "hidden_top_fraction_found")
        letter = chr(97 + idx)
        ev.table(1, letter, summary, f"Hidden-cluster Top-5% discovery trajectory in {scenario} across all policies")
        _curve(ax, summary, "acquired", order=policies, core_style=True)
        ax.set_ylim(0, 1.03)
        _panel(
            ax,
            letter,
            f"{SCENARIO_TITLES.get(scenario, scenario)}: hidden cluster",
            xlabel="Measurements acquired",
            ylabel="Hidden Top-5% found" if idx == 0 else "",
        )
        if handles is None:
            handles, labels = ax.get_legend_handles_labels()

    # Panel c: Adaptive diversity weight w_t and pool shift r_x_pool in OOD scenarios
    ax = axes[1, 0]
    ood_r = rounds.loc[rounds.scenario.isin(["S1", "S2", "S3"])]
    wt_pols = [p for p in ("set_sa_bo", "set_rx", "set_rx_fixed") if p in policies]
    if wt_pols:
        wt_task = (
            ood_r.loc[ood_r.policy.isin(wt_pols)]
            .groupby(["task_id", "seed", "policy", "round"], observed=True, as_index=False)
            .w_t.mean()
        )
        wt_seed = wt_task.groupby(["seed", "policy", "round"], observed=True, as_index=False).w_t.mean()
        wt_sum = seed_summary(wt_seed, ["policy", "round"], "w_t")
        ev.table(1, "c", wt_sum, "Round-wise adaptive batch diversity weight w_t across OOD scenarios")
        for idx_w, pol in enumerate(wt_pols):
            part = wt_sum.loc[wt_sum.policy.eq(pol)].sort_values("round")
            st = policy_style(pol, idx_w)
            ax.plot(part["round"], part["mean"], label=policy_label(pol), color=st["color"], ls=st["ls"], lw=1.35)
        ax.legend(fontsize=5.2, loc="center right")
    _panel(ax, "c", "Adaptive diversity weight w_t (OOD)", xlabel="Design round", ylabel="Batch diversity weight w_t")

    # Panel d: Exploration-exploitation trade-off across ALL active policies
    ax = axes[1, 1]
    div_df = (
        rounds.loc[rounds.policy.isin(policies)]
        .groupby(["task_id", "seed", "policy"], observed=True, as_index=False)
        .batch_diversity.mean()
        .groupby(["seed", "policy"], observed=True, as_index=False)
        .batch_diversity.mean()
        .groupby("policy", as_index=False)
        .batch_diversity.mean()
    )
    auc_df = (
        metrics.loc[metrics.policy.isin(policies)]
        .groupby(["task_id", "seed", "policy"], observed=True, as_index=False)
        .normalized_discovery_auc.mean()
        .groupby(["seed", "policy"], observed=True, as_index=False)
        .normalized_discovery_auc.mean()
        .groupby("policy", as_index=False)
        .normalized_discovery_auc.mean()
    )
    tradeoff = div_df.merge(auc_df, on="policy", validate="one_to_one")
    ev.table(1, "d", tradeoff, f"Within-batch diversity vs discovery AUC across all {len(policies)} policies")
    _scatter_with_clean_labels(ax, tradeoff, "batch_diversity", "normalized_discovery_auc")
    _panel(ax, "d", "Diversity-discovery trade-off", xlabel="Mean within-batch diversity", ylabel="Normalized discovery AUC")

    if handles:
        fig.legend(handles, labels, loc="outside upper center", ncol=min(5, len(policies)), fontsize=5.3, frameon=False)
    ev.save(
        1,
        fig,
        f"Figure S1 | Hidden-cluster recovery, adaptive diversity weighting, and batch diversity trade-off across all {len(policies)} configured strategies. "
        "a-b, Hidden-cluster Top-5% discovery in S2 and S3. c, Adaptive diversity weight w_t across rounds. d, Batch diversity vs discovery AUC.",
    )


def fig_s2_model_task_heatmaps(ev: SupplementaryEvidence) -> None:
    """Fig. S2: Per-model (RF vs CatBoost) x all tasks paired AUC gain over BO-EI across all active policies."""
    metrics = ev.read(ev.campaign_root / "diagnostics/metrics.csv")
    policies = ev.policy_order(metrics)
    baseline = "ei" if "ei" in policies else policies[0]
    non_baseline = [p for p in policies if p != baseline]
    effects = paired_strategy_effects(metrics, policies=policies, baseline=baseline)
    scenarios = _active_scenarios(metrics)
    all_tasks = ev.task_order()
    models = [m for m in ev.config.get("models", ["rf", "catboost_ensemble"]) if m in set(effects["model_id"])]
    fig_h_mm = max(130, 58 + 7.2 * len(all_tasks))
    fig, axes = plt.subplots(
        len(models), len(scenarios), figsize=(183 / 25.4, fig_h_mm / 25.4), layout="constrained", sharex=True, sharey=True
    )
    if len(models) == 1:
        axes = np.expand_dims(axes, axis=0)
    if len(scenarios) == 1:
        axes = np.expand_dims(axes, axis=1)
    summary_all = (
        effects.groupby(["model_id", "task_id", "scenario", "policy"], observed=True, as_index=False)
        .gain.mean()
    )
    ev.table(2, "gains", summary_all, f"Mean paired AUC gain over {baseline} by model, task, scenario, and policy")
    limit = max(0.03, float(summary_all["gain"].abs().max()))
    image = None
    display_tasks = [_short_task(t) for t in all_tasks]
    for r_idx, model_id in enumerate(models):
        for c_idx, scenario in enumerate(scenarios):
            ax = axes[r_idx, c_idx]
            sub = summary_all.loc[summary_all.model_id.eq(model_id) & summary_all.scenario.eq(scenario)]
            mat = sub.pivot(index="task_id", columns="policy", values="gain").reindex(
                index=all_tasks, columns=non_baseline
            )
            image = ax.imshow(mat, cmap="RdBu_r", vmin=-limit, vmax=limit, aspect="auto")
            if c_idx == 0:
                ax.set_yticks(range(len(all_tasks)), display_tasks, fontsize=5.5)
                ax.set_ylabel("RF" if model_id == "rf" else "CatBoost", fontsize=7)
            if r_idx == len(models) - 1:
                ax.set_xticks(range(len(non_baseline)), [policy_label(p) for p in non_baseline], rotation=50, ha="right", fontsize=5.2)
            for rr in range(len(all_tasks)):
                for cc in range(len(non_baseline)):
                    v = mat.iloc[rr, cc]
                    if np.isfinite(v):
                        ax.text(cc, rr, f"{v:+.2f}", ha="center", va="center", fontsize=4.3)
            if r_idx == 0:
                ax.set_title(SCENARIO_TITLES.get(scenario, scenario), fontsize=7)
    if image is not None:
        fig.colorbar(image, ax=list(axes.ravel()), shrink=0.75, label=f"Paired AUC gain vs {policy_label(baseline)}")
    ev.save(
        2,
        fig,
        f"Figure S2 | Per-model and per-task paired discovery AUC gains over {policy_label(baseline)} across all "
        f"{len(all_tasks)} tasks, {len(scenarios)} scenarios, and all {len(non_baseline)} non-baseline strategies.",
    )


def fig_s3_matbench_bandgap_ofm(ev: SupplementaryEvidence) -> None:
    """Fig. S3: Dedicated Matbench-mp-gap-OFM evaluation across ALL configured strategies."""
    rounds = ev.read(ev.campaign_root / "data/rounds.csv")
    metrics = ev.read(ev.campaign_root / "diagnostics/metrics.csv")
    target_task = "Matbench-mp-gap-OFM"
    sub_r = rounds.loc[rounds.task_id.eq(target_task)].copy()
    sub_m = metrics.loc[metrics.task_id.eq(target_task)].copy()
    policies = ev.policy_order(sub_m if not sub_m.empty else metrics)
    fig, axes = plt.subplots(1, 2, figsize=(195 / 25.4, 92 / 25.4), layout="constrained")
    if sub_r.empty:
        for idx, ax in enumerate(axes):
            ax.text(0.5, 0.5, "Matbench-mp-gap-OFM runs pending", ha="center", va="center", transform=ax.transAxes)
            _panel(ax, chr(97 + idx), target_task)
        ev.table(3, "status", pd.DataFrame([{"task_id": target_task, "rows": 0}]), "Pending status")
        ev.save(3, fig, "Figure S3 | Matbench-mp-gap-OFM placeholder.")
        return

    seed_curve = (
        sub_r.loc[sub_r.policy.isin(policies)]
        .groupby(["scenario", "seed", "policy", "acquired"], observed=True, as_index=False)
        .best_measured.mean()
    )
    overall_curve = (
        seed_curve.groupby(["seed", "policy", "acquired"], observed=True, as_index=False)
        .best_measured.mean()
    )
    summary_curve = seed_summary(overall_curve, ["policy", "acquired"], "best_measured")
    ev.table(3, "a", summary_curve, f"Best-so-far PBE band gap (eV) across all {len(policies)} strategies for OFM task")
    _curve(axes[0], summary_curve, "acquired", order=policies, core_style=True)
    _panel(axes[0], "a", f"{target_task}: Best-so-far gap", xlabel="Measurements acquired", ylabel="Best-so-far gap (eV)")

    scen_auc = (
        sub_m.loc[sub_m.policy.isin(policies)]
        .groupby(["scenario", "seed", "policy"], observed=True, as_index=False)
        .normalized_discovery_auc.mean()
    )
    scen_summary = seed_summary(scen_auc, ["scenario", "policy"], "normalized_discovery_auc")
    ev.table(3, "b", scen_summary, f"Scenario-level AUC for {target_task} across all {len(policies)} strategies")
    scenarios = _active_scenarios(sub_m)
    x = np.arange(len(scenarios))
    width = 0.80 / max(len(policies), 1)
    for idx, pol in enumerate(policies):
        part = scen_summary.loc[scen_summary.policy.eq(pol)].set_index("scenario").reindex(scenarios)
        st = policy_style(pol, idx)
        col = BAR_HIGHLIGHT if pol == "set_sa_bo" else st["color"]
        axes[1].bar(
            x + (idx - (len(policies) - 1) / 2) * width,
            part["mean"],
            width=width,
            yerr=[part["mean"] - part.ci_low, part.ci_high - part["mean"]],
            capsize=1.2,
            label=policy_label(pol),
            color=col,
            alpha=0.90,
        )
    axes[1].set_xticks(x, [SCENARIO_TITLES.get(s, s).split(" ")[0] for s in scenarios])
    _panel(axes[1], "b", "OFM discovery AUC by scenario", xlabel="Scenario", ylabel="Normalized discovery AUC")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="outside upper center", ncol=min(5, len(policies)), fontsize=5.3, frameon=False)
    ev.save(
        3,
        fig,
        f"Figure S3 | Matbench-mp-gap-OFM (Orbital Field Matrix crystal representation) across all {len(policies)} strategies. "
        "a, Best-so-far PBE band gap (eV) versus measurements acquired. b, Normalized discovery AUC across active scenarios.",
    )


def fig_s4_calibration_and_skill(ev: SupplementaryEvidence) -> None:
    """Fig. S4: Empirical 90% interval coverage, width, and surrogate skill monitor across ALL configured policies."""
    fc = ev.read(ev.campaign_root / "diagnostics/frontier_coverage.csv")
    skill = ev.read(ev.campaign_root / "diagnostics/skill_monitor.csv")
    policies = ev.policy_order(fc)
    fig, axes = plt.subplots(1, 3, figsize=(195 / 25.4, 82 / 25.4), layout="constrained")

    cov_ry = (
        fc.loc[fc.axis.eq("realized_r_y") & fc.policy.isin(policies)]
        .groupby(["policy", "bin"], observed=True, as_index=False)[["coverage_90", "normalized_mean_width"]]
        .mean()
    )
    ev.table(4, "a", cov_ry, f"Mean 90% coverage and normalized width across realized Ry tertiles for all {len(policies)} policies")
    for idx, pol in enumerate(policies):
        part = cov_ry.loc[cov_ry.policy.eq(pol)].sort_values("bin")
        st = policy_style(pol, idx)
        axes[0].plot(part.bin + 1, part.coverage_90, marker=st["marker"], ls=st["ls"], lw=st["lw"], ms=3.5, label=policy_label(pol), color=st["color"])
        axes[1].plot(part.bin + 1, part.normalized_mean_width, marker=st["marker"], ls=st["ls"], lw=st["lw"], ms=3.5, label=policy_label(pol), color=st["color"])
    axes[0].axhspan(0.85, 0.95, color="#E5ECE7", zorder=0)
    axes[0].axhline(0.90, color="#555555", ls=":", lw=0.7)
    axes[0].set_ylim(0, 1.03)
    axes[0].set_xticks([1, 2, 3])
    axes[1].set_xticks([1, 2, 3])
    _panel(axes[0], "a", "Empirical 90% coverage", xlabel="Realized Ry tertile", ylabel="Coverage")
    _panel(axes[1], "b", "Normalized interval width", xlabel="Realized Ry tertile", ylabel="Width / target scale")

    sk = (
        skill.loc[skill.policy.isin(policies)]
        .groupby(["policy", "supported"], observed=True, as_index=False)["skill_advantage"]
        .mean()
    )
    ev.table(4, "c", sk, f"Mean surrogate skill advantage (MAE_mean / MAE_model) across all {len(policies)} policies")
    x = np.arange(len(policies))
    for offset, sup, lbl, col in [(-0.18, True, "Supported", "#267D72"), (0.18, False, "Unsupported", "#B99561")]:
        part = sk.loc[sk.supported.eq(sup)].set_index("policy").reindex(policies)
        axes[2].bar(x + offset, part["skill_advantage"], width=0.34, label=lbl, color=col)
    axes[2].axhline(1.0, color="#555555", ls="--", lw=0.7)
    axes[2].set_ylim(0, max(2.3, float(sk["skill_advantage"].max()) * 1.18))
    axes[2].set_xticks(x, [policy_label(p) for p in policies], rotation=42, ha="right", fontsize=5.3)
    _panel(axes[2], "c", "Gate skill monitor", ylabel="Skill (MAE_mean / MAE_model)")
    axes[2].legend(fontsize=5.2, loc="upper right", ncol=2)

    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="outside upper center", ncol=min(5, len(policies)), fontsize=5.2, frameon=False)
    ev.save(
        4,
        fig,
        f"Figure S4 | Calibration and informativeness-gate audit across all {len(policies)} configured strategies. "
        "a, Empirical 90% coverage vs realized target-severity tertile. b, Normalized interval width. "
        "c, Surrogate skill ratio split by gate support (>1 indicates improvement over training mean).",
    )


def fig_s5_robustness_and_winrate(ev: SupplementaryEvidence) -> None:
    """Fig. S5: ID vs OOD robustness and cell-level win rate over BO-EI across ALL configured policies."""
    metrics = ev.read(ev.campaign_root / "diagnostics/metrics.csv")
    policies = ev.policy_order(metrics)
    baseline = "ei" if "ei" in policies else policies[0]
    non_baseline = [p for p in policies if p != baseline]

    # Panel a: Random (ID) vs OOD (S1/S2/S3) discovery AUC for all policies
    id_df = (
        metrics.loc[metrics.scenario.eq("random") & metrics.policy.isin(policies)]
        .groupby(["task_id", "seed", "policy"], observed=True, as_index=False)
        .normalized_discovery_auc.mean()
        .groupby(["seed", "policy"], observed=True, as_index=False)
        .normalized_discovery_auc.mean()
        .groupby("policy", as_index=False)
        .normalized_discovery_auc.mean()
        .rename(columns={"normalized_discovery_auc": "id_auc"})
    )
    ood_df = (
        metrics.loc[metrics.scenario.isin(["S1", "S2", "S3"]) & metrics.policy.isin(policies)]
        .groupby(["task_id", "seed", "policy"], observed=True, as_index=False)
        .normalized_discovery_auc.mean()
        .groupby(["seed", "policy"], observed=True, as_index=False)
        .normalized_discovery_auc.mean()
        .groupby("policy", as_index=False)
        .normalized_discovery_auc.mean()
        .rename(columns={"normalized_discovery_auc": "ood_auc"})
    )
    robust = id_df.merge(ood_df, on="policy", validate="one_to_one")
    robust["method"] = [policy_label(p) for p in robust["policy"]]
    ev.table(5, "a", robust, f"ID (random) vs OOD (S1-S3) normalized discovery AUC across all {len(policies)} policies")

    # Panel b: Cell-level win-rate vs baseline across (task_id, model_id, scenario)
    effects = paired_strategy_effects(metrics, policies=policies, baseline=baseline)
    cell_gain = (
        effects.groupby(["task_id", "model_id", "scenario", "policy"], observed=True, as_index=False)
        .gain.mean()
    )
    win_rows = []
    for pol in non_baseline:
        sub = cell_gain.loc[cell_gain.policy.eq(pol)]
        n_total = len(sub)
        n_wins = int((sub["gain"] > 0).sum())
        win_rows.append({
            "policy": pol,
            "method": policy_label(pol),
            "wins": n_wins,
            "total_cells": n_total,
            "win_rate": n_wins / max(1, n_total),
            "mean_cell_gain": float(sub["gain"].mean()),
        })
    win_df = pd.DataFrame(win_rows)
    ev.table(5, "b", win_df, f"Task-model-scenario cell win rate vs {policy_label(baseline)}")

    fig, axes = plt.subplots(1, 2, figsize=(190 / 25.4, 84 / 25.4), layout="constrained")
    ax = axes[0]
    _scatter_with_clean_labels(ax, robust, "id_auc", "ood_auc")
    _panel(ax, "a", "ID vs OOD discovery efficiency", xlabel="ID discovery AUC (Random split)", ylabel="OOD discovery AUC (S1-S3 mean)")

    ax = axes[1]
    order_win = win_df.sort_values("win_rate", ascending=True).reset_index(drop=True)
    y_pos = np.arange(len(order_win))
    bcolors = [BAR_HIGHLIGHT if p == "set_sa_bo" else BAR_BASELINE for p in order_win["policy"]]
    ax.barh(y_pos, order_win["win_rate"], color=bcolors, height=0.60, edgecolor="#3C4852", linewidth=0.45)
    ax.axvline(0.50, color="#444444", ls="--", lw=0.7)
    for idx_r, row in order_win.iterrows():
        ax.text(
            row["win_rate"] + 0.02,
            idx_r,
            f"{row['wins']}/{row['total_cells']} ({row['mean_cell_gain']:+.3f})",
            va="center",
            fontsize=5.2,
        )
    ax.set_yticks(y_pos, order_win["method"], fontsize=5.8)
    ax.set_xlim(0, 1.25)
    _panel(ax, "b", f"Cell win rate vs {policy_label(baseline)}", xlabel=f"Fraction of cells beating {policy_label(baseline)}")

    ev.save(
        5,
        fig,
        f"Figure S5 | ID-versus-OOD robustness and cell-level win rates across all {len(policies)} configured campaign strategies. "
        f"a, Random (ID) vs OOD (S1-S3) normalized discovery AUC. b, Fraction of task-model-scenario cells outperforming {policy_label(baseline)}.",
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--figures", type=int, nargs="+", default=[1, 2, 3, 4, 5], choices=range(1, 6))
    args = parser.parse_args()
    _style()
    ev = SupplementaryEvidence(args.config, args.output)
    renderers = {
        1: fig_s1_hidden_clusters_and_mechanism,
        2: fig_s2_model_task_heatmaps,
        3: fig_s3_matbench_bandgap_ofm,
        4: fig_s4_calibration_and_skill,
        5: fig_s5_robustness_and_winrate,
    }
    for number in args.figures:
        renderers[number](ev)


if __name__ == "__main__":
    main()
