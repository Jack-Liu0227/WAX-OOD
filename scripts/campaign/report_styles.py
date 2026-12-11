"""Restyle completed Set-SA-BO reports without changing frozen simulation sources.

Run from the repository root with
``python -B -m scripts.campaign.report_styles --campaign <result directory>``.
The previous PNGs and manifest are archived before the verified new PNGs replace them.
"""

from __future__ import annotations

import argparse
import json
import os
import zipfile
from collections.abc import Mapping
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.axes import Axes
from matplotlib.figure import Figure
from matplotlib.lines import Line2D
from matplotlib.ticker import MaxNLocator
from PIL import Image

from scripts._shared.io import atomic_json, sha256
from scripts.campaign.plot_comparison import figure_name


@dataclass(frozen=True)
class StrategyStyle:
    color: str
    marker: str
    linestyle: str
    linewidth: float = 1.7


STYLES = {
    "random": StrategyStyle("#7F7F7F", "d", ":"),
    "greedy": StrategyStyle("#8C564B", "v", "--"),
    "ei": StrategyStyle("#0072B2", "^", "-", 2.0),
    "ucb": StrategyStyle("#17BECF", "s", "-."),
    "ei_global": StrategyStyle("#E69F00", "p", (0, (3, 1, 1, 1))),
    "set_ry_grid": StrategyStyle("#BC80BD", "<", ":"),
    "set_ry": StrategyStyle("#8E44AD", "D", "--"),
    "set_ry_bidir": StrategyStyle("#332288", "h", (0, (4, 1.5))),
    "set_rx": StrategyStyle("#009E73", "P", "-."),
    "set_rx_fixed": StrategyStyle("#E7298A", "X", ":"),
    "set_sa_bo": StrategyStyle("#D62728", "o", "-", 2.2),
}
GROUP = ["task_id", "model_id", "acquisition_rule"]
ROUND_COLUMNS = GROUP + ["case", "scenario", "seed", "policy", "round",
                         "top_fraction_found", "w_t"]
COVERAGE_COLUMNS = GROUP + ["policy", "axis", "bin", "coverage_90", "normalized_mean_width"]


def _line_style(policy: str) -> dict[str, Any]:
    style = STYLES[policy]
    return {
        **asdict(style),
        "markersize": 6.0 if policy == "set_sa_bo" else 4.1,
        "markerfacecolor": "white",
        "markeredgewidth": 0.9,
    }


def _trajectory(
    axis: Axes, part: pd.DataFrame, column: str, policy: str, label: str,
    marker_offset: int, *, uncertainty: bool = False,
) -> None:
    per_seed = part.groupby(["seed", "round"])[column].mean()
    means = per_seed.groupby("round").mean()
    axis.plot(means.index, means, label=label, markevery=(marker_offset % 3, 3),
              **_line_style(policy))
    if uncertainty and part.seed.nunique() > 1:
        errors = per_seed.groupby("round").sem().reindex(means.index).fillna(0)
        axis.fill_between(means.index, means - errors, means + errors,
                          color=STYLES[policy].color, alpha=0.065, linewidth=0)


def build_figure(
    group: pd.DataFrame, coverage: pd.DataFrame, names: Mapping[str, str],
) -> Figure:
    """Keep the original discovery/coverage/width values and show recorded diversity weights."""
    task, model, acquisition = (str(group[column].iloc[0]) for column in GROUP)
    policies = [policy for policy in names if policy in set(group.policy)]
    with plt.rc_context({"font.family": "sans-serif", "font.sans-serif": ["Arial", "DejaVu Sans"],
                         "font.size": 9, "axes.titlesize": 11, "axes.labelsize": 9,
                         "xtick.labelsize": 8, "ytick.labelsize": 8}):
        figure, axes = plt.subplots(2, 3, figsize=(12, 7.4))
        figure.subplots_adjust(left=0.065, right=0.985, bottom=0.235, top=0.895,
                               hspace=0.51, wspace=0.30)
        for column, scenario in enumerate(["S1", "S2", "S3"]):
            axis = axes[0, column]
            scenario_group = group.loc[group.scenario.eq(scenario)]
            for index, policy in enumerate(policies):
                part = scenario_group.loc[scenario_group.policy.eq(policy)]
                if not part.empty:
                    _trajectory(axis, part, "top_fraction_found", policy, names[policy], index,
                                uncertainty=True)
            axis.set(title=f"{scenario}: top-alloy discovery", xlabel="Round", ylim=(0, 1.02))
            axis.xaxis.set_major_locator(MaxNLocator(integer=True, nbins=4, steps=[1, 2, 5, 10]))
            if scenario_group.empty:
                axis.text(0.5, 0.5, "Not run", transform=axis.transAxes, ha="center")
        axes[0, 0].set_ylabel("Fraction of global top 5% found")

        selected = coverage.loc[coverage.task_id.eq(task) & coverage.model_id.eq(model)
                                & coverage.acquisition_rule.eq(acquisition)
                                & coverage.axis.eq("realized_r_y")]
        for policy in policies:
            part = selected.loc[selected.policy.eq(policy)].sort_values("bin")
            axes[1, 0].plot(part.bin + 1, part.coverage_90, label=names[policy],
                            **_line_style(policy))
            width = part.normalized_mean_width.where(np.isfinite(part.normalized_mean_width))
            axes[1, 1].plot(part.bin + 1, width, label=names[policy], **_line_style(policy))
            for bin_id in part.bin.loc[np.isinf(part.normalized_mean_width)]:
                axes[1, 1].text(bin_id + 1, 0.96, "∞", color=STYLES[policy].color,
                                ha="center", transform=axes[1, 1].get_xaxis_transform())
        axes[1, 0].axhspan(0.85, 0.95, color="grey", alpha=0.12, zorder=0)
        axes[1, 0].axhline(0.9, color="grey", linewidth=0.7, linestyle="--", zorder=0)
        axes[1, 0].set(title="90% interval coverage", xlabel="Realized target-severity bin",
                       ylabel="Empirical coverage", ylim=(0, 1.02), xticks=[1, 2, 3])
        axes[1, 1].set(title="Interval width", xlabel="Realized target-severity bin",
                       ylabel="Width / labelled target scale", xticks=[1, 2, 3])

        weights = group.loc[group.w_t.notna()]
        for index, policy in enumerate(policies):
            part = weights.loc[weights.policy.eq(policy)]
            if not part.empty:
                _trajectory(axes[1, 2], part, "w_t", policy, names[policy], index)
        upper = max(float(weights.w_t.max()), 0.01) * 1.10
        axes[1, 2].set(title="Batch diversity weight", xlabel="Round",
                       ylabel=r"Diversity weight $w_t$", ylim=(-0.03 * upper, upper))
        axes[1, 2].xaxis.set_major_locator(
            MaxNLocator(integer=True, nbins=4, steps=[1, 2, 5, 10])
        )
        axes[1, 2].yaxis.set_major_locator(MaxNLocator(nbins=4, steps=[1, 2, 5, 10]))
        axes[1, 2].text(0.98, 0.97, "Set strategies only", ha="right", va="top",
                        fontsize=8, color="#555555", transform=axes[1, 2].transAxes)

        handles = [Line2D([], [], label=names[policy], **_line_style(policy))
                   for policy in policies]
        figure.legend(handles=handles, loc="lower center", bbox_to_anchor=(0.5, 0.056),
                      ncol=3, frameon=False, fontsize=9, handlelength=3.0, columnspacing=2.2)
        for axis in axes.flat:
            axis.spines[["top", "right"]].set_visible(False)
            axis.grid(axis="y", alpha=0.15, linewidth=0.6)
            axis.set_axisbelow(True)
        figure.suptitle(f"{task} | {model} | {acquisition} | "
                        f"{group.seed.nunique()} seeds, {group['round'].max()} rounds", fontsize=13)
        figure.text(0.5, 0.023,
                    "Discovery: mean ± 1 SEM over seeds; cluster cases averaged within each seed.  "
                    "Intervals: pooled selected candidates.", ha="center", fontsize=8)
    return figure


def _validate_inputs(rounds: pd.DataFrame, coverage: pd.DataFrame, names: Mapping[str, str]) -> None:
    policies = set(rounds.policy)
    if policies != set(names) or policies - STYLES.keys():
        raise ValueError(f"Policy registry/style mismatch: {sorted(policies)}")
    if rounds[ROUND_COLUMNS[:-2]].isna().any().any():
        raise ValueError("Missing round identities")
    if rounds.duplicated(GROUP + ["case", "seed", "policy", "round"]).any():
        raise ValueError("Duplicate round identities")
    if not np.isfinite(rounds.top_fraction_found).all() or not rounds.top_fraction_found.between(
        0, 1
    ).all():
        raise ValueError("Discovery fractions must be finite and in [0, 1]")
    weights = rounds.w_t.dropna()
    if weights.empty or not np.isfinite(weights).all() or not weights.between(0, 1).all():
        raise ValueError("Recorded diversity weights must be finite and in [0, 1]")
    if coverage.duplicated(GROUP + ["policy", "axis", "bin"]).any():
        raise ValueError("Duplicate coverage bins")
    if coverage.coverage_90.isna().any() or not coverage.coverage_90.between(0, 1).all():
        raise ValueError("Interval coverage must be finite and in [0, 1]")
    if coverage.normalized_mean_width.isna().any() or coverage.normalized_mean_width.lt(0).any():
        raise ValueError("Interval widths must be nonnegative")
    expected = {(str(t), str(m), str(a), policy, bin_id)
                for t, m, a in rounds.groupby(GROUP).groups for policy in policies
                for bin_id in range(3)}
    realized = coverage.loc[coverage.axis.eq("realized_r_y")]
    observed = set(realized[GROUP + ["policy", "bin"]].itertuples(index=False, name=None))
    if observed != expected:
        raise ValueError("Missing or unexpected realized-severity coverage bins")


def _verify_png(path: Path) -> None:
    with Image.open(path) as image:
        if image.format != "PNG" or min(image.size) < 1000 or any(
            abs(value - 600) > 1 for value in image.info.get("dpi", (0, 0))
        ):
            raise ValueError(f"Expected a nonempty 600 dpi PNG: {path}")
        image.verify()


def restyle(campaign: Path) -> None:
    campaign = campaign.resolve(strict=True)
    manifest_path = campaign / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if manifest.get("status") != "complete" or manifest.get("protocol") != "set_sa_bo":
        raise ValueError("Restyling requires a completed Set-SA-BO campaign")
    names = manifest["method_names"]
    rounds = pd.read_csv(campaign / "data/rounds.csv", usecols=ROUND_COLUMNS)
    coverage = pd.read_csv(campaign / "diagnostics/frontier_coverage.csv", usecols=COVERAGE_COLUMNS)
    _validate_inputs(rounds, coverage, names)
    reported = campaign / "reported"
    if any(path.suffix.lower() in {".pdf", ".svg", ".tif", ".tiff", ".eps"}
           for path in reported.rglob("*")):
        raise ValueError("Reported directory contains non-PNG figure exports")
    old_hashes = manifest["artifacts_sha256"].copy()
    for member, expected in old_hashes.items():
        if sha256(campaign / member) != expected:
            raise ValueError(f"Saved artifact hash mismatch before restyling: {member}")
    timestamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    stage = campaign / "diagnostics" / f".report_style_{timestamp}"
    stage.mkdir()
    replacements = {}
    for (task, model, acquisition), group in rounds.groupby(GROUP):
        name = figure_name(task, model, acquisition)
        member = f"reported/{name}"
        if member not in old_hashes:
            raise ValueError(f"Missing original report figure: {member}")
        figure = build_figure(group, coverage, names)
        try:
            figure.savefig(stage / name, dpi=600, format="png", facecolor="white")
        finally:
            plt.close(figure)
        _verify_png(stage / name)
        replacements[member] = sha256(stage / name)
        print(f"Rendered and verified: {name}", flush=True)

    archive = campaign.parent / "_archive" / campaign.name / f"reported_before_{timestamp}.zip"
    archive.parent.mkdir(parents=True, exist_ok=True)
    renderer = Path(__file__).resolve()
    archived_hashes = {"manifest.json": sha256(manifest_path),
                       **{member: old_hashes[member] for member in replacements},
                       "restyle_campaign_report.py": sha256(renderer)}
    with zipfile.ZipFile(archive, "x", compression=zipfile.ZIP_DEFLATED) as bundle:
        bundle.write(manifest_path, "manifest.json")
        for member in replacements:
            bundle.write(campaign / member, member)
        bundle.write(renderer, "restyle_campaign_report.py")
        previous_revision = campaign / "diagnostics/report_style_revision.json"
        if previous_revision.exists():
            member = "diagnostics/report_style_revision.json"
            bundle.write(previous_revision, member)
            archived_hashes[member] = sha256(previous_revision)
        bundle.writestr("archive_manifest.json", json.dumps(archived_hashes, indent=2) + "\n")
    with zipfile.ZipFile(archive) as bundle:
        if bundle.testzip() is not None:
            raise ValueError("Previous report archive failed its integrity check")

    for member in replacements:
        os.replace(stage / Path(member).name, campaign / member)
    stage.rmdir()
    for member, expected in old_hashes.items():
        if member not in replacements and sha256(campaign / member) != expected:
            raise ValueError(f"Unrelated campaign artifact changed during restyling: {member}")
    revision = {
        "schema_version": 1,
        "created_utc": timestamp,
        "campaign_fingerprint": manifest["fingerprint"],
        "renderer": {"path": "scripts/campaign/report_styles.py",
                     "sha256": sha256(renderer), "archive_member": "restyle_campaign_report.py"},
        "reproduce": ["python", "-B", "-m", "scripts.campaign.report_styles",
                      "--campaign", str(campaign)],
        "backend": {"matplotlib": matplotlib.__version__, "pandas": pd.__version__,
                    "numpy": np.__version__},
        "input_sha256": {member: old_hashes[member] for member in
                         ("data/rounds.csv", "diagnostics/frontier_coverage.csv")},
        "figure_contract": {
            "purpose": f"Distinguish all {len(names)} strategies consistently across tasks and panels",
            "archetype": "quantitative grid",
            "export": "PNG only, 600 dpi, 12 x 7.4 inches",
            "discovery": "Unchanged: case mean within seed, then mean +/- 1 SEM over seeds",
            "intervals": "Unchanged pooled selected-candidate coverage and normalized width",
            "sixth_panel": "Recorded w_t, averaged within seed and then over seeds; replaces "
                           "the obsolete raw-uncertainty informativeness gate panel",
        },
        "strategy_styles": {policy: asdict(STYLES[policy]) for policy in names},
        "archive": {"path": os.path.relpath(archive, campaign).replace(os.sep, "/"),
                    "sha256": sha256(archive), "artifacts_sha256": archived_hashes},
        "outputs_sha256": replacements,
        "verification": {"png_count": len(replacements), "dpi": 600,
                         "unique_strategy_colors": len({STYLES[p].color for p in names}),
                         "unrelated_artifacts_unchanged": True,
                         "simulation_provenance_unchanged": True},
    }
    revision_path = campaign / "diagnostics/report_style_revision.json"
    atomic_json(revision_path, revision)
    manifest["artifacts_sha256"].update(replacements)
    manifest["artifacts_sha256"]["diagnostics/report_style_revision.json"] = sha256(revision_path)
    atomic_json(manifest_path, manifest)
    print(f"Updated {len(replacements)} report figures; original figures archived in {archive}",
          flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--campaign", type=Path, required=True)
    restyle(parser.parse_args().campaign)


if __name__ == "__main__":
    main()
