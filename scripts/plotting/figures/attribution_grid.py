from __future__ import annotations

import math
import re
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import yaml
from matplotlib.colors import Normalize

mpl.use("Agg")
FIGURE_DIR = Path(__file__).resolve().parent
FIGURE_ID = FIGURE_DIR.name
DEFAULT_CONFIG = FIGURE_DIR / f"{FIGURE_ID}.yaml"
PREDICTOR_ORDER = ("z_log_Rx", "z_log_Ry", "z_pattern_distance", "interaction")
PREDICTOR_LABELS = {
    "z_log_Rx": "Covariate shift log(Rx)",
    "z_log_Ry": "Target shift log(Ry)",
    "z_pattern_distance": "Pattern dist. d(Wx, Wx0)",
    "interaction": "Shift interaction",
}
TARGET_INFO = {
    "Figure_S4": "UTS (MPa)",
    "Figure_S5": "El (%)",
    "Figure_S6": "UTS (MPa)",
    "Figure_S7": "YS (MPa)",
    "Figure_S8": "El (%)",
    "Figure_S9": "UTS (MPa)",
    "Figure_S10": "El (%)",
}
ENV_LABELS = [
    "RandCV-0",
    "RandCV-1",
    "RandCV-2",
    "RandCV-3",
    "RandCV-4",
    "Extra.",
    "LOCO-0",
    "LOCO-1",
    "LOCO-2",
    "LOCO-3",
    "LOCO-4",
    "SX-sgl",
    "SX-cls",
    "SY-sgl",
    "SY-cls",
]


def clean_feature_label(name: str) -> str:
    s = str(name).strip()
    s = s.replace("Thermo-Mechanical Treatment Temperature(°C)", "TMT Temp (°C)")
    s = s.replace("Thermo-Mechanical Treatment Temperature()", "TMT Temp (°C)")
    s = s.replace("Thermo-Mechanical Treatment Temperature", "TMT Temp")
    s = s.replace("Solution Temperature(°C)", "Solution Temp (°C)")
    s = s.replace("Solution Temperature()", "Solution Temp (°C)")
    s = s.replace("First_Aging_Temp_C", "Aging Temp 1 (°C)")
    s = s.replace("First_Aging_Time_h", "Aging Time 1 (h)")
    s = s.replace("Second_Aging_Temp_C", "Aging Temp 2 (°C)")
    s = s.replace("Second_Aging_Time_h", "Aging Time 2 (h)")
    s = s.replace("Third_Aging_Temp_C", "Aging Temp 3 (°C)")
    s = s.replace("Third_Aging_Time_h", "Aging Time 3 (h)")
    s = s.replace("Cold_Deformation_percent", "Cold Deform. (%)")
    s = s.replace("Deformation(%)", "Deform. (%)")
    s = re.sub("Aging Temperature\\([^)]*\\)", "Aging Temp (°C)", s)
    s = s.replace("Aging Time(h)", "Aging Time (h)")
    s = s.replace("Anneal_Temp(K)", "Anneal Temp (K)")
    s = s.replace("aging temperature/K", "Aging Temp (K)")
    s = s.replace("recrystalize temperature/K", "Recryst. Temp (K)")
    s = s.replace("recrystalize time/mins", "Recryst. Time (min)")
    s = s.replace("aging time/hours", "Aging Time (h)")
    s = s.replace("CR(%)", "Cold Rolling (%)")
    s = s.replace("_", " ")
    return s


def modernize_axes(axis: plt.Axes) -> None:
    axis.spines["top"].set_visible(False)
    axis.spines["right"].set_visible(False)
    axis.spines["left"].set_linewidth(0.6)
    axis.spines["bottom"].set_linewidth(0.6)
    axis.spines["left"].set_color("#222222")
    axis.spines["bottom"].set_color("#222222")
    axis.tick_params(direction="out", length=3.0, width=0.6, colors="#222222")


def build_figure(figure_id: str) -> plt.Figure:
    cfg = yaml.safe_load(DEFAULT_CONFIG.read_text(encoding="utf-8"))
    target_unit = cfg.get("task", {}).get("target", TARGET_INFO.get(figure_id, "Target Value"))
    raw_a = pd.read_csv(FIGURE_DIR / f"source_data/{figure_id}a.csv", header=None)
    df_b = pd.read_csv(FIGURE_DIR / f"source_data/{figure_id}b.csv")
    df_d = pd.read_csv(FIGURE_DIR / f"source_data/{figure_id}d.csv")
    mpl.rcParams.update(
        {
            "font.family": ["Times New Roman"],
            "font.sans-serif": ["Times New Roman"],
            "mathtext.fontset": "stix",
            "axes.unicode_minus": False,
            "font.size": 8.5,
            "axes.labelsize": 9.5,
            "axes.titlesize": 10.0,
            "xtick.labelsize": 8.0,
            "ytick.labelsize": 8.0,
        }
    )
    fig = plt.figure(figsize=(220 / 25.4, 175 / 25.4), facecolor="white")
    grid = fig.add_gridspec(
        2, 2, left=0.14, right=0.98, bottom=0.08, top=0.95, wspace=0.62, hspace=0.34
    )
    axes = {name: fig.add_subplot(grid[i // 2, i % 2]) for i, name in enumerate("abcd")}
    feature_rows = raw_a.iloc[3:].copy()
    raw_names = feature_rows.iloc[:, 0].astype(str).tolist()
    matrix_a = feature_rows.iloc[:, 1:].apply(pd.to_numeric, errors="coerce").fillna(0.0)
    mean_shares = matrix_a.mean(axis=1) * 100.0
    summary_a = pd.DataFrame(
        {"feature_name": raw_names, "mean_pct": mean_shares, "orig_idx": np.arange(len(raw_names))}
    )
    summary_a = summary_a.sort_values("mean_pct", ascending=False).head(15).reset_index(drop=True)
    plotted_a = summary_a.iloc[::-1].reset_index(drop=True)
    colors_a = []
    for rank in range(len(plotted_a), 0, -1):
        if rank <= 3:
            colors_a.append("#1A5276")
        elif rank <= 7:
            colors_a.append("#2E86C1")
        else:
            colors_a.append("#85929E")
    clean_labels_a = [clean_feature_label(f) for f in plotted_a["feature_name"]]
    axes["a"].barh(
        np.arange(len(plotted_a)), plotted_a["mean_pct"], color=colors_a, height=0.68, zorder=3
    )
    axes["a"].set_yticks(np.arange(len(plotted_a)))
    axes["a"].set_yticklabels(clean_labels_a)
    max_pct = max(plotted_a["mean_pct"])
    axes["a"].set_xlim(0, max_pct * 1.3)
    for idx, row in plotted_a.iterrows():
        pct = float(row["mean_pct"])
        rank = len(plotted_a) - idx
        axes["a"].text(
            pct + max_pct * 0.02,
            idx,
            f"{pct:.1f}%",
            va="center",
            ha="left",
            fontsize=7.2,
            fontweight="bold" if rank <= 3 else "normal",
            color="#222222",
            zorder=4,
        )
    axes["a"].set_xlabel("Contribution to Wx (%)")
    axes["a"].grid(axis="x", alpha=0.15, linewidth=0.5, zorder=0)
    modernize_axes(axes["a"])
    y_true = df_b["y_true"]
    norm_b = Normalize(vmin=float(y_true.min()), vmax=float(y_true.max()))
    sc = axes["b"].scatter(
        df_b["plot_contribution_pct"],
        df_b["plot_y"],
        c=y_true,
        cmap="cividis",
        norm=norm_b,
        s=7.0,
        alpha=0.82,
        edgecolors="none",
        zorder=3,
    )
    clip_lim = float(df_b["contribution_clip_limit_pct"].iloc[0])
    axes["b"].set_xlim(-1.05 * clip_lim, 1.05 * clip_lim)
    axes["b"].axvline(0, color="#9E9E9E", lw=0.6, ls="--", zorder=1)
    top_b = df_b.drop_duplicates("feature_name").sort_values("display_rank")
    top_b = top_b[top_b["display_rank"] > 0]
    rank_to_name = {
        row["display_rank"]: clean_feature_label(row["feature_name"]) for _, row in top_b.iterrows()
    }
    axes["b"].set_yticks(list(rank_to_name.keys()))
    axes["b"].set_yticklabels(list(rank_to_name.values()))
    axes["b"].set_ylim(max(rank_to_name.keys()) + 0.55, min(rank_to_name.keys()) - 0.55)
    axes["b"].set_xlabel("Signed contribution to Wx (%)")
    modernize_axes(axes["b"])
    cbar_b = fig.colorbar(sc, ax=axes["b"], fraction=0.032, pad=0.015)
    cbar_b.set_label(f"Target: {target_unit}", fontsize=8.5)
    cbar_b.ax.tick_params(labelsize=7.5, length=2, width=0.5)
    cbar_b.outline.set_linewidth(0.5)
    cbar_b.outline.set_edgecolor("#777777")
    top_orig_indices = summary_a["orig_idx"].values
    sub_matrix = matrix_a.iloc[top_orig_indices].values * 100.0
    c_max = max(5.0, 5.0 * math.ceil(float(sub_matrix.max()) / 5.0))
    im_c = axes["c"].imshow(
        sub_matrix,
        cmap="Purples",
        norm=Normalize(vmin=0.0, vmax=c_max),
        aspect="auto",
        interpolation="nearest",
        zorder=2,
    )
    axes["c"].set_yticks(np.arange(len(summary_a)))
    axes["c"].set_yticklabels([clean_feature_label(f) for f in summary_a["feature_name"]])
    axes["c"].set_xticks(np.arange(15))
    axes["c"].set_xticklabels(ENV_LABELS, rotation=48, ha="right", fontsize=7.5)
    axes["c"].set_xlabel("Split environment")
    for bnd in (4.5, 5.5, 10.5, 12.5):
        axes["c"].axvline(bnd, color="#B0BEC5", lw=0.5, zorder=3)
    modernize_axes(axes["c"])
    cbar_c = fig.colorbar(im_c, ax=axes["c"], fraction=0.032, pad=0.015)
    cbar_c.set_label("100 Rk / Wx (%)", fontsize=8.5)
    cbar_c.ax.tick_params(labelsize=7.5, length=2, width=0.5)
    cbar_c.outline.set_linewidth(0.5)
    cbar_c.outline.set_edgecolor("#777777")
    frame_d = df_d.set_index("predictor").loc[list(PREDICTOR_ORDER)].reset_index()
    y_pos_d = np.arange(len(frame_d))[::-1]
    axes["d"].axvspan(-0.02, 0.02, color="#ECEFF1", alpha=0.7, zorder=0)
    axes["d"].axvline(0, color="#78909C", ls="--", lw=0.75, zorder=1)
    min_x, max_x = (float(frame_d["ci_low"].min()), float(frame_d["ci_high"].max()))
    span_x = max(0.1, max_x - min_x)
    for y_pos, row in zip(y_pos_d, frame_d.itertuples(index=False)):
        axes["d"].plot([row.ci_low, row.ci_high], [y_pos, y_pos], color="#1B4F72", lw=1.2, zorder=2)
        axes["d"].plot(
            [row.ci_low, row.ci_low], [y_pos - 0.1, y_pos + 0.1], color="#1B4F72", lw=1.2, zorder=2
        )
        axes["d"].plot(
            [row.ci_high, row.ci_high],
            [y_pos - 0.1, y_pos + 0.1],
            color="#1B4F72",
            lw=1.2,
            zorder=2,
        )
        ci50_low = row.estimate - (row.estimate - row.ci_low) * 0.35
        ci50_high = row.estimate + (row.ci_high - row.estimate) * 0.35
        axes["d"].plot(
            [ci50_low, ci50_high],
            [y_pos, y_pos],
            color="#2E86C1",
            lw=3.6,
            solid_capstyle="round",
            zorder=3,
        )
        axes["d"].plot(
            row.estimate,
            y_pos,
            "D",
            color="#1B4F72",
            markeredgecolor="white",
            markeredgewidth=1.0,
            ms=5.5,
            zorder=4,
        )
        axes["d"].text(
            row.ci_high + span_x * 0.03,
            y_pos,
            f"{row.estimate:+.2f} [{row.ci_low:.2f}, {row.ci_high:.2f}]",
            va="center",
            ha="left",
            fontsize=7.2,
            color="#222222",
            zorder=5,
        )
    axes["d"].set_yticks(y_pos_d)
    axes["d"].set_yticklabels([PREDICTOR_LABELS[v] for v in frame_d["predictor"]])
    axes["d"].set_xlim(min_x - span_x * 0.08, max_x + span_x * 0.5)
    axes["d"].set_xlabel("Effect estimate")
    axes["d"].grid(axis="x", alpha=0.15, linewidth=0.5, zorder=0)
    modernize_axes(axes["d"])
    for name, ax in axes.items():
        ax.text(
            -0.25 if name in ("a", "c") else -0.16,
            1.04,
            name,
            transform=ax.transAxes,
            fontsize=13,
            fontweight="bold",
            va="bottom",
            clip_on=False,
        )
    return fig


def render(output: Path | None = None, dpi: int = 600) -> Path:
    target = (output or FIGURE_DIR / "reproduced" / f"{FIGURE_ID}.png").resolve()
    target.parent.mkdir(parents=True, exist_ok=True)
    fig = build_figure(FIGURE_ID)
    fig.savefig(target, dpi=dpi, format="png", facecolor="white", bbox_inches="tight")
    plt.close(fig)
    return target
