from __future__ import annotations

from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

mpl.use("Agg")
PLOT_DIR = Path(__file__).resolve().parent
mpl.rcParams.update(
    {
        "font.family": ["Times New Roman"],
        "font.sans-serif": ["Times New Roman"],
        "mathtext.fontset": "stix",
        "axes.unicode_minus": False,
        "font.size": 8.0,
        "axes.labelsize": 8.5,
        "axes.titlesize": 9.0,
        "xtick.labelsize": 7.5,
        "ytick.labelsize": 7.5,
        "legend.fontsize": 7.5,
        "figure.titlesize": 10.0,
        "lines.linewidth": 1.1,
        "lines.markersize": 5,
        "axes.linewidth": 0.7,
    }
)


def modernize_axes(ax: plt.Axes) -> None:
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_linewidth(0.7)
    ax.spines["bottom"].set_linewidth(0.7)
    ax.spines["left"].set_color("#222222")
    ax.spines["bottom"].set_color("#222222")
    ax.tick_params(direction="out", length=3.0, width=0.7, colors="#222222")


def render(output: Path | None = None, *, dpi: int = 600, data_path: Path | None = None) -> Path:
    csv_path = (
        data_path or PLOT_DIR / "source_data/protocol_robustness/S7_source_data_with_PanelD.csv"
    )
    target = Path(output) if output is not None else PLOT_DIR / "Figure_S7_Protocol_Robustness.png"
    if target.suffix.lower() != ".png" or dpi <= 0:
        raise ValueError("Output must be a .png file and dpi must be positive")
    df = pd.read_csv(csv_path)
    df["estimate"] = pd.to_numeric(df["estimate"], errors="coerce")
    df["ci95_low"] = pd.to_numeric(df["ci95_low"], errors="coerce")
    df["ci95_high"] = pd.to_numeric(df["ci95_high"], errors="coerce")
    df["p_value"] = pd.to_numeric(df["p_value"], errors="coerce")
    fig = plt.figure(figsize=(7.2, 6.4), dpi=dpi)
    gs = fig.add_gridspec(
        2,
        2,
        width_ratios=[1.18, 0.82],
        height_ratios=[1.0, 1.18],
        wspace=0.34,
        hspace=0.38,
        left=0.08,
        right=0.96,
        top=0.94,
        bottom=0.08,
    )
    C_RY = "#D95F02"
    C_RX = "#1B9E77"
    C_PROT = "#7570B3"
    C_BASE = "#999999"
    C_FULL = "#2B5C8F"
    gs_a = gs[0, 0].subgridspec(1, 2, width_ratios=[1.15, 0.95], wspace=0.42)
    ax_a1 = fig.add_subplot(gs_a[0, 0])
    ax_a2 = fig.add_subplot(gs_a[0, 1])
    modernize_axes(ax_a1)
    modernize_axes(ax_a2)
    main_by = df[(df["specification"] == "protocol_D1_main") & (df["quantity"] == "beta_y")].iloc[0]
    main_bx = df[(df["specification"] == "protocol_D1_main") & (df["quantity"] == "beta_x")].iloc[0]
    fe_by = df[
        (df["specification"] == "protocol_D1_with_protocol_FE") & (df["quantity"] == "beta_y")
    ].iloc[0]
    fe_bx = df[
        (df["specification"] == "protocol_D1_with_protocol_FE") & (df["quantity"] == "beta_x")
    ].iloc[0]
    y_pos = [3, 2, 1, 0]
    ests = [main_by["estimate"], fe_by["estimate"], main_bx["estimate"], fe_bx["estimate"]]
    lows = [main_by["ci95_low"], fe_by["ci95_low"], main_bx["ci95_low"], fe_bx["ci95_low"]]
    highs = [main_by["ci95_high"], fe_by["ci95_high"], main_bx["ci95_high"], fe_bx["ci95_high"]]
    colors = [C_RY, C_RY, C_RX, C_RX]
    labels = [
        "Target $\\beta_y$ (Main)",
        "Target $\\beta_y$ (+Protocol FE)",
        "Covariate $\\beta_x$ (Main)",
        "Covariate $\\beta_x$ (+Protocol FE)",
    ]
    ax_a1.axvline(0, color="#888888", linestyle="--", linewidth=0.7, zorder=1)
    for i in range(4):
        ax_a1.errorbar(
            ests[i],
            y_pos[i],
            xerr=[[ests[i] - lows[i]], [highs[i] - ests[i]]],
            fmt="o",
            color=colors[i],
            ecolor=colors[i],
            elinewidth=1.4,
            capsize=3,
            capthick=1.0,
            markersize=4.8,
            zorder=3,
        )
        ax_a1.text(
            ests[i],
            y_pos[i] + 0.22,
            f"{ests[i]:.2f}",
            ha="center",
            va="bottom",
            fontsize=6.8,
            color="#222222",
        )
    ax_a1.set_yticks(y_pos)
    ax_a1.set_yticklabels(labels, fontsize=7.2)
    ax_a1.set_xlabel("Standardized coefficient ($\\beta$)", fontsize=8.0)
    ax_a1.set_xlim(-0.35, 1.05)
    ax_a1.set_title("Regression adjustment", fontsize=8.5, pad=6, fontweight="bold")
    r2_base = 0.1256 * 100
    r2_base_prot = 0.3924 * 100
    r2_main = 0.5171 * 100
    r2_main_prot = 0.5264 * 100
    x_bars = [0, 0.9, 2.2, 3.1]
    bar_vals = [r2_base, r2_base_prot, r2_main, r2_main_prot]
    bar_colors = [C_BASE, C_PROT, C_FULL, "#17365D"]
    bars = ax_a2.bar(
        x_bars, bar_vals, color=bar_colors, width=0.72, zorder=3, edgecolor="#222222", linewidth=0.6
    )
    ax_a2.set_ylabel("Variance explained, $R^2$ (%)", fontsize=8.0)
    ax_a2.set_xticks([0.45, 2.65])
    ax_a2.set_xticklabels(
        ["Baseline\n(Task+Model)", "Full model" + "\n" + "($+R_x, R_y$)"], fontsize=7.2
    )
    ax_a2.set_ylim(0, 68)
    ax_a2.set_title("Protocol $R^2$ increment", fontsize=8.5, pad=6, fontweight="bold")
    ax_a2.annotate(
        "",
        xy=(0.9, r2_base_prot + 2.5),
        xytext=(0, r2_base_prot + 2.5),
        arrowprops={"arrowstyle": "-", "color": "#222222", "lw": 0.7},
    )
    ax_a2.text(
        0.45,
        r2_base_prot + 4.0,
        "+26.7%",
        ha="center",
        va="bottom",
        fontsize=6.8,
        fontweight="bold",
        color=C_PROT,
    )
    ax_a2.annotate(
        "",
        xy=(3.1, r2_main_prot + 2.5),
        xytext=(2.2, r2_main_prot + 2.5),
        arrowprops={"arrowstyle": "-", "color": "#222222", "lw": 0.7},
    )
    ax_a2.text(
        2.65,
        r2_main_prot + 4.0,
        "+0.9%",
        ha="center",
        va="bottom",
        fontsize=6.8,
        fontweight="bold",
        color="#222222",
    )
    for b, v in zip(bars, bar_vals):
        ax_a2.text(
            b.get_x() + b.get_width() / 2,
            v + 1.2,
            f"{v:.1f}%",
            ha="center",
            va="bottom",
            fontsize=6.5,
        )
    fig.text(0.04, 0.965, "a", fontsize=12, fontweight="bold", va="top")
    ax_b = fig.add_subplot(gs[0, 1])
    modernize_axes(ax_b)
    d2_ry = df[
        (df["specification"] == "protocol_D2") & (df["quantity"] == "R2_of_Ry_on_protocol")
    ].iloc[0]
    d2_rx = df[
        (df["specification"] == "protocol_D2") & (df["quantity"] == "R2_of_Rx_on_protocol")
    ].iloc[0]
    d2_lry = df[
        (df["specification"] == "protocol_D2") & (df["quantity"] == "R2_of_log_Ry_on_protocol")
    ].iloc[0]
    d2_lrx = df[
        (df["specification"] == "protocol_D2") & (df["quantity"] == "R2_of_log_Rx_on_protocol")
    ].iloc[0]
    b_pos = [1, 0]
    b_ests = [d2_ry["estimate"] * 100, d2_rx["estimate"] * 100]
    b_lows = [d2_ry["ci95_low"] * 100, d2_rx["ci95_low"] * 100]
    b_highs = [d2_ry["ci95_high"] * 100, d2_rx["ci95_high"] * 100]
    b_cols = [C_RY, C_RX]
    ax_b.bar(
        b_pos,
        b_ests,
        yerr=[
            [b_ests[i] - b_lows[i] for i in range(2)],
            [b_highs[i] - b_ests[i] for i in range(2)],
        ],
        color=b_cols,
        width=0.52,
        error_kw={"capsize": 3.5, "ecolor": "#222222", "elinewidth": 1.2},
        edgecolor="#222222",
        linewidth=0.6,
        zorder=3,
    )
    ax_b.scatter(
        b_pos,
        [d2_lry["estimate"] * 100, d2_lrx["estimate"] * 100],
        color="white",
        edgecolor="#222222",
        s=30,
        zorder=4,
        marker="D",
        label="$\\ln R$ transform",
    )
    ax_b.set_xticks(b_pos)
    ax_b.set_xticklabels(
        ["Target severity" + "\n" + "($R_y$)", "Covariate severity" + "\n" + "($R_x$)"],
        fontsize=7.2,
    )
    ax_b.set_ylabel("Variance explained by protocol, $R^2$ (%)", fontsize=8.0)
    ax_b.set_ylim(0, 88)
    ax_b.set_title("Protocol share in severities", fontsize=8.5, pad=6, fontweight="bold")
    ax_b.legend(loc="upper right", frameon=False, fontsize=6.8)
    for i, (p, est) in enumerate(zip(b_pos, b_ests)):
        ax_b.text(
            p,
            b_highs[i] + 3.0,
            f"{est:.1f}%\n[{b_lows[i]:.0f}–{b_highs[i]:.0f}%]",
            ha="center",
            va="bottom",
            fontsize=6.8,
            fontweight="bold",
            color=b_cols[i],
        )
    fig.text(0.535, 0.965, "b", fontsize=12, fontweight="bold", va="top")
    ax_c = fig.add_subplot(gs[1, 0])
    modernize_axes(ax_c)
    d3_specs = [
        ("All protocols (Main)", "protocol_D1_main", 80),
        ("Omit LOCO", "protocol_D3_omit_LOCO", 40),
        ("Omit Target extrap.", "protocol_D3_omit_Target_extrapolation", 72),
        ("Omit SparseY (single)", "protocol_D3_omit_SparseY_single", 72),
        ("Omit SparseY (cluster)", "protocol_D3_omit_SparseY_cluster", 72),
        ("Omit SparseX (single)", "protocol_D3_omit_SparseX_single", 72),
        ("Omit SparseX (cluster)", "protocol_D3_omit_SparseX_cluster", 72),
    ]
    c_names, c_by, c_by_low, c_by_high = ([], [], [], [])
    c_bx, c_bx_low, c_bx_high, c_n = ([], [], [], [])
    for label, spec, n in reversed(d3_specs):
        row_y = df[(df["specification"] == spec) & (df["quantity"] == "beta_y")].iloc[0]
        row_x = df[(df["specification"] == spec) & (df["quantity"] == "beta_x")].iloc[0]
        c_names.append(label)
        c_by.append(row_y["estimate"])
        c_by_low.append(row_y["ci95_low"])
        c_by_high.append(row_y["ci95_high"])
        c_bx.append(row_x["estimate"])
        c_bx_low.append(row_x["ci95_low"])
        c_bx_high.append(row_x["ci95_high"])
        c_n.append(n)
    y_c = np.arange(len(c_names))
    ax_c.axvline(0, color="#888888", linestyle="--", linewidth=0.7, zorder=1)
    main_est = main_by["estimate"]
    ax_c.axvline(main_est, color=C_RY, linestyle=":", linewidth=0.9, alpha=0.8, zorder=1)
    ax_c.axvspan(main_by["ci95_low"], main_by["ci95_high"], color=C_RY, alpha=0.08, zorder=0)
    shift = 0.15
    ax_c.errorbar(
        c_by,
        y_c + shift,
        xerr=[np.array(c_by) - np.array(c_by_low), np.array(c_by_high) - np.array(c_by)],
        fmt="o",
        color=C_RY,
        ecolor=C_RY,
        elinewidth=1.2,
        capsize=2.5,
        markersize=4.5,
        label="Target $\\beta_y$",
        zorder=3,
    )
    ax_c.errorbar(
        c_bx,
        y_c - shift,
        xerr=[np.array(c_bx) - np.array(c_bx_low), np.array(c_bx_high) - np.array(c_bx)],
        fmt="s",
        color=C_RX,
        ecolor=C_RX,
        elinewidth=1.0,
        capsize=2.5,
        markersize=4.0,
        label="Covariate $\\beta_x$",
        zorder=3,
    )
    for y, n in zip(y_c, c_n):
        ax_c.text(1.18, y, f"N={n}", ha="left", va="center", fontsize=6.5, color="#555555")
    ax_c.set_yticks(y_c)
    ax_c.set_yticklabels(c_names, fontsize=7.2)
    ax_c.set_xlabel("Coefficient estimate (95% CI)", fontsize=8.0)
    ax_c.set_xlim(-1.6, 1.45)
    ax_c.set_title("Leave-one-protocol-out sensitivity", fontsize=8.5, pad=6, fontweight="bold")
    ax_c.legend(loc="lower left", frameon=False, fontsize=7.0)
    fig.text(0.04, 0.495, "c", fontsize=12, fontweight="bold", va="top")
    ax_d = fig.add_subplot(gs[1, 1])
    modernize_axes(ax_d)
    d4_items = [
        (
            "SparseX (single)",
            "protocol_D4_within_SparseX_single",
            "spearman_Ry_vs_error_n8",
            False,
            "P = 0.058",
        ),
        (
            "Target extrap.",
            "protocol_D4_within_Target_extrapolation",
            "spearman_Ry_vs_error_n8",
            False,
            "P = 0.083",
        ),
        (
            "SparseY (single)",
            "protocol_D4_within_SparseY_single",
            "spearman_Ry_vs_error_n8",
            False,
            "P = 0.151",
        ),
        (
            "SparseY (cluster)",
            "protocol_D4_within_SparseY_cluster",
            "spearman_Ry_vs_error_n8",
            False,
            "P = 0.299",
        ),
        ("LOCO (raw)", "protocol_D4_within_LOCO", "spearman_Ry_vs_error_n40", False, "P = 0.301"),
        (
            "SparseX (cluster)",
            "protocol_D4_within_SparseX_cluster",
            "spearman_Ry_vs_error_n8",
            False,
            "P = 0.197",
        ),
        ("---", None, None, None, None),
        (
            "LOCO (task-adj.)",
            "protocol_D4_pooled",
            "spearman_LOCO_(task_centered)_n40",
            True,
            "N = 40",
        ),
        (
            "5 single-fold (pooled)",
            "protocol_D4_pooled",
            "spearman_Five_single-fold_protocols_pooled_(task_+_protocol_centered)_n40",
            True,
            "N = 40",
        ),
        (
            "All 6 protocols (pooled)",
            "protocol_D4_pooled",
            "spearman_All_six_protocols_pooled_(task_+_protocol_centered)_n80",
            True,
            "N = 80",
        ),
    ]
    d_names, d_rho, d_low, d_high, d_pooled, d_annot = ([], [], [], [], [], [])
    for item in reversed(d4_items):
        label, spec, quant, is_p, ann = item
        if spec is None:
            continue
        row = df[(df["specification"] == spec) & (df["quantity"] == quant)].iloc[0]
        d_names.append(label)
        d_rho.append(row["estimate"])
        d_low.append(row["ci95_low"])
        d_high.append(row["ci95_high"])
        d_pooled.append(is_p)
        d_annot.append(ann)
    y_d = np.arange(len(d_names))
    ax_d.axvline(0, color="#888888", linestyle="--", linewidth=0.7, zorder=1)
    for i in range(len(d_names)):
        col = C_FULL if d_pooled[i] else C_RY
        marker = "D" if d_pooled[i] else "o"
        sz = 5.2 if d_pooled[i] else 4.2
        lw = 1.4 if d_pooled[i] else 1.0
        ax_d.errorbar(
            d_rho[i],
            y_d[i],
            xerr=[[d_rho[i] - d_low[i]], [d_high[i] - d_rho[i]]],
            fmt=marker,
            color=col,
            ecolor=col,
            elinewidth=lw,
            capsize=2.5,
            markersize=sz,
            zorder=3,
        )
        ax_d.text(1.08, y_d[i], d_annot[i], ha="left", va="center", fontsize=6.2, color="#333333")
    ax_d.axhspan(len(d_names) - 3.5, len(d_names) - 0.5, color="#F0F2F5", alpha=0.85, zorder=0)
    ax_d.text(
        -0.98,
        len(d_names) - 0.8,
        "Residual within-protocol",
        fontsize=6.5,
        fontstyle="italic",
        color="#555555",
    )
    ax_d.text(
        -0.98, 5.2, "Individual protocols (raw)", fontsize=6.5, fontstyle="italic", color="#555555"
    )
    ax_d.set_yticks(y_d)
    ax_d.set_yticklabels(d_names, fontsize=7.2)
    ax_d.set_xlabel("Spearman rank correlation ($\\rho$)", fontsize=8.0)
    ax_d.set_xlim(-1.05, 1.45)
    ax_d.set_title("Within-protocol rank correlation", fontsize=8.5, pad=6, fontweight="bold")
    fig.text(0.535, 0.495, "d", fontsize=12, fontweight="bold", va="top")
    target.parent.mkdir(parents=True, exist_ok=True)
    try:
        fig.savefig(target, dpi=dpi, format="png")
    finally:
        plt.close(fig)
    return target
