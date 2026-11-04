from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import yaml

mpl.use("Agg")
FIGURE_DIR = Path(__file__).resolve().parent


def load_config(config_path: Path | None = None) -> dict:
    path = (config_path or FIGURE_DIR / "Figure_S21.yaml").resolve()
    config = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(config, dict) or config.get("figure_id") != "Figure_S21":
        raise ValueError(f"Invalid Figure_S21 configuration: {path}")
    config["_root"] = path.parent
    for key, relative in config["data"].items():
        data_path = (path.parent / relative).resolve()
        if not data_path.is_relative_to(path.parent) or not data_path.is_file():
            raise ValueError(f"Invalid data.{key} path: {data_path}")
    return config


def modernize_axes(ax: plt.Axes, cfg: dict) -> None:
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    sp_w = cfg["axes_style"]["spine_width"]
    sp_c = cfg["palette"]["spine_color"]
    ax.spines["left"].set_linewidth(sp_w)
    ax.spines["bottom"].set_linewidth(sp_w)
    ax.spines["left"].set_color(sp_c)
    ax.spines["bottom"].set_color(sp_c)
    ax.tick_params(
        direction="out",
        length=cfg["axes_style"]["tick_length"],
        width=cfg["axes_style"]["tick_width"],
        colors=sp_c,
    )


def build_figure(cfg: dict | None = None) -> plt.Figure:
    if cfg is None:
        cfg = load_config()
    typo = cfg["typography"]
    pal = cfg["palette"]
    ax_st = cfg["axes_style"]
    lay = cfg["layout"]
    p_cfg = cfg["panels"]
    mpl.rcParams.update(
        {
            "font.family": [typo["font_family"]],
            "font.sans-serif": [typo["font_family"]],
            "mathtext.fontset": typo["mathtext_fontset"],
            "axes.unicode_minus": False,
            "font.size": typo["base_size"],
            "axes.labelsize": typo["axis_label_size"],
            "axes.labelweight": typo["axis_label_weight"],
            "axes.titlesize": typo["title_size"],
            "axes.titleweight": typo["title_weight"],
            "xtick.labelsize": typo["tick_label_size"],
            "ytick.labelsize": typo["tick_label_size"],
            "legend.fontsize": typo["legend_size"],
            "axes.linewidth": ax_st["spine_width"],
        }
    )
    c_tgt = pal["target_primary"]
    c_cov = pal["covariate_primary"]
    c_tgt_hi = pal["target_extreme"]
    c_obs = pal["observed_primary"]
    c_mod = pal["model_primary"]
    c_w = cfg["canvas"]["width_inches"]
    c_h = cfg["canvas"]["height_inches"]
    dpi = cfg["canvas"]["dpi"]
    fig = plt.figure(figsize=(c_w, c_h), dpi=dpi, facecolor=cfg["canvas"]["facecolor"])
    gt = lay["gs_top"]
    gs_top = fig.add_gridspec(
        1,
        2,
        left=gt["left"],
        right=gt["right"],
        top=gt["top"],
        bottom=gt["bottom"],
        width_ratios=gt["width_ratios"],
        wspace=gt["wspace"],
    )
    gb = lay["gs_bot"]
    gs_bot = fig.add_gridspec(
        1,
        2,
        left=gb["left"],
        right=gb["right"],
        top=gb["top"],
        bottom=gb["bottom"],
        width_ratios=gb["width_ratios"],
        wspace=gb["wspace"],
    )
    root = cfg.get("_root", FIGURE_DIR)
    df_a = pd.read_csv(root / cfg["data"]["panel_a_specifications"])
    df_b = pd.read_csv(root / cfg["data"]["panel_b_contrasts"])
    df_c = pd.read_csv(root / cfg["data"]["panel_c_observed_vs_model"])
    df_d = pd.read_csv(root / cfg["data"]["panel_d_protocol_observed"])
    eb_lw = ax_st["errorbar_linewidth"]
    eb_cap = ax_st["errorbar_capsize"]
    m_sz1 = ax_st["marker_size_primary"]
    m_sz2 = ax_st["marker_size_secondary"]
    p_a = p_cfg["panel_a"]
    ax_a = fig.add_subplot(gs_top[0, 0])
    modernize_axes(ax_a, cfg)
    df_a_rev = df_a.iloc[::-1].reset_index(drop=True)
    y_a = np.arange(len(df_a_rev))
    off_a = 0.18
    ax_a.axvline(0, color=pal["neutral_gray"], linestyle="--", linewidth=1.3, zorder=1)
    main_by = df_a[df_a["specification_id"] == "main"]["beta_y"].iloc[0]
    main_by_low = df_a[df_a["specification_id"] == "main"]["beta_y_ci_low"].iloc[0]
    main_by_high = df_a[df_a["specification_id"] == "main"]["beta_y_ci_high"].iloc[0]
    ax_a.axvline(main_by, color=c_tgt, linestyle=":", linewidth=1.5, alpha=0.8, zorder=1)
    ax_a.axvspan(main_by_low, main_by_high, color=c_tgt, alpha=0.08, zorder=0)
    ax_a.errorbar(
        df_a_rev["beta_y"],
        y_a + off_a,
        xerr=[
            df_a_rev["beta_y"] - df_a_rev["beta_y_ci_low"],
            df_a_rev["beta_y_ci_high"] - df_a_rev["beta_y"],
        ],
        fmt="o",
        color=c_tgt,
        ecolor=c_tgt,
        elinewidth=eb_lw,
        capsize=eb_cap,
        markersize=m_sz1,
        label="Target $\\beta_y$",
        zorder=3,
    )
    ax_a.errorbar(
        df_a_rev["beta_x"],
        y_a - off_a,
        xerr=[
            df_a_rev["beta_x"] - df_a_rev["beta_x_ci_low"],
            df_a_rev["beta_x_ci_high"] - df_a_rev["beta_x"],
        ],
        fmt="s",
        color=c_cov,
        ecolor=c_cov,
        elinewidth=eb_lw - 0.3,
        capsize=eb_cap,
        markersize=m_sz2,
        label="Covariate $\\beta_x$",
        zorder=3,
    )
    for i, r in df_a_rev.iterrows():
        ax_a.text(
            1.3,
            i,
            f"$R^2={r['R2'] * 100:.1f}\\%$",
            ha="right",
            va="center",
            fontsize=typo["annotation_size"] - 1.0,
            fontweight="bold",
            color=pal["text_dark"],
        )
    ax_a.set_yticks(y_a)
    ax_a.set_yticklabels(
        df_a_rev["specification_label"], fontsize=typo["tick_label_size"], fontweight="bold"
    )
    ax_a.set_xlabel(
        p_a["xlabel"], fontsize=typo["axis_label_size"], fontweight=typo["axis_label_weight"]
    )
    ax_a.set_xlim(p_a["xlim"])
    ax_a.set_xticks(p_a["xticks"])
    ax_a.set_ylim(-0.6, 5.6)
    ax_a.set_title(
        p_a["title"],
        fontsize=typo["title_size"],
        pad=typo["title_pad"],
        fontweight=typo["title_weight"],
    )
    ax_a.legend(
        loc="lower left",
        bbox_to_anchor=(0.02, 0.04),
        frameon=True,
        facecolor="white",
        edgecolor=pal["badge_edge"],
        fontsize=typo["legend_size"] - 0.5,
    )
    tag_a = lay["panel_tags"]["a"]
    fig.text(
        tag_a["x"],
        tag_a["y"],
        tag_a["text"],
        fontsize=typo["panel_tag_size"],
        fontweight=typo["panel_tag_weight"],
        va="top",
    )
    p_b = p_cfg["panel_b"]
    ax_b = fig.add_subplot(gs_top[0, 1])
    modernize_axes(ax_b, cfg)
    specs_b_order = ["ratio", "anch", "drop_Rx15_Ry25", "drop_Rx15", "main"]
    y_b = np.arange(len(specs_b_order))
    off_b = 0.22
    ax_b.axvline(1.0, color=pal["neutral_gray"], linestyle="--", linewidth=1.3, zorder=1)
    labels_b = []
    for idx, s_id in enumerate(specs_b_order):
        sub = df_b[df_b["specification_id"] == s_id]
        labels_b.append(sub["specification_label"].iloc[0])
        r_tgt = sub[sub["contrast_id"] == "ratio_to_random_split_tgt80"].iloc[0]
        ax_b.errorbar(
            r_tgt["estimate"],
            idx + off_b,
            xerr=[
                [r_tgt["estimate"] - r_tgt["ci95_low"]],
                [r_tgt["ci95_high"] - r_tgt["estimate"]],
            ],
            fmt="o",
            color=c_tgt,
            ecolor=c_tgt,
            elinewidth=eb_lw,
            capsize=eb_cap,
            markersize=m_sz1,
            label="Target 80th ($R_y=11.8$)" if idx == len(specs_b_order) - 1 else None,
            zorder=3,
        )
        r_cov = sub[sub["contrast_id"] == "ratio_to_random_split_cov80"].iloc[0]
        ax_b.errorbar(
            r_cov["estimate"],
            idx,
            xerr=[
                [r_cov["estimate"] - r_cov["ci95_low"]],
                [r_cov["ci95_high"] - r_cov["estimate"]],
            ],
            fmt="s",
            color=c_cov,
            ecolor=c_cov,
            elinewidth=eb_lw - 0.3,
            capsize=eb_cap,
            markersize=m_sz2,
            label="Covariate 80th ($R_x=5.5$)" if idx == len(specs_b_order) - 1 else None,
            zorder=3,
        )
        r_hi = sub[sub["contrast_id"] == "ratio_to_random_split_tgt_hi"].iloc[0]
        ax_b.errorbar(
            r_hi["estimate"],
            idx - off_b,
            xerr=[[r_hi["estimate"] - r_hi["ci95_low"]], [r_hi["ci95_high"] - r_hi["estimate"]]],
            fmt="^",
            color=c_tgt_hi,
            ecolor=c_tgt_hi,
            elinewidth=eb_lw - 0.3,
            capsize=eb_cap,
            markersize=m_sz1,
            label="Target extreme ($R_y=22.9$)" if idx == len(specs_b_order) - 1 else None,
            zorder=3,
        )
    ax_b.set_yticks(y_b)
    ax_b.set_yticklabels(labels_b, fontsize=typo["tick_label_size"], fontweight="bold")
    ax_b.set_xlabel(
        p_b["xlabel"], fontsize=typo["axis_label_size"], fontweight=typo["axis_label_weight"]
    )
    ax_b.set_xlim(p_b["xlim"])
    ax_b.set_xticks(p_b["xticks"])
    ax_b.set_ylim(-0.6, 4.6)
    ax_b.set_title(
        p_b["title"],
        fontsize=typo["title_size"],
        pad=typo["title_pad"],
        fontweight=typo["title_weight"],
    )
    ax_b.legend(
        loc="lower right",
        frameon=True,
        facecolor="white",
        edgecolor=pal["badge_edge"],
        fontsize=typo["legend_size"] - 1.0,
    )
    tag_b = lay["panel_tags"]["b"]
    fig.text(
        tag_b["x"],
        tag_b["y"],
        tag_b["text"],
        fontsize=typo["panel_tag_size"],
        fontweight=typo["panel_tag_weight"],
        va="top",
    )
    p_c = p_cfg["panel_c"]
    ax_c = fig.add_subplot(gs_bot[0, 0])
    modernize_axes(ax_c, cfg)
    df_c_rev = df_c.iloc[::-1].reset_index(drop=True)
    y_c = np.arange(len(df_c_rev))
    off_c = 0.16
    ax_c.axvline(1.0, color=pal["neutral_gray"], linestyle="--", linewidth=1.3, zorder=1)
    ax_c.errorbar(
        df_c_rev["obs_estimate"],
        y_c + off_c,
        xerr=[
            df_c_rev["obs_estimate"] - df_c_rev["obs_ci_low"],
            df_c_rev["obs_ci_high"] - df_c_rev["obs_estimate"],
        ],
        fmt="D",
        color=c_obs,
        ecolor=c_obs,
        elinewidth=eb_lw,
        capsize=eb_cap,
        markersize=m_sz1 + 0.5,
        label="Observed (non-parametric)",
        zorder=3,
    )
    ax_c.errorbar(
        df_c_rev["model_estimate"],
        y_c - off_c,
        xerr=[
            df_c_rev["model_estimate"] - df_c_rev["model_ci_low"],
            df_c_rev["model_ci_high"] - df_c_rev["model_estimate"],
        ],
        fmt="o",
        color=c_mod,
        ecolor=c_mod,
        elinewidth=eb_lw,
        capsize=eb_cap,
        markersize=m_sz1,
        label="Model-based (regression)",
        zorder=3,
    )
    for i, r in df_c_rev.iterrows():
        txt_obs = f"{r['obs_estimate']:.2f}"
        txt_mod = f"{r['model_estimate']:.2f}"
        ax_c.text(
            r["obs_ci_high"] + 0.12,
            i + off_c,
            txt_obs,
            ha="left",
            va="center",
            fontsize=typo["annotation_size"] - 0.5,
            fontweight="bold",
            color=c_obs,
        )
        ax_c.text(
            r["model_ci_high"] + 0.12,
            i - off_c,
            txt_mod,
            ha="left",
            va="center",
            fontsize=typo["annotation_size"] - 0.5,
            fontweight="bold",
            color=c_mod,
        )
    ax_c.set_yticks(y_c)
    ax_c.set_yticklabels(
        df_c_rev["comparison"], fontsize=typo["tick_label_size"], fontweight="bold"
    )
    ax_c.set_xlabel(
        p_c["xlabel"], fontsize=typo["axis_label_size"], fontweight=typo["axis_label_weight"]
    )
    ax_c.set_xlim(p_c["xlim"])
    ax_c.set_xticks(p_c["xticks"])
    ax_c.set_ylim(-0.6, 2.6)
    ax_c.set_title(
        p_c["title"],
        fontsize=typo["title_size"],
        pad=typo["title_pad"],
        fontweight=typo["title_weight"],
    )
    ax_c.legend(
        loc="upper right",
        bbox_to_anchor=(0.88, 0.96),
        frameon=True,
        facecolor="white",
        edgecolor=pal["badge_edge"],
        fontsize=typo["legend_size"] - 0.5,
    )
    tag_c = lay["panel_tags"]["c"]
    fig.text(
        tag_c["x"],
        tag_c["y"],
        tag_c["text"],
        fontsize=typo["panel_tag_size"],
        fontweight=typo["panel_tag_weight"],
        va="top",
    )
    p_d = p_cfg["panel_d"]
    ax_d = fig.add_subplot(gs_bot[0, 1])
    modernize_axes(ax_d, cfg)
    df_d_rev = df_d.iloc[::-1].reset_index(drop=True)
    y_d = np.arange(len(df_d_rev))
    ax_d.axvline(1.0, color=pal["neutral_gray"], linestyle="--", linewidth=1.3, zorder=1)
    for i, r in df_d_rev.iterrows():
        ax_d.errorbar(
            r["median"],
            i,
            xerr=[[r["median"] - r["range_low"]], [r["range_high"] - r["median"]]],
            fmt="D",
            color=c_obs,
            ecolor=c_obs,
            elinewidth=eb_lw,
            capsize=eb_cap,
            markersize=m_sz1,
            zorder=3,
        )
        val_txt = f"{r['median']:.2f}×"
        ax_d.text(
            r["range_high"] + 0.18,
            i,
            val_txt,
            ha="left",
            va="center",
            fontsize=typo["annotation_size"] - 0.5,
            fontweight="bold",
            color=c_obs,
        )
    ax_d.set_yticks(y_d)
    ax_d.set_yticklabels(df_d_rev["protocol"], fontsize=typo["tick_label_size"], fontweight="bold")
    ax_d.set_xlabel(
        p_d["xlabel"], fontsize=typo["axis_label_size"], fontweight=typo["axis_label_weight"]
    )
    ax_d.set_xlim(p_d["xlim"])
    ax_d.set_xticks(p_d["xticks"])
    ax_d.set_ylim(-0.6, 5.6)
    ax_d.set_title(
        p_d["title"],
        fontsize=typo["title_size"],
        pad=typo["title_pad"],
        fontweight=typo["title_weight"],
    )
    bd = p_d["badge"]
    ax_d.text(
        bd["x"],
        bd["y"],
        bd["text"],
        transform=ax_d.transAxes,
        va="bottom",
        ha="right",
        fontsize=typo["badge_size"] - 0.5,
        fontweight="bold",
        color=pal["spine_color"],
        bbox={
            "boxstyle": "round,pad=0.35",
            "facecolor": pal["badge_bg"],
            "edgecolor": pal["badge_edge"],
            "lw": 1.2,
        },
    )
    tag_d = lay["panel_tags"]["d"]
    fig.text(
        tag_d["x"],
        tag_d["y"],
        tag_d["text"],
        fontsize=typo["panel_tag_size"],
        fontweight=typo["panel_tag_weight"],
        va="top",
    )
    return fig


def render(output: Path | None = None, *, dpi: int = 600, config_path: Path | None = None) -> Path:
    target = Path(output) if output is not None else FIGURE_DIR / "reproduced/Figure_S21.png"
    if target.suffix.lower() != ".png" or dpi <= 0:
        raise ValueError("Output must be a .png file and dpi must be positive")
    cfg = load_config(config_path)
    cfg["canvas"]["dpi"] = dpi
    fig = build_figure(cfg)
    try:
        target.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(target, dpi=dpi, format="png")
    finally:
        plt.close(fig)
    return target


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--dpi", type=int, default=600)
    parser.add_argument("--config", type=Path)
    args = parser.parse_args()
    print(render(output=args.output, dpi=args.dpi, config_path=args.config))
    return 0
