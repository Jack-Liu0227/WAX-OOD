"""Reproduce finalized Figure 5 Ti-UTS WaX attribution panels."""

from __future__ import annotations

import math
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import yaml
from matplotlib.colors import Normalize, PowerNorm
from PIL import Image

FIGURE_DIR = Path(__file__).resolve().parent
DEFAULT_CONFIG = FIGURE_DIR / "Figure_5.yaml"


def load_config(path: Path = DEFAULT_CONFIG) -> dict:
    config = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(config, dict) or config.get("figure_id") != FIGURE_ID:
        raise ValueError(f"invalid {FIGURE_ID} config: {path}")
    return config


def configure(config: dict) -> None:
    font = config["font"]
    family = list(font.get("family", ["Times New Roman"]))
    mpl.rcParams.update(
        {
            "font.family": family,
            "font.sans-serif": family,
            "mathtext.fontset": font.get("mathtext_family", "stix"),
            "axes.unicode_minus": False,
            "font.weight": "bold",
            "axes.labelweight": "bold",
            "axes.titleweight": "bold",
            "figure.titleweight": "bold",
            "font.size": float(font["base_size"]),
            "axes.labelsize": float(font["axis_label_size"]),
            "xtick.labelsize": float(font["tick_size"]),
            "ytick.labelsize": float(font["tick_size"]),
            "legend.fontsize": float(font["legend_size"]),
            "axes.titlesize": float(font["title_size"]),
            "legend.title_fontsize": float(font["legend_title_size"]),
        }
    )


def load_panel(
    figure_id: str,
    panel: str,
    *,
    required: tuple[str, ...],
    finite: tuple[str, ...] = (),
    expected_rows: int | None = None,
) -> np.ndarray:
    path = FIGURE_DIR / "source_data" / f"{figure_id}{panel}.csv"
    frame = __import__("pandas").read_csv(path, encoding="utf-8-sig")
    missing = [column for column in required if column not in frame.columns]
    if missing:
        raise ValueError(f"{path} missing columns: {missing}")
    if expected_rows is not None and len(frame) != expected_rows:
        raise ValueError(f"{path} has {len(frame)} rows; expected {expected_rows}")
    for column in finite:
        if not np.isfinite(frame[column].to_numpy(dtype=float)).all():
            raise ValueError(f"{path} contains non-finite values in {column}")
    return frame


def create_axes(config: dict) -> tuple[plt.Figure, dict[str, plt.Axes]]:
    canvas, layout = config["canvas"], config["layout"]
    figure = plt.figure(
        figsize=(canvas["width_mm"] / 25.4, canvas["height_mm"] / 25.4), facecolor="white"
    )
    grid = figure.add_gridspec(
        layout["rows"],
        layout["columns"],
        left=layout["left"],
        right=layout["right"],
        bottom=layout["bottom"],
        top=layout["top"],
        wspace=layout.get("wspace", 0.2),
        hspace=layout.get("hspace", 0.2),
    )
    panel_facecolor = config.get("style", {}).get("panel_facecolor", "#F8F9FA")
    axes = {}
    for name, p in config["panels"].items():
        ax = figure.add_subplot(grid[p["grid_position"][0], p["grid_position"][1]])
        if panel_facecolor:
            ax.set_facecolor(panel_facecolor)
        axes[name] = ax
    return figure, axes


def apply_labels(axes: dict[str, plt.Axes], config: dict) -> None:
    for name, panel in config["panels"].items():
        label = panel.get("label", {})
        axes[name].text(
            label.get("x", -0.13),
            label.get("y", 1.04),
            label.get("text", name),
            transform=axes[name].transAxes,
            fontsize=label.get("fontsize", config["font"]["panel_label_size"]),
            fontweight=label.get("fontweight", "bold"),
            clip_on=False,
        )


def save_png(figure: plt.Figure, output: Path, dpi: int) -> Path:
    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = output.with_name(f".{output.stem}.tmp.png")
    figure.savefig(temporary, dpi=dpi, bbox_inches="tight", facecolor="white")
    plt.close(figure)
    with Image.open(temporary) as image:
        image.verify()
    temporary.replace(output)
    return output


LIGHT_GRAY = "#D8D8D8"
MID_GRAY = "#767676"
WX_COLOR = "#7C6CCF"

FIGURE_ID = "Figure_5"
ENVIRONMENT_COLUMNS = (
    "random_cv__fold_0_pct",
    "random_cv__fold_1_pct",
    "random_cv__fold_2_pct",
    "random_cv__fold_3_pct",
    "random_cv__fold_4_pct",
    "target_extrapolation__single_pct",
    "loco__fold_0_pct",
    "loco__fold_1_pct",
    "loco__fold_2_pct",
    "loco__fold_3_pct",
    "loco__fold_4_pct",
    "sparse_x_single__single_pct",
    "sparse_x_cluster__single_pct",
    "sparse_y_single__single_pct",
    "sparse_y_cluster__single_pct",
)
ENVIRONMENT_LABELS = (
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
)
PREDICTOR_ORDER = ("z_Rx", "z_Ry", "z_pattern_distance", "interaction_raw")
PREDICTOR_LABELS = {
    "z_Rx": r"Covariate shift $R_x$",
    "z_Ry": r"Target shift $R_y$",
    "z_pattern_distance": "WaX pattern distance",
    "interaction_raw": r"$R_x\times R_y$ interaction",
}


def _pretty_feature(value: object) -> str:
    text = str(value).replace("_", " ")
    if text.startswith("Thermo-Mechanical Treatment Temperature"):
        return "TMT temp. (deg C)"
    if text.startswith("Solution Temperature"):
        return "Solution temp. (deg C)"
    if text.startswith("Aging Temperature"):
        return "Aging temp. (deg C)"
    if text.startswith("Solution Time"):
        return "Solution time (h)"
    if text.startswith("Aging Time"):
        return "Aging time (h)"
    return text


def _modernize_axes(axis: plt.Axes, *, hide_all_spines: bool = False) -> None:
    if hide_all_spines:
        for spine in axis.spines.values():
            spine.set_visible(False)
    else:
        axis.spines["top"].set_visible(False)
        axis.spines["right"].set_visible(False)
        axis.spines["left"].set_linewidth(0.6)
        axis.spines["bottom"].set_linewidth(0.6)
        axis.spines["left"].set_color("#333333")
        axis.spines["bottom"].set_color("#333333")
    axis.tick_params(direction="out", length=2.5, width=0.6, color="#333333")


def _plot_feature_shares(axis: plt.Axes, config: dict) -> None:
    frame = load_panel(
        FIGURE_ID,
        "a",
        required=("feature_name", "contribution_pct", "display_rank"),
        finite=("contribution_pct", "display_rank"),
        expected_rows=15,
    ).sort_values("display_rank")
    if not np.isclose(frame["contribution_pct"].sum(), 100.0, atol=1e-8):
        raise ValueError("Figure 5a feature shares do not sum to 100%")
    p_cfg = config.get("panels", {}).get("a", {})
    plotted = frame.iloc[::-1].reset_index(drop=True)
    
    # Ranked gradient palette: Top 3 dominant drivers in rich sapphire, secondary in teal, trailing in soft slate
    colors = []
    for rank in plotted["display_rank"]:
        if rank <= 3:
            colors.append("#1A5276")  # Top drivers
        elif rank <= 7:
            colors.append("#2E86C1")  # Secondary
        else:
            colors.append("#85929E")  # Minor features
            
    axis.barh(
        [_pretty_feature(feature) for feature in plotted["feature_name"]],
        plotted["contribution_pct"],
        color=colors,
        height=0.68,
        edgecolor="none",
        zorder=3,
    )
    for idx, row in plotted.iterrows():
        pct = float(row["contribution_pct"])
        axis.text(
            pct + 0.5,
            idx,
            f"{pct:.1f}%",
            va="center",
            ha="left",
            fontsize=8.5,
            fontweight="bold",
            color="#222222",
            zorder=4,
        )
    axis.set_xlim(0, max(plotted["contribution_pct"]) * 1.25)
    axis.set_xlabel(p_cfg.get("xlabel", r"Contribution to $W_x$ (%)"), fontweight="bold")
    axis.set_title("Extrapolation", fontsize=float(mpl.rcParams["axes.titlesize"]), fontweight="bold", pad=8)
    axis.tick_params(axis="y", labelsize=float(mpl.rcParams["ytick.labelsize"]))
    plt.setp(axis.get_xticklabels(), fontweight="bold")
    plt.setp(axis.get_yticklabels(), fontweight="bold")
    axis.grid(axis="x", alpha=0.15, linewidth=0.5, zorder=0)
    _modernize_axes(axis)


def _plot_sample_contributions(axis: plt.Axes, figure: plt.Figure, config: dict) -> None:
    frame = load_panel(
        FIGURE_ID,
        "b",
        required=(
            "feature_name",
            "y_true",
            "display_rank",
            "plot_contribution_pct",
            "contribution_clip_limit_pct",
            "plot_y",
        ),
        finite=(
            "y_true",
            "display_rank",
            "plot_contribution_pct",
            "contribution_clip_limit_pct",
            "plot_y",
        ),
        expected_rows=705,
    )
    p_cfg = config.get("panels", {}).get("b", {})
    sc_cfg = p_cfg.get("scatter", {})
    ref_cfg = p_cfg.get("ref_line", {})
    y_min = float(frame["y_true"].min())
    y_max = float(frame["y_true"].max())
    normalization = Normalize(vmin=y_min, vmax=y_max)
    points = axis.scatter(
        frame["plot_contribution_pct"],
        frame["plot_y"],
        c=frame["y_true"],
        cmap=sc_cfg.get("cmap", "cividis"),
        norm=normalization,
        s=float(sc_cfg.get("point_size", 7.5)),
        alpha=float(sc_cfg.get("alpha", 0.82)),
        edgecolors="none",
    )
    clip_values = frame["contribution_clip_limit_pct"].drop_duplicates()
    if len(clip_values) != 1:
        raise ValueError("Figure 5b must contain one contribution clipping limit")
    clip_limit = float(clip_values.iloc[0])
    axis.axvline(
        0.0,
        color=ref_cfg.get("color", "#9E9E9E"),
        lw=float(ref_cfg.get("linewidth", 0.6)),
        ls=ref_cfg.get("linestyle", "--"),
        zorder=0,
    )
    feature_rows = frame.drop_duplicates("feature_name").sort_values("display_rank")
    axis.set_yticks(
        np.arange(len(feature_rows)),
        [_pretty_feature(feature) for feature in feature_rows["feature_name"]],
    )
    axis.set_ylim(len(feature_rows) - 0.55, -0.55)
    axis.set_xlim(-1.04 * clip_limit, 1.04 * clip_limit)
    axis.set_xlabel(p_cfg.get("xlabel", r"Signed sample-feature contribution to $W_x$ (%)"), fontweight="bold")
    axis.set_title("Extrapolation", fontsize=float(mpl.rcParams["axes.titlesize"]), fontweight="bold", pad=8)
    axis.tick_params(axis="y", labelsize=float(mpl.rcParams["ytick.labelsize"]))
    plt.setp(axis.get_xticklabels(), fontweight="bold")
    plt.setp(axis.get_yticklabels(), fontweight="bold")
    _modernize_axes(axis)

    colorbar = figure.colorbar(points, ax=axis, fraction=0.030, pad=0.015)
    colorbar.set_label(p_cfg.get("colorbar_label", "True UTS (MPa)"), fontsize=float(mpl.rcParams["axes.labelsize"]), fontweight="bold")
    colorbar.ax.tick_params(labelsize=float(mpl.rcParams["ytick.labelsize"]), length=2, width=0.5)
    plt.setp(colorbar.ax.get_yticklabels(), fontweight="bold")
    colorbar.outline.set_linewidth(0.5)
    colorbar.outline.set_edgecolor("#777777")


def _plot_environment_heatmap(axis: plt.Axes, figure: plt.Figure, config: dict) -> None:
    frame = load_panel(
        FIGURE_ID,
        "c",
        required=("feature_name", *ENVIRONMENT_COLUMNS),
        finite=ENVIRONMENT_COLUMNS,
        expected_rows=15,
    )
    p_cfg = config.get("panels", {}).get("c", {})
    hm_cfg = p_cfg.get("heatmap", {})
    tick_cfg = p_cfg.get("xticklabels", {})
    values = frame.loc[:, ENVIRONMENT_COLUMNS].to_numpy(dtype=float)
    maximum = float(values.max())
    color_max = max(5.0, 5.0 * math.ceil(maximum / 5.0))
    image = axis.imshow(
        values,
        cmap=hm_cfg.get("cmap", "Blues"),
        norm=PowerNorm(gamma=0.60, vmin=0.0, vmax=color_max),
        aspect="auto",
        interpolation="nearest",
    )
    axis.set_yticks(range(len(frame)))
    axis.set_yticklabels(
        [_pretty_feature(value) for value in frame["feature_name"]],
        fontsize=float(mpl.rcParams["ytick.labelsize"]),
    )
    axis.set_xticks(range(len(ENVIRONMENT_COLUMNS)))
    axis.set_xticklabels(
        ENVIRONMENT_LABELS,
        rotation=float(tick_cfg.get("rotation", 75)),
        ha="right",
        fontsize=float(mpl.rcParams["xtick.labelsize"]),
    )
    axis.tick_params(axis="x", pad=float(tick_cfg.get("pad", 6)))
    sep_color = hm_cfg.get("separator_color", "#B0BEC5")
    sep_lw = float(hm_cfg.get("separator_linewidth", 0.5))
    for boundary in (4.5, 5.5, 10.5, 12.5):
        axis.axvline(boundary, color=sep_color, lw=sep_lw)
    axis.tick_params(length=0)
    plt.setp(axis.get_xticklabels(), fontweight="bold")
    plt.setp(axis.get_yticklabels(), fontweight="bold")
    _modernize_axes(axis, hide_all_spines=True)

    colorbar = figure.colorbar(image, ax=axis, fraction=0.028, pad=0.015)
    colorbar.set_label(p_cfg.get("colorbar_label", r"$100R_k/W_x$ (%)"), fontsize=float(mpl.rcParams["axes.labelsize"]), fontweight="bold")
    colorbar.ax.tick_params(labelsize=float(mpl.rcParams["ytick.labelsize"]), length=2, width=0.5)
    plt.setp(colorbar.ax.get_yticklabels(), fontweight="bold")
    colorbar.outline.set_linewidth(0.5)
    colorbar.outline.set_edgecolor("#777777")


def _plot_effects(axis: plt.Axes, config: dict) -> None:
    frame = load_panel(
        FIGURE_ID,
        "d",
        required=("predictor", "estimate", "ci_low", "ci_high"),
        finite=("estimate", "ci_low", "ci_high"),
        expected_rows=4,
    )
    if set(frame["predictor"]) != set(PREDICTOR_ORDER):
        raise ValueError("Figure 5d predictors do not match the plotting contract")
    p_cfg = config.get("panels", {}).get("d", {})

    frame = frame.set_index("predictor").loc[list(PREDICTOR_ORDER)].reset_index()
    y_positions = np.arange(len(frame))[::-1]

    # Neutral reference zero band
    axis.axvspan(-0.02, 0.02, color="#ECEFF1", alpha=0.7, zorder=0)
    axis.axvline(0, color="#78909C", ls="--", lw=0.75, zorder=1)

    for y_position, row in zip(y_positions, frame.itertuples(index=False)):
        # Two-tier CI: 95% CI thin line + end tick caps
        axis.plot([row.ci_low, row.ci_high], [y_position, y_position], color="#1B4F72", lw=1.2, zorder=2)
        axis.plot([row.ci_low, row.ci_low], [y_position - 0.10, y_position + 0.10], color="#1B4F72", lw=1.2, zorder=2)
        axis.plot([row.ci_high, row.ci_high], [y_position - 0.10, y_position + 0.10], color="#1B4F72", lw=1.2, zorder=2)

        # 50% CI thick segment
        ci50_low = row.estimate - (row.estimate - row.ci_low) * 0.35
        ci50_high = row.estimate + (row.ci_high - row.estimate) * 0.35
        axis.plot([ci50_low, ci50_high], [y_position, y_position], color="#2E86C1", lw=3.6, solid_capstyle="round", zorder=3)

        # Solid diamond point estimate
        point_color = p_cfg.get("forest", {}).get("point_color", "#D62728")
        axis.plot(row.estimate, y_position, "D", color=point_color, markeredgecolor="white", markeredgewidth=1.1, ms=7.0, zorder=4)

        # Text label of effect size
        axis.text(
            row.ci_high + 0.04,
            y_position,
            f"{row.estimate:+.2f} [{row.ci_low:.2f}, {row.ci_high:.2f}]",
            va="center",
            ha="left",
            fontsize=8.5,
            fontweight="bold",
            color="#222222",
            zorder=5,
        )

    axis.set_yticks(y_positions)
    axis.set_yticklabels(
        [PREDICTOR_LABELS[value] for value in frame["predictor"]],
        fontsize=float(mpl.rcParams["ytick.labelsize"]),
    )
    plt.setp(axis.get_xticklabels(), fontweight="bold")
    plt.setp(axis.get_yticklabels(), fontweight="bold")
    axis.set_xlim(-0.85, 1.15)
    axis.set_xlabel(p_cfg.get("xlabel", "Standardized effect on NRMSE"), fontweight="bold")
    axis.grid(axis="x", alpha=0.15, linewidth=0.5, zorder=0)
    _modernize_axes(axis)


def build_figure(config: dict | None = None) -> plt.Figure:
    config = config or load_config()
    configure(config)
    figure, axes_map = create_axes(config)
    axes = [axes_map[p] for p in "abcd"]
    _plot_feature_shares(axes[0], config)
    _plot_sample_contributions(axes[1], figure, config)
    _plot_environment_heatmap(axes[2], figure, config)
    _plot_effects(axes[3], config)
    apply_labels(axes_map, config)
    return figure


def render(output: Path | None = None, *, dpi: int = 600, config_path: Path | None = None) -> Path:
    path = (output or FIGURE_DIR / "reproduced" / f"{FIGURE_ID}.png").resolve()
    config = load_config(config_path or DEFAULT_CONFIG)
    return save_png(build_figure(config), path, dpi=dpi)


def main() -> int:
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=None)
    parser.add_argument("--dpi", type=int, default=600)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    args = parser.parse_args()
    print(render(args.output, dpi=args.dpi, config_path=args.config))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
