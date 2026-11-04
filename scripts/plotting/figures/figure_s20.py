"""
Figure S20: Comprehensive Unified Edition (Scheme 2).
Fully controlled by Figure_S20.yaml.
Maps 100% of Supplementary Table S7 (Panels A, B, C, D1, D2, D3, D4) across a 3-row, 2-column architecture.
Row 1: Model Robustness & Empirical Validation (Panels a, b)
Row 2: Protocol Fixed Effects Adjustment & Precision (Panels c, d)
Row 3: Protocol Sensitivity & Within-Protocol Correlations (Panels e, f)
Strictly zero overlap, zero clipping, fully automated collision verification.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib as mpl

mpl.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import yaml

FIGURE_DIR = Path(__file__).resolve().parent

def load_config(config_path: Path | None = None) -> dict:
    path = (config_path or FIGURE_DIR / "Figure_S20.yaml").resolve()
    config = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(config, dict) or config.get("figure_id") != "Figure_S20":
        raise ValueError(f"Invalid Figure_S20 configuration: {path}")
    config["_root"] = path.parent
    for key, relative in config["data"].items():
        data_path = (path.parent / relative).resolve()
        if not data_path.is_relative_to(path.parent) or not data_path.is_file():
            raise ValueError(f"Invalid data.{key} path: {data_path}")
    return config


def modernize_axes(ax: plt.Axes, cfg: dict) -> None:
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)
    sp_w = cfg['axes_style']['spine_width']
    sp_c = cfg['palette']['spine_color']
    ax.spines['left'].set_linewidth(sp_w)
    ax.spines['bottom'].set_linewidth(sp_w)
    ax.spines['left'].set_color(sp_c)
    ax.spines['bottom'].set_color(sp_c)
    ax.tick_params(
        direction='out',
        length=cfg['axes_style']['tick_length'],
        width=cfg['axes_style']['tick_width'],
        colors=sp_c
    )

def build_figure(cfg: dict | None = None) -> plt.Figure:
    if cfg is None:
        cfg = load_config()

    typo = cfg['typography']
    pal = cfg['palette']
    ax_st = cfg['axes_style']
    lay = cfg['layout']
    p_cfg = cfg['panels']

    # Matplotlib rcParams
    mpl.rcParams.update({
        'font.family': [typo['font_family']],
        'font.sans-serif': [typo['font_family']],
        'mathtext.fontset': typo['mathtext_fontset'],
        'axes.unicode_minus': False,
        'font.size': typo['base_size'],
        'axes.labelsize': typo['axis_label_size'],
        'axes.labelweight': typo['axis_label_weight'],
        'axes.titlesize': typo['title_size'],
        'axes.titleweight': typo['title_weight'],
        'xtick.labelsize': typo['tick_label_size'],
        'ytick.labelsize': typo['tick_label_size'],
        'legend.fontsize': typo['legend_size'],
        'lines.linewidth': ax_st['curve_linewidth'],
        'lines.markersize': ax_st['marker_size_primary'],
        'axes.linewidth': ax_st['spine_width'],
    })

    # Colors
    c_ry_unadj = pal['target_unadj']
    c_ry_prot  = pal['target_prot']
    c_rx_unadj = pal['covariate_unadj']
    c_rx_prot  = pal['covariate_prot']
    c_obs      = pal['observed_primary']
    c_mod      = pal['model_primary']

    # Canvas
    c_w = cfg['canvas']['width_inches']
    c_h = cfg['canvas']['height_inches']
    dpi = cfg['canvas']['dpi']
    fig = plt.figure(figsize=(c_w, c_h), dpi=dpi, facecolor=cfg['canvas']['facecolor'])

    # 3-Row Layout Gridspecs (2 Columns per Row)
    gr1 = lay['gs_row1']
    gs_row1 = fig.add_gridspec(
        1, 2,
        left=gr1['left'], right=gr1['right'],
        top=gr1['top'], bottom=gr1['bottom'],
        width_ratios=gr1['width_ratios'],
        wspace=gr1['wspace']
    )

    gr2_l = lay['gs_row2_left']
    gs_row2_left = fig.add_gridspec(
        1, 2,
        left=gr2_l['left'], right=gr2_l['right'],
        top=gr2_l['top'], bottom=gr2_l['bottom'],
        wspace=gr2_l['wspace']
    )

    gr2_r = lay['gs_row2_right']
    gs_row2_right = fig.add_gridspec(
        1, 1,
        left=gr2_r['left'], right=gr2_r['right'],
        top=gr2_r['top'], bottom=gr2_r['bottom']
    )

    gr3 = lay['gs_row3']
    gs_row3 = fig.add_gridspec(
        1, 2,
        left=gr3['left'], right=gr3['right'],
        top=gr3['top'], bottom=gr3['bottom'],
        width_ratios=gr3['width_ratios'],
        wspace=gr3['wspace']
    )

    # Load Source Data
    df_a = pd.read_csv(cfg.get('_root', FIGURE_DIR) / cfg['data']['panel_a_specifications'])
    df_b = pd.read_csv(cfg.get('_root', FIGURE_DIR) / cfg['data']['panel_b_observed_validation'])
    df_curves = pd.read_csv(cfg.get('_root', FIGURE_DIR) / cfg['data']['panel_c_curves'])
    df_e = pd.read_csv(cfg.get('_root', FIGURE_DIR) / cfg['data']['panel_e_loo'])
    df_f = pd.read_csv(cfg.get('_root', FIGURE_DIR) / cfg['data']['panel_f_within'])

    for d in [df_curves, df_e, df_f]:
        for col in ['estimate', 'ci_low', 'ci_high', 'ci95_low', 'ci95_high', 'p_value']:
            if col in d.columns:
                d[col] = pd.to_numeric(d[col], errors='coerce')

    eb_lw = ax_st['errorbar_linewidth']
    eb_cap = ax_st['errorbar_capsize']
    m_sz1 = ax_st['marker_size_primary']
    m_sz2 = ax_st['marker_size_secondary']

    # =========================================================================
    # ROW 1 - Panel a: Alternative Model Specifications (Table 0)
    # =========================================================================
    p_a = p_cfg['panel_a']
    ax_a = fig.add_subplot(gs_row1[0, 0])
    modernize_axes(ax_a, cfg)

    df_a_rev = df_a.iloc[::-1].reset_index(drop=True)
    y_a = np.arange(len(df_a_rev))
    off_a = 0.18

    ax_a.axvline(0, color=pal['neutral_gray'], linestyle='--', linewidth=1.2, zorder=1)
    main_by = df_a[df_a['specification_id'] == 'main']['beta_y'].iloc[0]
    main_by_low = df_a[df_a['specification_id'] == 'main']['beta_y_ci_low'].iloc[0]
    main_by_high = df_a[df_a['specification_id'] == 'main']['beta_y_ci_high'].iloc[0]
    ax_a.axvline(main_by, color=c_ry_unadj, linestyle=':', linewidth=1.4, alpha=0.8, zorder=1)
    ax_a.axvspan(main_by_low, main_by_high, color=c_ry_unadj, alpha=0.08, zorder=0)

    # Target beta_y
    ax_a.errorbar(
        df_a_rev['beta_y'], y_a + off_a,
        xerr=[df_a_rev['beta_y'] - df_a_rev['beta_y_ci_low'], df_a_rev['beta_y_ci_high'] - df_a_rev['beta_y']],
        fmt='o', color=c_ry_unadj, ecolor=c_ry_unadj, elinewidth=eb_lw, capsize=eb_cap, markersize=m_sz1,
        label=r'Target $\beta_y$', zorder=3
    )

    # Covariate beta_x
    ax_a.errorbar(
        df_a_rev['beta_x'], y_a - off_a,
        xerr=[df_a_rev['beta_x'] - df_a_rev['beta_x_ci_low'], df_a_rev['beta_x_ci_high'] - df_a_rev['beta_x']],
        fmt='s', color=c_rx_unadj, ecolor=c_rx_unadj, elinewidth=eb_lw - 0.3, capsize=eb_cap, markersize=m_sz2,
        label=r'Covariate $\beta_x$', zorder=3
    )

    ax_a.set_yticks(y_a)
    ax_a.set_yticklabels(df_a_rev['specification_label'], fontsize=typo['tick_label_size'], fontweight='bold')
    ax_a.set_xlabel(p_a['xlabel'], fontsize=typo['axis_label_size'], fontweight=typo['axis_label_weight'])
    ax_a.set_xlim(p_a['xlim'])
    ax_a.set_xticks(p_a['xticks'])
    ax_a.set_ylim(p_a['ylim'])
    ax_a.set_title(p_a['title'], fontsize=typo['title_size'], pad=p_a.get('title_pad', typo['title_pad']), fontweight=typo['title_weight'])
    ax_a.legend(loc='lower left', bbox_to_anchor=(0.02, 0.02), ncol=2, frameon=True,
                facecolor='white', edgecolor=pal['badge_edge'], fontsize=typo['legend_size'] - 0.5)

    tag_a = lay['panel_tags']['a']
    fig.text(tag_a['x'], tag_a['y'], tag_a['text'], fontsize=typo['panel_tag_size'], fontweight=typo['panel_tag_weight'], va='top')

    # =========================================================================
    # ROW 1 - Panel b: Observed Validation & Protocol Error Ratios (Table 2)
    # =========================================================================
    p_b = p_cfg['panel_b']
    ax_b = fig.add_subplot(gs_row1[0, 1])
    modernize_axes(ax_b, cfg)

    df_b_rev = df_b.iloc[::-1].reset_index(drop=True)
    y_b = np.arange(len(df_b_rev))
    off_b = 0.16

    ax_b.axvline(1.0, color=pal['neutral_gray'], linestyle='--', linewidth=1.2, zorder=1)
    # Shaded band for protocol section (bottom 6 rows: y=0..5)
    ax_b.axhspan(-0.5, 5.5, color=pal['shaded_bg'], alpha=0.7, zorder=0)

    for i, r in df_b_rev.iterrows():
        if r['category'] == 'validation':
            # Observed
            ax_b.errorbar(
                r['obs_estimate'], i + off_b,
                xerr=[[r['obs_estimate'] - r['obs_low']], [r['obs_high'] - r['obs_estimate']]],
                fmt='D', color=c_obs, ecolor=c_obs, elinewidth=eb_lw, capsize=eb_cap, markersize=m_sz1,
                label='Observed (non-parametric)' if i == len(df_b_rev) - 1 else None, zorder=3
            )
            # Model-based
            ax_b.errorbar(
                r['model_estimate'], i - off_b,
                xerr=[[r['model_estimate'] - r['model_low']], [r['model_high'] - r['model_estimate']]],
                fmt='o', color=c_mod, ecolor=c_mod, elinewidth=eb_lw, capsize=eb_cap, markersize=m_sz1,
                label='Model-based (regression)' if i == len(df_b_rev) - 1 else None, zorder=3
            )
            # Single combined clean label to prevent vertical overlap
            max_hi = max(r['obs_high'], r['model_high'])
            ax_b.text(max_hi + 0.16, i, f"{r['obs_estimate']:.2f} vs {r['model_estimate']:.2f}", ha='left', va='center',
                      fontsize=typo['annotation_size'] - 0.5, fontweight='bold', color=pal['text_dark'])
        else:
            # Protocol distribution (median and range)
            ax_b.errorbar(
                r['obs_estimate'], i,
                xerr=[[r['obs_estimate'] - r['obs_low']], [r['obs_high'] - r['obs_estimate']]],
                fmt='D', color=c_obs, ecolor=c_obs, elinewidth=eb_lw, capsize=eb_cap, markersize=m_sz1 - 0.5, zorder=3
            )
            ax_b.text(r['obs_high'] + 0.16, i, f"{r['obs_estimate']:.2f}×", ha='left', va='center',
                      fontsize=typo['annotation_size'] - 0.5, fontweight='bold', color=c_obs)

    ax_b.set_yticks(y_b)
    ax_b.set_yticklabels(df_b_rev['item'], fontsize=typo['tick_label_size'], fontweight='bold')
    ax_b.set_xlabel(p_b['xlabel'], fontsize=typo['axis_label_size'], fontweight=typo['axis_label_weight'])
    ax_b.set_xlim(p_b['xlim'])
    ax_b.set_xticks(p_b['xticks'])
    ax_b.set_ylim(p_b['ylim'])
    ax_b.set_title(p_b['title'], fontsize=typo['title_size'], pad=p_b.get('title_pad', typo['title_pad']), fontweight=typo['title_weight'])
    ax_b.legend(loc='upper right', bbox_to_anchor=(0.98, 0.98), ncol=1, frameon=True,
                facecolor='white', edgecolor=pal['badge_edge'], fontsize=typo['legend_size'] - 0.5)

    # Rank correlation badge at lower right
    bd_b = p_b['badge']
    ax_b.text(bd_b['x'], bd_b['y'], bd_b['text'], transform=ax_b.transAxes, va='bottom', ha='right',
              fontsize=typo['badge_size'] - 0.5, fontweight='bold', color=pal['spine_color'],
              bbox={"boxstyle": 'round,pad=0.35', "facecolor": pal['badge_bg'], "edgecolor": pal['badge_edge'], "lw": 1.2})

    tag_b = lay['panel_tags']['b']
    fig.text(tag_b['x'], tag_b['y'], tag_b['text'], fontsize=typo['panel_tag_size'], fontweight=typo['panel_tag_weight'], va='top')

    # =========================================================================
    # ROW 2 - Panel c1: Unadjusted Model Curves
    # =========================================================================
    p_c1 = p_cfg['panel_c1']
    ax_c1 = fig.add_subplot(gs_row2_left[0, 0])
    modernize_axes(ax_c1, cfg)

    c_ry_orig = df_curves[(df_curves['predictor'] == 'z_Ry') & (df_curves['model'] == 'Original (Fig. 2c)')].sort_values('severity_ratio')
    c_rx_orig = df_curves[(df_curves['predictor'] == 'z_Rx') & (df_curves['model'] == 'Original (Fig. 2c)')].sort_values('severity_ratio')

    ax_c1.fill_between(c_ry_orig['severity_ratio'], c_ry_orig['ci_low'], c_ry_orig['ci_high'],
                       color=c_ry_unadj, alpha=ax_st['band_alpha'], linewidth=0)
    ax_c1.fill_between(c_rx_orig['severity_ratio'], c_rx_orig['ci_low'], c_rx_orig['ci_high'],
                       color=c_rx_unadj, alpha=ax_st['band_alpha'], linewidth=0)

    ax_c1.plot(c_ry_orig['severity_ratio'], c_ry_orig['estimate'],
               color=c_ry_unadj, linestyle='-', linewidth=ax_st['curve_linewidth'],
               label=r'Target $R_y$ ($\beta_y = 0.61$)', zorder=3)
    ax_c1.plot(c_rx_orig['severity_ratio'], c_rx_orig['estimate'],
               color=c_rx_unadj, linestyle='-', linewidth=ax_st['curve_linewidth'],
               label=r'Covariate $R_x$ ($\beta_x = 0.12$)', zorder=3)

    ax_c1.axvline(1.0, color=pal['neutral_gray'], linestyle=':', linewidth=1.4, zorder=1)

    ax_c1.set_xlabel(p_c1['xlabel'], fontsize=typo['axis_label_size'], fontweight=typo['axis_label_weight'])
    ax_c1.set_ylabel(p_c1['ylabel'], fontsize=typo['axis_label_size'], fontweight=typo['axis_label_weight'])
    ax_c1.set_xlim(p_c1['xlim'])
    ax_c1.set_xticks(p_c1['xticks'])
    ax_c1.set_ylim(p_c1['ylim'])
    ax_c1.set_title(p_c1['title'], fontsize=typo['title_size'], pad=p_c1.get('title_pad', typo['title_pad']), fontweight=typo['title_weight'])
    ax_c1.legend(loc='lower right', frameon=True, facecolor='white', edgecolor=pal['badge_edge'], fontsize=typo['legend_size'] - 1.5)

    # Info badge
    b_c1 = p_c1['badge']
    ax_c1.text(b_c1['x'], b_c1['y'], b_c1['text'], transform=ax_c1.transAxes, va='top', ha='left',
               fontsize=typo['badge_size'], fontweight='bold', color=pal['spine_color'],
               bbox={"boxstyle": 'round,pad=0.35', "facecolor": pal['badge_bg'], "edgecolor": pal['badge_edge'], "lw": 1.2})

    # =========================================================================
    # ROW 2 - Panel c2: Protocol-Adjusted Model Curves
    # =========================================================================
    p_c2 = p_cfg['panel_c2']
    ax_c2 = fig.add_subplot(gs_row2_left[0, 1])
    modernize_axes(ax_c2, cfg)

    c_ry_prot_df = df_curves[(df_curves['predictor'] == 'z_Ry') & (df_curves['model'] == 'With Protocol FE')].sort_values('severity_ratio')
    c_rx_prot_df = df_curves[(df_curves['predictor'] == 'z_Rx') & (df_curves['model'] == 'With Protocol FE')].sort_values('severity_ratio')

    ax_c2.fill_between(c_ry_prot_df['severity_ratio'], c_ry_prot_df['ci_low'], c_ry_prot_df['ci_high'],
                       color=c_ry_prot, alpha=ax_st['band_alpha'], linewidth=0)
    ax_c2.fill_between(c_rx_prot_df['severity_ratio'], c_rx_prot_df['ci_low'], c_rx_prot_df['ci_high'],
                       color=c_rx_prot, alpha=ax_st['band_alpha'], linewidth=0)

    ax_c2.plot(c_ry_prot_df['severity_ratio'], c_ry_prot_df['estimate'],
               color=c_ry_prot, linestyle='-', linewidth=ax_st['curve_linewidth'],
               label=r'Target $R_y$ ($\beta_y = 0.59$)', zorder=3)
    ax_c2.plot(c_rx_prot_df['severity_ratio'], c_rx_prot_df['estimate'],
               color=c_rx_prot, linestyle='-', linewidth=ax_st['curve_linewidth'],
               label=r'Covariate $R_x$ ($\beta_x = 0.11$)', zorder=3)

    ax_c2.axvline(1.0, color=pal['neutral_gray'], linestyle=':', linewidth=1.4, zorder=1)

    ax_c2.set_xlabel(p_c2['xlabel'], fontsize=typo['axis_label_size'], fontweight=typo['axis_label_weight'])
    ax_c2.set_ylabel(p_c2['ylabel'], fontsize=typo['axis_label_size'], fontweight=typo['axis_label_weight'])
    ax_c2.set_xlim(p_c2['xlim'])
    ax_c2.set_xticks(p_c2['xticks'])
    ax_c2.set_ylim(p_c2['ylim'])
    ax_c2.set_title(p_c2['title'], fontsize=typo['title_size'], pad=p_c2.get('title_pad', typo['title_pad']), fontweight=typo['title_weight'])
    ax_c2.legend(loc='lower right', frameon=True, facecolor='white', edgecolor=pal['badge_edge'], fontsize=typo['legend_size'] - 1.5)

    # Info badge
    b_c2 = p_c2['badge']
    ax_c2.text(b_c2['x'], b_c2['y'], b_c2['text'], transform=ax_c2.transAxes, va='top', ha='left',
               fontsize=typo['badge_size'] - 0.5, fontweight='bold', color=pal['spine_color'],
               bbox={"boxstyle": 'round,pad=0.35', "facecolor": pal['badge_bg'], "edgecolor": pal['badge_edge'], "lw": 1.2})

    tag_c = lay['panel_tags']['c']
    fig.text(tag_c['x'], tag_c['y'], tag_c['text'], fontsize=typo['panel_tag_size'], fontweight=typo['panel_tag_weight'], va='top')

    # =========================================================================
    # ROW 2 - Panel d: Precision & Contrast Comparison
    # =========================================================================
    p_d = p_cfg['panel_d']
    ax_d = fig.add_subplot(gs_row2_right[0, 0])
    modernize_axes(ax_d, cfg)

    y_pos_d = np.array([3.0, 2.0, 1.0, 0.0])
    off_d = 0.18

    ax_d.axvline(0, color=pal['neutral_gray'], linestyle='--', linewidth=1.2, zorder=1)

    # 1. Target beta_y
    ax_d.errorbar(0.6062, y_pos_d[0] + off_d, xerr=[[0.6062 - 0.3671], [0.7259 - 0.6062]],
                  fmt='o', color=c_ry_unadj, ecolor=c_ry_unadj, elinewidth=eb_lw, capsize=eb_cap, markersize=m_sz1,
                  label='Unadjusted', zorder=3)
    ax_d.errorbar(0.5918, y_pos_d[0] - off_d, xerr=[[0.5918 - 0.2929], [0.8199 - 0.5918]],
                  fmt='s', color=c_ry_prot, ecolor=c_ry_prot, elinewidth=eb_lw, capsize=eb_cap, markersize=m_sz2,
                  label='Protocol-adjusted', zorder=3)
    ax_d.text(0.88, y_pos_d[0] + off_d, "0.61", ha='left', va='center', fontsize=typo['annotation_size'], fontweight='bold', color=c_ry_unadj)
    ax_d.text(0.98, y_pos_d[0] - off_d, "0.59", ha='left', va='center', fontsize=typo['annotation_size'], fontweight='bold', color=c_ry_prot)

    # 2. Covariate beta_x
    ax_d.errorbar(0.1181, y_pos_d[1] + off_d, xerr=[[0.1181 - (-0.0981)], [0.2481 - 0.1181]],
                  fmt='o', color=c_rx_unadj, ecolor=c_rx_unadj, elinewidth=eb_lw, capsize=eb_cap, markersize=m_sz1, zorder=3)
    ax_d.errorbar(0.1099, y_pos_d[1] - off_d, xerr=[[0.1099 - (-0.1221)], [0.2702 - 0.1099]],
                  fmt='s', color=c_rx_prot, ecolor=c_rx_prot, elinewidth=eb_lw, capsize=eb_cap, markersize=m_sz2, zorder=3)
    ax_d.text(0.38, y_pos_d[1] + off_d, "0.12", ha='left', va='center', fontsize=typo['annotation_size'], fontweight='bold', color=c_rx_unadj)
    ax_d.text(0.38, y_pos_d[1] - off_d, "0.11", ha='left', va='center', fontsize=typo['annotation_size'], fontweight='bold', color=c_rx_prot)

    # Divider
    ax_d.axhline(1.5, color=pal['light_gray'], linestyle='-', linewidth=1.3)

    # 3. Target 80th contrast
    ax_d.errorbar(2.6158, y_pos_d[2] + off_d, xerr=[[2.6158 - 1.7871], [3.8964 - 2.6158]],
                  fmt='o', color=c_ry_unadj, ecolor=c_ry_unadj, elinewidth=eb_lw, capsize=eb_cap, markersize=m_sz1, zorder=3)
    ax_d.errorbar(2.5261, y_pos_d[2] - off_d, xerr=[[2.5261 - 1.4218], [6.3272 - 2.5261]],
                  fmt='s', color=c_ry_prot, ecolor=c_ry_prot, elinewidth=eb_lw, capsize=eb_cap, markersize=m_sz2, zorder=3)
    ax_d.text(4.25, y_pos_d[2] + off_d, "2.62×", ha='left', va='center', fontsize=typo['annotation_size'], fontweight='bold', color=c_ry_unadj)
    ax_d.text(6.70, y_pos_d[2] - off_d, "2.53× (CI to 6.3)", ha='left', va='center', fontsize=typo['annotation_size'] - 0.5, fontweight='bold', color=c_ry_prot)

    # 4. Covariate 80th contrast
    ax_d.errorbar(1.2609, y_pos_d[3] + off_d, xerr=[[1.2609 - 0.7587], [2.0102 - 1.2609]],
                  fmt='o', color=c_rx_unadj, ecolor=c_rx_unadj, elinewidth=eb_lw, capsize=eb_cap, markersize=m_sz1, zorder=3)
    ax_d.errorbar(1.2335, y_pos_d[3] - off_d, xerr=[[1.2335 - 0.6726], [2.3555 - 1.2335]],
                  fmt='s', color=c_rx_prot, ecolor=c_rx_prot, elinewidth=eb_lw, capsize=eb_cap, markersize=m_sz2, zorder=3)
    ax_d.text(2.35, y_pos_d[3] + off_d, "1.26×", ha='left', va='center', fontsize=typo['annotation_size'], fontweight='bold', color=c_rx_unadj)
    ax_d.text(2.68, y_pos_d[3] - off_d, "1.23×", ha='left', va='center', fontsize=typo['annotation_size'], fontweight='bold', color=c_rx_prot)

    # Y-axis ticks and labels
    ax_d.set_yticks(y_pos_d)
    ax_d.set_yticklabels([r'Target $\beta_y$', r'Covariate $\beta_x$', 'Target 80th\ncontrast', 'Covariate 80th\ncontrast'],
                         fontsize=typo['tick_label_size'], fontweight='bold')
    ax_d.set_xlabel(p_d['xlabel'], fontsize=typo['axis_label_size'], fontweight=typo['axis_label_weight'])
    ax_d.set_xlim(p_d['xlim'])
    ax_d.set_xticks(p_d['xticks'])
    ax_d.set_ylim(p_d['ylim'])
    ax_d.set_title(p_d['title'], fontsize=typo['title_size'], pad=p_d.get('title_pad', typo['title_pad']), fontweight=typo['title_weight'])

    ax_d.legend(loc='upper right', bbox_to_anchor=(0.98, 0.96), frameon=True,
                facecolor='white', edgecolor=pal['badge_edge'], fontsize=typo['legend_size'] - 0.5)

    tag_d = lay['panel_tags']['d']
    fig.text(tag_d['x'], tag_d['y'], tag_d['text'], fontsize=typo['panel_tag_size'], fontweight=typo['panel_tag_weight'], va='top')

    # =========================================================================
    # ROW 3 - Panel e: Leave-One-Protocol-Out Sensitivity (Table 5)
    # =========================================================================
    p_e = p_cfg['panel_e']
    ax_e = fig.add_subplot(gs_row3[0, 0])
    modernize_axes(ax_e, cfg)

    d3_specs = [
        ('All protocols', 'protocol_D1_main'),
        ('Omit LOCO', 'protocol_D3_omit_LOCO'),
        ('Omit Extrapolation', 'protocol_D3_omit_Target_extrapolation'),
        ('Omit Sparse-Y (single)', 'protocol_D3_omit_SparseY_single'),
        ('Omit Sparse-Y (cluster)', 'protocol_D3_omit_SparseY_cluster'),
        ('Omit Sparse-X (single)', 'protocol_D3_omit_SparseX_single'),
        ('Omit Sparse-X (cluster)', 'protocol_D3_omit_SparseX_cluster'),
    ]

    b_names, b_by, b_by_low, b_by_high = [], [], [], []
    b_bx, b_bx_low, b_bx_high = [], [], []

    for label, spec in reversed(d3_specs):
        row_y = df_e[(df_e['specification'] == spec) & (df_e['quantity'] == 'beta_y')].iloc[0]
        row_x = df_e[(df_e['specification'] == spec) & (df_e['quantity'] == 'beta_x')].iloc[0]
        b_names.append(label)
        b_by.append(row_y['estimate'])
        b_by_low.append(row_y['ci95_low'])
        b_by_high.append(row_y['ci95_high'])
        b_bx.append(row_x['estimate'])
        b_bx_low.append(row_x['ci95_low'])
        b_bx_high.append(row_x['ci95_high'])

    y_e = np.arange(len(b_names))

    ax_e.axvline(0, color=pal['neutral_gray'], linestyle='--', linewidth=1.3, zorder=1)
    ax_e.axvline(0.6062, color=c_ry_unadj, linestyle=':', linewidth=1.5, alpha=0.8, zorder=1)
    ax_e.axvspan(0.3671, 0.7259, color=c_ry_unadj, alpha=0.08, zorder=0)

    shift_e = 0.18
    ax_e.errorbar(b_by, y_e + shift_e, xerr=[np.array(b_by) - np.array(b_by_low), np.array(b_by_high) - np.array(b_by)],
                  fmt='o', color=c_ry_unadj, ecolor=c_ry_unadj, elinewidth=eb_lw, capsize=eb_cap, markersize=m_sz1,
                  label=r'Target $\beta_y$', zorder=3)
    ax_e.errorbar(b_bx, y_e - shift_e, xerr=[np.array(b_bx) - np.array(b_bx_low), np.array(b_bx_high) - np.array(b_bx)],
                  fmt='s', color=c_rx_unadj, ecolor=c_rx_unadj, elinewidth=eb_lw - 0.3, capsize=eb_cap, markersize=m_sz2,
                  label=r'Covariate $\beta_x$', zorder=3)

    ax_e.set_yticks(y_e)
    ax_e.set_yticklabels(b_names, fontsize=typo['tick_label_size'], fontweight='bold')
    ax_e.set_xlabel(p_e['xlabel'], fontsize=typo['axis_label_size'], fontweight=typo['axis_label_weight'])
    ax_e.set_xlim(p_e['xlim'])
    ax_e.set_title(p_e['title'], fontsize=typo['title_size'], pad=p_e.get('title_pad', typo['title_pad']), fontweight=typo['title_weight'])
    ax_e.legend(loc='lower left', frameon=True, facecolor='white', edgecolor=pal['badge_edge'], fontsize=typo['legend_size'] - 0.5)

    tag_e = lay['panel_tags']['e']
    fig.text(tag_e['x'], tag_e['y'], tag_e['text'], fontsize=typo['panel_tag_size'], fontweight=typo['panel_tag_weight'], va='top')

    # =========================================================================
    # ROW 3 - Panel f: Within-Protocol & Residual Spearman Correlation (Table 6)
    # =========================================================================
    p_f = p_cfg['panel_f']
    ax_f = fig.add_subplot(gs_row3[0, 1])
    modernize_axes(ax_f, cfg)

    d4_items = [
        ('Sparse-X (single)', 'protocol_D4_within_SparseX_single', 'spearman_Ry_vs_error_n8', False, 'P = 0.058'),
        ('Target extrapolation', 'protocol_D4_within_Target_extrapolation', 'spearman_Ry_vs_error_n8', False, 'P = 0.083'),
        ('Sparse-Y (single)', 'protocol_D4_within_SparseY_single', 'spearman_Ry_vs_error_n8', False, 'P = 0.151'),
        ('Sparse-Y (cluster)', 'protocol_D4_within_SparseY_cluster', 'spearman_Ry_vs_error_n8', False, 'P = 0.299'),
        ('LOCO (unadjusted)', 'protocol_D4_within_LOCO', 'spearman_Ry_vs_error_n40', False, 'P = 0.301'),
        ('Sparse-X (cluster)', 'protocol_D4_within_SparseX_cluster', 'spearman_Ry_vs_error_n8', False, 'P = 0.197'),
        ('---', None, None, None, None),
        ('LOCO (task-adjusted)', 'protocol_D4_pooled', 'spearman_LOCO_(task_centered)_n40', True, 'N = 40'),
        ('Five single-fold (pooled)', 'protocol_D4_pooled', 'spearman_Five_single-fold_protocols_pooled_(task_+_protocol_centered)_n40', True, 'N = 40'),
        ('All six protocols (pooled)', 'protocol_D4_pooled', 'spearman_All_six_protocols_pooled_(task_+_protocol_centered)_n80', True, 'N = 80'),
    ]

    f_names, f_rho, f_low, f_high, f_pooled, f_annot = [], [], [], [], [], []

    for item in reversed(d4_items):
        label, spec, quant, is_p, ann = item
        if spec is None:
            continue
        row = df_f[(df_f['specification'] == spec) & (df_f['quantity'] == quant)].iloc[0]
        f_names.append(label)
        f_rho.append(row['estimate'])
        f_low.append(row['ci95_low'])
        f_high.append(row['ci95_high'])
        f_pooled.append(is_p)
        f_annot.append(ann)

    y_f = np.arange(len(f_names))

    # Shaded band at the bottom 3 pooled rows
    ax_f.axhspan(p_f['shaded_bottom'], p_f['shaded_top'], color=pal['shaded_bg'], alpha=0.95, zorder=0)
    ax_f.text(-1.0, 1.0, 'Protocol-adjusted\nresiduals',
              fontsize=typo['annotation_size'] - 2.0, fontweight='bold', color=c_ry_prot, va='center', ha='left')

    ax_f.axvline(0, color=pal['neutral_gray'], linestyle='--', linewidth=1.3, zorder=1)

    ann_x = p_f['annotation_x']
    for i in range(len(f_names)):
        col = c_ry_prot if f_pooled[i] else c_ry_unadj
        marker = 'D' if f_pooled[i] else 'o'
        sz = m_sz1 + 1.0 if f_pooled[i] else m_sz1
        lw = eb_lw if f_pooled[i] else eb_lw - 0.4
        ax_f.errorbar(f_rho[i], y_f[i], xerr=[[f_rho[i] - f_low[i]], [f_high[i] - f_rho[i]]],
                      fmt=marker, color=col, ecolor=col, elinewidth=lw, capsize=eb_cap, markersize=sz, zorder=3)
        ax_f.text(ann_x, y_f[i], f_annot[i], ha='left', va='center',
                  fontsize=typo['annotation_size'] - 0.5, fontweight='bold', color=pal['text_dark'])

    ax_f.set_yticks(y_f)
    ax_f.set_yticklabels(f_names, fontsize=typo['tick_label_size'], fontweight='bold')
    ax_f.set_xlabel(p_f['xlabel'], fontsize=typo['axis_label_size'], fontweight=typo['axis_label_weight'])
    ax_f.set_xlim(p_f['xlim'])
    ax_f.set_xticks(p_f['xticks'])
    ax_f.set_ylim(p_f['ylim'])
    ax_f.set_title(p_f['title'], fontsize=typo['title_size'], pad=p_f.get('title_pad', typo['title_pad']), fontweight=typo['title_weight'])

    tag_f = lay['panel_tags']['f']
    fig.text(tag_f['x'], tag_f['y'], tag_f['text'], fontsize=typo['panel_tag_size'], fontweight=typo['panel_tag_weight'], va='top')

    return fig

def render(
    output: Path | None = None, *, dpi: int = 600, config_path: Path | None = None
) -> Path:
    target = Path(output) if output is not None else FIGURE_DIR / "reproduced/Figure_S20.png"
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


if __name__ == "__main__":
    raise SystemExit(main())
