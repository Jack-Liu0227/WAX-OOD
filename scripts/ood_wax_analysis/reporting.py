from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pandas as pd


def write_json(path: str | Path, payload: dict[str, Any]) -> None:
    Path(path).write_text(
        json.dumps(payload, ensure_ascii=False, indent=2, default=str),
        encoding="utf-8",
    )


def write_csv(frame: pd.DataFrame, path: str | Path) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(path, index=False, encoding="utf-8-sig")


def write_job_report(
    path: str | Path,
    *,
    metadata: dict[str, Any],
    samples: pd.DataFrame,
    correlations: pd.DataFrame,
    mediation: pd.DataFrame,
) -> None:
    wax_row = correlations[correlations["relation"] == "sample_wax_to_error"]
    rho = "NA" if wax_row.empty else f"{wax_row.iloc[0]['spearman_r']:.4f}"
    significant = mediation[
        (mediation.get("status") == "ok") & (pd.to_numeric(mediation.get("indirect_q"), errors="coerce") < 0.05)
    ]
    lines = [
        f"# {metadata['model']} - {metadata['alloy']} / {metadata['target']}",
        "",
        f"- Mode: `{metadata['mode']}`",
        f"- Strategy: `{metadata['strategy']}`",
        f"- Fold: `{metadata['fold']}`",
        f"- Prediction: `{metadata['prediction_path']}`",
        f"- WaX parameters: `p={metadata['p']}, q={metadata['q']}, alpha={metadata['alpha']}, beta={metadata['beta']}`",
        f"- Wasserstein distance: `{samples['wax_distance'].iloc[0]:.8g}`",
        f"- Test samples: `{len(samples)}`",
        f"- Median absolute relative error: `{samples['relative_error'].median():.6g}`",
        f"- Spearman rho (WaX intensity vs error): `{rho}`",
        f"- FDR-significant indirect effects: `{len(significant)}`",
        "",
        "The mediation results are associational and do not establish a causal mechanism.",
    ]
    Path(path).write_text("\n".join(lines) + "\n", encoding="utf-8")


def write_run_report(
    path: str | Path,
    *,
    settings: dict[str, Any],
    coverage: pd.DataFrame,
    correlations: pd.DataFrame,
    mediation: pd.DataFrame,
    dry_run: bool,
) -> None:
    counts = coverage["status"].value_counts().to_dict() if not coverage.empty else {}
    lines = [
        "# OOD WaX and Prediction-Error Analysis",
        "",
        f"- Dry run: `{dry_run}`",
        f"- Configuration: `{json.dumps(settings, sort_keys=True)}`",
        f"- Job/model combinations: `{len(coverage)}`",
    ]
    for status, count in sorted(counts.items()):
        lines.append(f"- {status}: `{count}`")
    if not dry_run and not correlations.empty:
        selected = correlations[
            (correlations["scope"] == "combined")
            & (correlations["relation"] == "sample_wax_to_error")
        ].copy()
        selected["magnitude"] = selected["spearman_r"].abs()
        lines.extend(["", "## Strongest WaX-Error Associations", ""])
        for _, row in selected.nlargest(10, "magnitude").iterrows():
            lines.append(
                f"- `{row['model']} | {row['alloy']} | {row['target']} | {row['strategy']} | "
                f"fold={row['fold']}`: rho={row['spearman_r']:.4f}, q={row['spearman_q']:.4g}"
            )
    if not dry_run and not mediation.empty and "indirect_q" in mediation:
        significant = mediation[
            (mediation["status"] == "ok") & (mediation["indirect_q"] < 0.05)
        ]
        lines.extend(["", "## Mediation", "", f"FDR-significant associational indirect effects: `{len(significant)}`."])
    failures = coverage[~coverage["status"].isin({"available", "analyzed", "skipped_existing"})]
    if not failures.empty:
        lines.extend(["", "## Unavailable or Failed", ""])
        for _, row in failures.head(50).iterrows():
            lines.append(
                f"- `{row['model']} | {row['job_key']}`: {row['status']} - {row.get('message', '')}"
            )
    lines.extend(["", "Mediation results are associational and must not be interpreted causally."])
    Path(path).write_text("\n".join(lines) + "\n", encoding="utf-8")
