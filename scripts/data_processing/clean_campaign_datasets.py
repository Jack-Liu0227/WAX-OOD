"""Reproducible data cleaning and deduplication pipeline for materials design campaign datasets."""

from __future__ import annotations

import argparse
import hashlib
import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd


def file_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


@dataclass(frozen=True)
class DatasetCleanSpec:
    name: str
    raw_path: str
    id_column: str
    composition_columns: list[str]
    processing_columns: list[str]
    target_columns: list[str]
    description_column: str | None
    reference_column: str | None


DATASET_SPECS: list[DatasetCleanSpec] = [
    DatasetCleanSpec(
        name="Ti",
        raw_path="datasets/Ti_alloys/titanium.csv",
        id_column="ID",
        composition_columns=[
            "Al(wt%)", "Cr(wt%)", "Fe(wt%)", "Mo(wt%)", "Nb(wt%)", "Sn(wt%)", "Ti(wt%)", "V(wt%)", "Zr(wt%)",
        ],
        processing_columns=[
            "Solution Temperature(℃)", "Solution Time(h)", "Aging Temperature(℃)", "Aging Time(h)",
            "Thermo-Mechanical Treatment Temperature(℃)", "Deformation(%)",
        ],
        target_columns=["UTS(MPa)", "El(%)"],
        description_column="Processing_Description",
        reference_column="reference_id",
    ),
    DatasetCleanSpec(
        name="Al",
        raw_path="datasets/Al_Alloys/aluminum.csv",
        id_column="ID",
        composition_columns=[
            "Ag(wt%)", "Al(wt%)", "Be(wt%)", "Ce(wt%)", "Cr(wt%)", "Cu(wt%)", "Fe(wt%)", "Li(wt%)", "Mg(wt%)",
            "Mn(wt%)", "Ni(wt%)", "Re(wt%)", "Si(wt%)", "Sn(wt%)", "Ti(wt%)", "V(wt%)", "Zn(wt%)", "Zr(wt%)",
        ],
        processing_columns=[
            "ST1", "TIME1", "ST2", "TIME2", "ST3", "TIME3", "Cold_Deformation_percent",
            "First_Aging_Temp_C", "First_Aging_Time_h", "Second_Aging_Temp_C",
            "Second_Aging_Time_h", "Third_Aging_Temp_C", "Third_Aging_Time_h",
        ],
        target_columns=["UTS(MPa)"],
        description_column="Processing_Description",
        reference_column="References",
    ),
    DatasetCleanSpec(
        name="Steel",
        raw_path="datasets/Steel/steel.csv",
        id_column="ID",
        composition_columns=[
            "Al(wt%)", "As(wt%)", "B(wt%)", "Bi(wt%)", "C(wt%)", "Ca(wt%)", "Ce(wt%)", "Cl(wt%)", "Co(wt%)",
            "Cr(wt%)", "Cu(wt%)", "F(wt%)", "Fe(wt%)", "H(wt%)", "La(wt%)", "Mg(wt%)", "Mn(wt%)", "Mo(wt%)",
            "N(wt%)", "Na(wt%)", "Nb(wt%)", "Ni(wt%)", "O(wt%)", "P(wt%)", "Pb(wt%)", "S(wt%)", "Sb(wt%)",
            "Si(wt%)", "Sn(wt%)", "Ta(wt%)", "Ti(wt%)", "V(wt%)", "W(wt%)", "Y(wt%)", "Zn(wt%)", "Zr(wt%)",
        ],
        processing_columns=[],
        target_columns=["YS(MPa)", "UTS(MPa)", "El(%)"],
        description_column="Processing_Description",
        reference_column="DOIs",
    ),
    DatasetCleanSpec(
        name="HEA",
        raw_path="datasets/HEA_data/hea.csv",
        id_column="ID",
        composition_columns=[
            "Al(at%)", "C(at%)", "Co(at%)", "Cr(at%)", "Cu(at%)", "Fe(at%)", "Mn(at%)", "Mo(at%)", "Nb(at%)",
            "Ni(at%)", "Ta(at%)", "Ti(at%)", "V(at%)", "W(at%)",
        ],
        processing_columns=[
            "Hom_Temp(K)", "CR(%)", "recrystalize temperature/K", "recrystalize time/mins",
            "Anneal_Temp(K)", "Anneal_Time(h)", "aging temperature/K", "aging time/hours",
        ],
        target_columns=["YS(MPa)", "UTS(MPa)", "El(%)"],
        description_column="Processing_Description",
        reference_column="Number",
    ),
    DatasetCleanSpec(
        name="MatbenchSteels",
        raw_path="datasets/matbench_convert/matbench_steels.csv",
        id_column="ID",
        composition_columns=[
            "Al(at%)", "C(at%)", "Co(at%)", "Cr(at%)", "Fe(at%)", "Mn(at%)", "Mo(at%)", "N(at%)", "Nb(at%)",
            "Ni(at%)", "Si(at%)", "Ti(at%)", "V(at%)", "W(at%)",
        ],
        processing_columns=[],
        target_columns=["yield strength"],
        description_column=None,
        reference_column="composition",
    ),
]


def clean_dataset(spec: DatasetCleanSpec, output_dir: Path) -> dict:
    raw_file = Path(spec.raw_path)
    raw_df = pd.read_csv(raw_file)
    raw_rows = len(raw_df)
    raw_sha = file_sha256(raw_file)

    # 1. Identity columns defining unique physical material state
    identity_cols = list(spec.composition_columns) + list(spec.processing_columns)
    if spec.description_column and spec.description_column in raw_df.columns:
        identity_cols.append(spec.description_column)

    # Check for NaNs
    null_counts = raw_df[identity_cols + spec.target_columns].isnull().sum()
    if null_counts.sum() > 0:
        raise ValueError(f"Found missing values in {spec.name}: {null_counts[null_counts > 0].to_dict()}")

    # 2. Group by identity conditions
    grouped = raw_df.groupby(identity_cols, sort=False)
    clean_rows = []
    audit_rows = []

    for idx, (ident_key, group) in enumerate(grouped, start=1):
        n_repeats = len(group)
        source_ids = group[spec.id_column].astype(str).tolist()
        source_ids_str = "; ".join(source_ids)

        # Aggregate targets
        target_means = {}
        target_stds = {}
        for t in spec.target_columns:
            vals = group[t].to_numpy(dtype=float)
            target_means[t] = float(np.mean(vals))
            target_stds[f"{t}_std"] = float(np.std(vals, ddof=1)) if n_repeats > 1 else 0.0

        clean_row = {
            "clean_id": f"{spec.name}_{idx:04d}",
            "primary_source_id": str(group[spec.id_column].iloc[0]),
            "repeat_count": n_repeats,
            "source_ids": source_ids_str,
        }
        # Add identity features
        if len(identity_cols) == 1:
            clean_row[identity_cols[0]] = ident_key
        else:
            for col, val in zip(identity_cols, ident_key):
                clean_row[col] = val

        # Add target means
        clean_row.update(target_means)
        clean_rows.append(clean_row)

        if n_repeats > 1:
            audit_row = {
                "clean_id": f"{spec.name}_{idx:04d}",
                "repeat_count": n_repeats,
                "source_ids": source_ids_str,
            }
            for t in spec.target_columns:
                audit_row[f"{t}_raw_values"] = str(group[t].tolist())
                audit_row[f"{t}_mean"] = target_means[t]
                audit_row[f"{t}_std"] = target_stds[f"{t}_std"]
                audit_row[f"{t}_spread"] = float(group[t].max() - group[t].min())
            audit_rows.append(audit_row)

    clean_df = pd.DataFrame(clean_rows)
    clean_out_path = output_dir / f"{spec.name.lower()}_clean.csv"
    clean_df.to_csv(clean_out_path, index=False)
    clean_sha = file_sha256(clean_out_path)

    # Save audit file
    audit_df = pd.DataFrame(audit_rows)
    audit_out_path = output_dir / f"{spec.name.lower()}_dedup_audit.csv"
    audit_df.to_csv(audit_out_path, index=False)

    summary = {
        "name": spec.name,
        "raw_path": spec.raw_path,
        "raw_sha256": raw_sha,
        "raw_rows": raw_rows,
        "clean_rows": len(clean_df),
        "merged_rows_count": raw_rows - len(clean_df),
        "duplicate_groups_count": len(audit_rows),
        "clean_path": str(clean_out_path.resolve().relative_to(Path.cwd().resolve())),
        "clean_sha256": clean_sha,
        "audit_path": str(audit_out_path.resolve().relative_to(Path.cwd().resolve())),
        "target_columns": spec.target_columns,
        "composition_features_count": len(spec.composition_columns),
        "processing_features_count": len(spec.processing_columns),
    }
    return summary


def run_clean_pipeline(output_dir: Path | None = None) -> dict:
    out_dir = output_dir or (Path.cwd() / "datasets" / "cleaned")
    out_dir.mkdir(parents=True, exist_ok=True)

    manifest = {
        "pipeline": "materials_design_campaign_data_cleaning",
        "protocol": "Design_campaign_simulation_protocol-2.docx, Section 2 (Deduplication & Target Averaging)",
        "datasets": [],
    }

    for spec in DATASET_SPECS:
        summary = clean_dataset(spec, out_dir)
        manifest["datasets"].append(summary)
        print(
            f"[{spec.name:15s}] Raw: {summary['raw_rows']:4d} rows -> Clean: {summary['clean_rows']:4d} rows "
            f"({summary['duplicate_groups_count']} duplicate groups merged)"
        )

    manifest_path = out_dir / "data_cleaning_manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\nManifest successfully written to: {manifest_path}")
    return manifest


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=Path("datasets/cleaned"))
    args = parser.parse_args()
    run_clean_pipeline(args.output_dir)


if __name__ == "__main__":
    main()
