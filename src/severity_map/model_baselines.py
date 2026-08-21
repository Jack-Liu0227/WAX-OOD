"""Model-family and fixed-traditional-member baseline documentation.

The manuscript reduces 12 raw prediction models to 6 comparison methods.  Four
of those methods are single fixed models (TabPFN Numeric, TabPFN Text, LLM-Prop,
GPT-5.4); two are *best-of-family* oracles (``Traditional-best`` from
CatBoost/LightGBM/MLP/RF/XGB and ``BERT-best`` from MatSciBERT/SciBERT/SteelBERT).

``Traditional-best`` selects, per condition, whichever family member has the
lowest test MAE.  That is an oracle selection: the winning member can differ
across conditions, and the family is credited with the best member everywhere.
This module documents the mapping and states exactly what a **fixed
traditional-member baseline** (a single always-chosen member such as CatBoost)
would require, without silently redefining the canonical MAE aggregation.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

FAMILIES: dict[str, dict[str, list[str]]] = {
    "Traditional": {
        "best_of_family_method": "Traditional-best",
        "members": ["CatBoost", "LightGBM", "MLP", "RF", "XGB"],
    },
    "BERT": {
        "best_of_family_method": "BERT-best",
        "members": ["MatSciBERT", "SciBERT", "SteelBERT"],
    },
}

FIXED_SINGLE_METHODS: list[str] = [
    "TabPFN Numeric",
    "TabPFN Text",
    "LLM-Prop",
    "GPT-5.4",
]

ALL_METHODS: list[str] = [
    "Traditional-best",
    "BERT-best",
    "TabPFN Numeric",
    "TabPFN Text",
    "LLM-Prop",
    "GPT-5.4",
]

# Raw model identifiers in the OOD prediction catalog -> method mapping.
MODEL_TO_METHOD: dict[str, str] = {
    "catboost": "Traditional-best",
    "lightgbm": "Traditional-best",
    "mlp": "Traditional-best",
    "sklearn_rf": "Traditional-best",
    "xgboost": "Traditional-best",
    "matscibert": "BERT-best",
    "scibert": "BERT-best",
    "steelbert": "BERT-best",
    "tabpfn25p_numeric": "TabPFN Numeric",
    "tabpfn25p_text": "TabPFN Text",
    "llmprop": "LLM-Prop",
    "fewshot_gpt54": "GPT-5.4",
}


@dataclass(frozen=True, slots=True)
class FixedBaselineSpec:
    method: str
    fixed_member: str
    selection: str
    rationale: str
    required_source: str


FIXED_MEMBER_OPTIONS: list[FixedBaselineSpec] = [
    FixedBaselineSpec(
        method="Traditional-fixed-CatBoost",
        fixed_member="CatBoost",
        selection="fixed member selected a priori on every condition",
        rationale=(
            "Replaces the oracle best-of-family choice with a single traditional "
            "tree ensemble that is never swapped across conditions."
        ),
        required_source="per-condition test MAE for catboost (sample-pooled, identical test rows)",
    ),
    FixedBaselineSpec(
        method="Traditional-fixed-RF",
        fixed_member="sklearn_rf",
        selection="fixed member selected a priori on every condition",
        rationale=(
            "Random Forest is the reference tabular baseline; a fixed-RF comparison "
            "tests whether best-of-family Traditional owes its standing to oracle selection."
        ),
        required_source="per-condition test MAE for sklearn_rf (sample-pooled, identical test rows)",
    ),
]


def mapping_table() -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for raw_model, method in sorted(MODEL_TO_METHOD.items()):
        rows.append(
            {
                "raw_model": raw_model,
                "method": method,
                "selection": (
                    "best_of_family_oracle"
                    if method in {"Traditional-best", "BERT-best"}
                    else "fixed_single_model"
                ),
            }
        )
    return rows


def family_table() -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for family, info in FAMILIES.items():
        rows.append(
            {
                "family": family,
                "method": info["best_of_family_method"],
                "members": info["members"],
                "oracle": True,
            }
        )
    for method in FIXED_SINGLE_METHODS:
        rows.append({"family": "single", "method": method, "members": [], "oracle": False})
    return rows


def fixed_baseline_table() -> list[dict[str, Any]]:
    return [
        {
            "method": spec.method,
            "fixed_member": spec.fixed_member,
            "selection": spec.selection,
            "rationale": spec.rationale,
            "required_source": spec.required_source,
        }
        for spec in FIXED_MEMBER_OPTIONS
    ]


def build_baseline_manifest(output_dir: Path) -> Path:
    """Write the mapping/fixed-member baseline documentation as source JSON."""

    output_dir.mkdir(parents=True, exist_ok=True)
    payload: dict[str, Any] = {
        "schema_version": 1,
        "methods": ALL_METHODS,
        "n_raw_models": len(MODEL_TO_METHOD),
        "n_methods": len(ALL_METHODS),
        "note": (
            "canonical_mae_definition: sample-pooled MAE over identical test rows "
            "per (task, protocol, fold); Traditional-best/BERT-best pick the "
            "family member with the lowest per-condition MAE."
        ),
        "mapping": mapping_table(),
        "families": family_table(),
        "fixed_member_baselines": fixed_baseline_table(),
    }
    path = output_dir / "model_method_mapping.json"
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    return path
