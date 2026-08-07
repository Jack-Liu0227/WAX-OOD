from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path


WAX_ROOT = Path(__file__).resolve().parents[2]
PROJECT_ROOT = WAX_ROOT.parent
BERT_ROOT = PROJECT_ROOT / "BERT_ML" / "output"
FEWSHOT_ROOT = PROJECT_ROOT / "fewshot-guided" / "output" / "ood" / "k5"
DEFAULT_TARGET = WAX_ROOT / "OOD"

TRADITIONAL_MODEL_DIRS = {
    "catboost_results": "catboost",
    "lightgbm_results": "lightgbm",
    "mlp_results": "mlp",
    "sklearn_rf_results": "sklearn_rf",
    "xgboost_results": "xgboost",
}

PURE_PROTOCOLS = (
    ("target_extrapolation", "extrapolation"),
    ("random_cv_baseline", "random_cv_baseline"),
    ("loco_k5", "loco"),
    ("sparse_x_cluster_k5", "sparse_x_cluster"),
    ("sparse_x_single_k5", "sparse_x_single"),
    ("sparse_y_cluster_k5", "sparse_y_cluster"),
    ("sparse_y_single_k5", "sparse_y_single"),
)

HYBRID_PROTOCOLS = (
    ("loco", "loco"),
    ("random_cv", "random_cv"),
    ("sparse_x_cluster", "sparse_x_cluster"),
    ("sparse_x_single", "sparse_x_single"),
    ("sparse_y_cluster", "sparse_y_cluster"),
    ("sparse_y_single", "sparse_y_single"),
)


@dataclass(frozen=True, slots=True)
class Bundle:
    name: str
    source: Path
    mode: str
    model: str
    scenario: str
    target_root: Path
    kind: str = "normal"


@dataclass(frozen=True, slots=True)
class Entry:
    source: Path
    target: Path
    target_relative: str
    bundle_name: str
    mode: str
    model: str
    scenario: str
    size: int
    mtime_ns: int


def build_bundles() -> list[Bundle]:
    bundles: list[Bundle] = []
    pure_base = Path("results") / "pure_ood"
    hybrid_base = Path("results") / "hybrid_ood" / "k5"

    pure_bert_models = (
        ("traditional_ml", "experiment1_all_ml_models", "traditional"),
        ("scibert", "experiment2a_all_nn_scibert", "normal"),
        ("steelbert", "experiment2b_all_nn_steelbert", "normal"),
        ("matscibert", "experiment2c_all_nn_matscibert", "normal"),
        ("llmprop", "experiment3_llmprop", "normal"),
    )
    for model, prefix, kind in pure_bert_models:
        for scenario, source_suffix in PURE_PROTOCOLS:
            bundles.append(
                Bundle(
                    name=f"pure:{model}:{scenario}",
                    source=BERT_ROOT / "ood_results" / f"{prefix}_{source_suffix}",
                    mode="pure_ood",
                    model=model,
                    scenario=scenario,
                    target_root=pure_base,
                    kind=kind,
                )
            )

    hybrid_bert_models = (
        ("traditional_ml", "experiment_hybrid_all_ml_models", "traditional"),
        ("scibert", "experiment_hybrid_all_nn_scibert", "normal"),
        ("steelbert", "experiment_hybrid_all_nn_steelbert", "normal"),
        ("matscibert", "experiment_hybrid_all_nn_matscibert", "normal"),
        ("llmprop", "experiment_hybrid_llmprop", "normal"),
    )
    for model, prefix, kind in hybrid_bert_models:
        for scenario, source_suffix in HYBRID_PROTOCOLS:
            bundles.append(
                Bundle(
                    name=f"hybrid:{model}:{scenario}",
                    source=BERT_ROOT / "ood_hybrid_results" / f"{prefix}_{source_suffix}",
                    mode="hybrid_ood",
                    model=model,
                    scenario=scenario,
                    target_root=hybrid_base,
                    kind=kind,
                )
            )

    for model, source_root in (
        ("tabpfn25p_numeric", BERT_ROOT / "ood_results_TabPFN-2.5-Plus-Numeric"),
        ("tabpfn25p_text", BERT_ROOT / "ood_results_TabPFN-2.5-Plus-Text"),
    ):
        for scenario, _ in PURE_PROTOCOLS:
            bundles.append(
                Bundle(
                    name=f"pure:{model}:{scenario}",
                    source=source_root / scenario,
                    mode="pure_ood",
                    model=model,
                    scenario=scenario,
                    target_root=pure_base,
                )
            )

    for model, source_root in (
        ("tabpfn25p_numeric", BERT_ROOT / "ood_hybrid_results_TabPFN-2.5-Plus-Numeric"),
        ("tabpfn25p_text", BERT_ROOT / "ood_hybrid_results_TabPFN-2.5-Plus-Text"),
    ):
        for scenario, source_suffix in HYBRID_PROTOCOLS:
            bundles.append(
                Bundle(
                    name=f"hybrid:{model}:{scenario}",
                    source=source_root / f"hybrid_extrapolation_{source_suffix}_k5",
                    mode="hybrid_ood",
                    model=model,
                    scenario=scenario,
                    target_root=hybrid_base,
                )
            )

    pure_fewshot = {
        "target_extrapolation": "strength_ood_extrapolation_no_analysis",
        "random_cv_baseline": "strength_ood_random_cv_baseline_no_analysis",
        "loco_k5": "strength_ood_loco_k5_no_analysis",
        "sparse_x_cluster_k5": "strength_ood_sparse_x_cluster_k5_no_analysis",
        "sparse_x_single_k5": "strength_ood_sparse_x_single_k5_no_analysis",
        "sparse_y_cluster_k5": "strength_ood_sparse_y_cluster_k5_no_analysis",
        "sparse_y_single_k5": "strength_ood_sparse_y_single_k5_no_analysis",
    }
    for scenario, source_name in pure_fewshot.items():
        bundles.append(
            Bundle(
                name=f"pure:fewshot_gpt54:{scenario}",
                source=FEWSHOT_ROOT / source_name,
                mode="pure_ood",
                model="fewshot_gpt54",
                scenario=scenario,
                target_root=pure_base,
            )
        )

    for scenario, source_suffix in HYBRID_PROTOCOLS:
        bundles.append(
            Bundle(
                name=f"hybrid:fewshot_gpt54:{scenario}",
                source=FEWSHOT_ROOT / f"strength_ood_hybrid_extrapolation_{source_suffix}_no_analysis",
                mode="hybrid_ood",
                model="fewshot_gpt54",
                scenario=scenario,
                target_root=hybrid_base,
            )
        )
    return bundles


def excluded_sources() -> list[tuple[Path, str]]:
    excluded: list[tuple[Path, str]] = [
        (
            BERT_ROOT / "ood_results_TabPFN-V2-Numeric",
            "User requested complete exclusion of TabPFN V2 Numeric.",
        ),
        (
            BERT_ROOT / "ood_hybrid_results_TabPFN-V2-Numeric",
            "User requested complete exclusion of TabPFN V2 Numeric.",
        ),
    ]
    pure_roots = (
        "ood_results_TabPFN-2.5-Plus-Numeric",
        "ood_results_TabPFN-2.5-Plus-Text",
    )
    for root_name in pure_roots:
        root = BERT_ROOT / root_name
        for name in (
            "loco",
            "sparse_x_cluster",
            "sparse_x_single",
            "sparse_y_cluster",
            "sparse_y_single",
            "batch_logs",
        ):
            excluded.append(
                (
                    root / name,
                    "Not a selected Pure result bundle; selected k5 counterpart is imported.",
                )
            )
    hybrid_roots = (
        "ood_hybrid_results_TabPFN-2.5-Plus-Numeric",
        "ood_hybrid_results_TabPFN-2.5-Plus-Text",
    )
    for root_name in hybrid_roots:
        excluded.append(
            (
                BERT_ROOT / root_name / "batch_logs",
                "Mixed batch launcher logs outside selected result bundles.",
            )
        )
    excluded.extend(
        [
            (FEWSHOT_ROOT / "confidence_ood_relationship", "Out of scope analysis output."),
            (
                FEWSHOT_ROOT / "strength_ood_training_size_ood_no_analysis",
                "Out of scope training-size study.",
            ),
        ]
    )
    return excluded


def map_target(bundle: Bundle, relative: Path) -> tuple[str, Path]:
    if bundle.kind != "traditional":
        return bundle.model, bundle.target_root / bundle.model / bundle.scenario / relative

    parts = relative.parts
    for index, part in enumerate(parts[:-1]):
        if part.lower() != "model_comparison":
            continue
        model = (
            TRADITIONAL_MODEL_DIRS.get(parts[index + 1].lower())
            if index + 1 < len(parts)
            else None
        )
        if model is None:
            continue
        before = parts[:index]
        after = parts[index + 2 :]
        target = bundle.target_root / "traditional_ml" / model / bundle.scenario
        if before:
            target = target.joinpath(*before)
        if after:
            target = target.joinpath(*after)
        return model, target

    return "_common", bundle.target_root / "_common" / bundle.scenario / relative
