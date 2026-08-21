from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path


MAIN_ANALYSIS_ID = (
    "wax_v2_p1_q2_cc_train_standard_median_vfa0_vfr1e-08_exact_i1000000"
)
W2_ANALYSIS_ID = "uwax_sensitivity_p2_q2_train_standard_median_exact_v1"

TASK_IDS = (
    "al_uts",
    "hea_el",
    "hea_uts",
    "matbench_steel_ys",
    "steel_el",
    "steel_uts",
    "ti_el",
    "ti_uts",
)

TASK_LABELS = {
    "al_uts": "Al | UTS",
    "hea_el": "HEA | El",
    "hea_uts": "HEA | UTS",
    "matbench_steel_ys": "Matbench steel | YS",
    "steel_el": "Steel | El",
    "steel_uts": "Steel | UTS",
    "ti_el": "Ti | El",
    "ti_uts": "Ti | UTS",
}

UNIQUE_X_TASKS = (
    "al_uts",
    "hea_uts",
    "matbench_steel_ys",
    "steel_uts",
    "ti_uts",
)

# These figures compare composition and processing within the same X space.
# Steel X spaces have no processing variables, so they remain in the audit tables
# but are excluded from the role-comparison figures.
ROLE_COMPARISON_X_TASKS = (
    "al_uts",
    "hea_uts",
    "ti_uts",
)

X_SPACE_TASKS = {
    "al_uts": ("al_uts",),
    "hea_uts": ("hea_el", "hea_uts"),
    "matbench_steel_ys": ("matbench_steel_ys",),
    "steel_uts": ("steel_el", "steel_uts"),
    "ti_uts": ("ti_el", "ti_uts"),
}

X_SPACE_LABELS = {
    "al_uts": "Al",
    "hea_uts": "HEA",
    "matbench_steel_ys": "Matbench steel",
    "steel_uts": "Steel",
    "ti_uts": "Ti",
}


@dataclass(frozen=True, slots=True)
class FollowupConfig:
    project_root: Path
    source_database: Path
    splits_root: Path
    output_root: Path
    analysis_id: str = MAIN_ANALYSIS_ID
    w2_analysis_id: str = W2_ANALYSIS_ID
    bootstrap: int = 2_000
    random_state: int = 42
    force: bool = False

    @classmethod
    def default(cls, project_root: str | Path = ".") -> "FollowupConfig":
        root = Path(project_root).resolve()
        return cls(
            project_root=root,
            source_database=root / "wax_error_relationship" / "data" / "results.duckdb",
            splits_root=root / "output" / "ood_splits",
            output_root=root / "output" / "wax_followups",
        )

    @property
    def data_dir(self) -> Path:
        return self.output_root / "data"

    @property
    def source_data_dir(self) -> Path:
        return self.output_root / "source_data"

    @property
    def figure_dir(self) -> Path:
        return self.output_root / "figures"

    @property
    def cache_dir(self) -> Path:
        return self.output_root / "cache"

    @property
    def role_subgroup_root(self) -> Path:
        return self.output_root / "composition_processing_subgroups"

    @property
    def role_subgroup_source_data_dir(self) -> Path:
        return self.role_subgroup_root / "source_data"

    @property
    def role_subgroup_figure_dir(self) -> Path:
        return self.role_subgroup_root / "figures"

    @property
    def derived_database(self) -> Path:
        return self.data_dir / "wax_followups.duckdb"
