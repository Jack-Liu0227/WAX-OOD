from __future__ import annotations

import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[2]
SCRIPT_ROOT = PROJECT_ROOT / "scripts" / "scripts.data_processing"
if str(SCRIPT_ROOT) not in sys.path:
    sys.path.insert(0, str(SCRIPT_ROOT))


@pytest.fixture(scope="session")
def project_root() -> Path:
    return PROJECT_ROOT


@pytest.fixture(scope="session")
def reference_root() -> Path:
    configured = os.environ.get("BERT_ML_OOD_SPLITS")
    path = (
        Path(configured)
        if configured
        else PROJECT_ROOT / "Model_Results/validation/split_reference"
    )
    if not path.exists():
        pytest.skip(f"BERT_ML OOD reference root is unavailable: {path}")
    return path.resolve()


@pytest.fixture(scope="session")
def dataset_catalog(project_root: Path) -> dict[str, dict[str, object]]:
    path = project_root / "configs" / "datasets.yaml"
    payload = yaml.safe_load(path.read_text(encoding="utf-8"))
    payload["datasets"]["Al"]["raw_data"] = (
        "Model_Results/validation/datasets/legacy831/aluminum.csv"
    )
    return payload["datasets"]


@pytest.fixture()
def synthetic_alloy_df() -> pd.DataFrame:
    rng = np.random.default_rng(7)
    row_count = 60
    aluminium = rng.uniform(70.0, 99.0, row_count)
    copper = rng.uniform(0.0, 10.0, row_count)
    magnesium = 100.0 - aluminium - copper
    process_temp = rng.normal(500.0, 70.0, row_count)
    process_time = rng.uniform(0.5, 24.0, row_count)
    target = (
        120.0
        + 3.5 * copper
        + 1.3 * magnesium
        + 0.25 * process_temp
        + rng.normal(0.0, 8.0, row_count)
    )
    return pd.DataFrame(
        {
            "ID": np.arange(1, row_count + 1),
            "References": [f"ref-{index % 5}" for index in range(row_count)],
            "Al(wt%)": aluminium,
            "Cu(wt%)": copper,
            "Mg(wt%)": magnesium,
            "Solution Temperature(℃)": process_temp,
            "Solution Time(h)": process_time,
            "YS(MPa)": target * 0.75,
            "UTS(MPa)": target,
        }
    )
