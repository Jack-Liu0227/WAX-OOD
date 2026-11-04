from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from scripts.analysis.attribution import WaxSettings, compute_or_load_wax, wax_cache_key
from scripts.data_processing.partitions import SplitJob


@pytest.fixture
def inputs(tmp_path: Path):
    train = pd.DataFrame(
        {"ID": ["001", "002", "003"], "porosity": [0.0, 1.0, 2.0], "flux": [2.0, 3.0, 4.0]}
    )
    test = pd.DataFrame({"ID": ["004", "005"], "porosity": [3.0, 4.0], "flux": [5.0, 6.0]})
    train.to_csv(tmp_path / "train.csv", index=False)
    test.to_csv(tmp_path / "test.csv", index=False)
    job = SplitJob(
        manifest_path=tmp_path / "spec.yaml",
        mode="explicit",
        alloy="membrane",
        dataset="porous_cells",
        target="flux",
        strategy="holdout",
        scenario="flow",
        fold_index=None,
        train_path=tmp_path / "train.csv",
        test_path=tmp_path / "test.csv",
        feature_columns=("porosity",),
        feature_roles={"porosity": "geometry"},
        train_identity={"row_hash": "declared_train"},
        test_identity={"row_hash": "declared_test"},
        test_subsets={},
    )
    return train, test, job


def test_cache_follows_actual_frame_values_even_with_unchanged_declared_hashes(
    tmp_path: Path, inputs
) -> None:
    train, test, job = inputs
    settings = WaxSettings(device="cpu")
    first = compute_or_load_wax(job, train, test, settings, cache_dir=tmp_path / "cache")
    again = compute_or_load_wax(job, train, test, settings, cache_dir=tmp_path / "cache")
    assert again.cache_hit and again.cache_key == first.cache_key
    assert again.sample_ids == ("004", "005")
    changed = test.copy()
    changed["porosity"] *= 10
    newer = compute_or_load_wax(job, train, changed, settings, cache_dir=tmp_path / "cache")
    assert not newer.cache_hit and newer.cache_key != first.cache_key
    assert newer.distance > first.distance
    assert wax_cache_key(job, settings) != wax_cache_key(
        replace(job, dataset="another_dataset"), settings
    )
    before = wax_cache_key(job, settings)
    changed.to_csv(job.test_path, index=False)
    assert wax_cache_key(job, settings) != before
    assert not list((tmp_path / "cache").glob("*.tmp"))


def test_cache_embedded_identity_is_checked_before_reuse(tmp_path: Path, inputs) -> None:
    train, test, job = inputs
    settings = WaxSettings(device="cpu")
    result = compute_or_load_wax(job, train, test, settings, cache_dir=tmp_path / "cache")
    path = tmp_path / "cache" / f"{result.cache_key}.npz"
    with np.load(path, allow_pickle=False) as cache:
        arrays = {name: cache[name] for name in cache.files}
    arrays["cache_key"] = np.asarray("different-inputs")
    np.savez_compressed(path, **arrays)
    with pytest.raises(ValueError, match="cache metadata mismatch"):
        compute_or_load_wax(job, train, test, settings, cache_dir=tmp_path / "cache")
