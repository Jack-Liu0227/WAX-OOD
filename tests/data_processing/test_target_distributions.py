from __future__ import annotations

from pathlib import Path

import pandas as pd

import scripts.plotting.split_diagnostics as distributions
from scripts.data_processing.artifacts import PartitionFiles, SplitManifestGroup


def _partition(tmp_path: Path, name: str, fold_index: int | None) -> PartitionFiles:
    train = tmp_path / name / "train.csv"
    test = tmp_path / name / "test.csv"
    train.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame({"target": [1.0, 2.0, 3.0]}).to_csv(train, index=False)
    pd.DataFrame({"target": [4.0, 5.0]}).to_csv(test, index=False)
    return PartitionFiles(
        fold_index=fold_index,
        train_file=train,
        test_file=test,
        train_label="train",
        test_label="test",
    )


def _group(
    tmp_path: Path, *, alloy: str, dataset: str, strategy: str, partition_count: int = 1
) -> SplitManifestGroup:
    shared = _partition(tmp_path, f"{alloy}_{strategy}", None)
    partitions = tuple(
        PartitionFiles(
            fold_index=index if partition_count > 1 else None,
            train_file=shared.train_file,
            test_file=shared.test_file,
            train_label=shared.train_label,
            test_label=shared.test_label,
        )
        for index in range(partition_count)
    )
    return SplitManifestGroup(
        manifest_path=tmp_path / alloy / strategy / "split_manifest.json",
        alloy_type=alloy,
        dataset_name=dataset,
        data_file=f"datasets/{dataset}.csv",
        target_column="target",
        split_strategy=strategy,
        partitions=partitions,
    )


def test_fifty_fold_plot_is_paginated_by_ten(tmp_path: Path, monkeypatch) -> None:
    group = _group(
        tmp_path,
        alloy="MatbenchLogGvrh",
        dataset="matbench_log_gvrh",
        strategy="loco",
        partition_count=50,
    )
    loaded = distributions.load_group_partitions(group)
    monkeypatch.setattr(distributions, "_plot_partition_panel", lambda *args, **kwargs: None)
    output = tmp_path / "plots" / "target_distribution.png"
    output.parent.mkdir(parents=True)
    output.write_bytes(b"stale")
    written = distributions.render_group_plot(
        group, loaded, output, bins=5, dpi=20, max_panels_per_figure=10
    )
    assert [path.name for path in written] == [
        f"target_distribution_page_{index:02d}.png" for index in range(1, 6)
    ]
    assert all(path.is_file() for path in written)
    assert not output.exists()


def test_merge_existing_replaces_selected_groups_without_duplicates(tmp_path: Path) -> None:
    output = tmp_path / "scripts.plotting.split_diagnostics"
    old_group = _group(tmp_path, alloy="Al", dataset="aluminum", strategy="target_extrapolation")
    new_group = _group(
        tmp_path, alloy="Al2", dataset="aluminum_clean", strategy="target_extrapolation"
    )
    distributions.generate_distribution_reports([old_group], output_root=output, bins=5, dpi=20)
    for _ in range(2):
        distributions.generate_distribution_reports(
            [new_group], output_root=output, bins=5, dpi=20, merge_existing=True
        )
    summary = pd.read_csv(output / "distribution_stats.csv")
    data = pd.read_csv(output / "target_distribution_data.csv")
    assert set(summary["alloy_type"]) == {"Al", "Al2"}
    assert set(data["alloy_type"]) == {"Al", "Al2"}
    assert len(summary) == 4
    assert len(data) == 10
    assert not summary.duplicated(
        [*distributions.GROUP_KEY_COLUMNS, "fold_index", "partition"]
    ).any()


def test_distribution_cli_defaults_to_ten_panels_and_no_merge() -> None:
    args = distributions.build_argument_parser().parse_args([])
    assert args.max_panels_per_figure == 10
    assert args.merge_existing is False
