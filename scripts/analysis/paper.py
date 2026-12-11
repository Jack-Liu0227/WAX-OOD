from __future__ import annotations

import json
import os
import runpy
import shutil
import subprocess
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy.stats import false_discovery_control, spearmanr

from regression import (
    cluster_bootstrap,
    design,
    fit,
    predict_partial_response,
    shapley,
    standardize,
)
from scripts._shared.contracts import InputBundle
from scripts._shared.io import atomic_csv
from scripts.analysis.calibration import prepare_integrated_tables
from scripts.analysis.model_ranking import model_comparisons
from scripts.analysis.occupancy import compute_occupancy_sweep
from scripts.analysis.training_size import random_baseline_summary, task_interval, training_summary

ROOT = Path(__file__).resolve().parents[2]


class PaperAnalysis:
    def __init__(
        self,
        bundle: InputBundle,
        config: dict[str, Any],
        output: Path,
        *,
        resample_taskwise: bool = False,
    ):
        self.bundle, self.config, self.output = (bundle, config, output.resolve())
        self.resample_taskwise = resample_taskwise
        self.origins: dict[str, str] = {}
        self.cache: dict[str, Any] = {}

    def reference(self, figure: str, name: str, **kwargs: Any) -> pd.DataFrame:
        return self.bundle.table(f"reference/{figure}/source_data/{name}", **kwargs)

    def emit(
        self,
        figure: str,
        name: str,
        table: pd.DataFrame,
        origin: str,
        *,
        keys: list[str] | None = None,
    ) -> None:
        expected = self.reference(figure, name)
        if keys:
            if table.duplicated(keys).any():
                raise ValueError(f"Duplicate derived identities: {figure}/{name}")
            order = pd.MultiIndex.from_frame(expected[keys])
            table = table.set_index(keys).reindex(order).reset_index()
        missing = set(expected.columns).difference(table.columns)
        if missing:
            raise ValueError(f"Derivation omitted columns: {figure}/{name}: {missing}")
        atomic_csv(self.output / figure / "source_data" / name, table[expected.columns])
        self.origins[name] = origin

    def raw_model(self) -> tuple[pd.DataFrame, dict[str, Any]]:
        if "regression" not in self.cache:
            raw = self.bundle.table(
                "support/framework/model_runs_raw_nrmse.csv",
                numeric=["nrmse", "rmse", "train_target_sd"],
                keys=["environment_id", "model_id"],
            )
            np.testing.assert_allclose(raw.nrmse, raw.rmse / raw.train_target_sd, atol=1e-12)
            frame, scaling = standardize(
                raw, self.config["severity_fields"], environment="environment_id"
            )
            frame["interaction_raw"] = frame.z_Rx * frame.z_Ry
            self.cache["regression"] = (frame, scaling)
        return self.cache["regression"]

    def main_fit(self) -> tuple[Any, pd.DataFrame, pd.DataFrame, dict[str, Any]]:
        if "main_fit" not in self.cache:
            frame, scaling = self.raw_model()
            predictors = ["z_Rx", "z_Ry", "interaction_raw"]
            effects = {"task_id": "task", "model_id": "model"}
            result = fit(frame, "nrmse", predictors, effects)
            draws = cluster_bootstrap(
                frame,
                "nrmse",
                predictors,
                effects,
                cluster="environment_id",
                strata="task_id",
                replicates=2000,
                seed=42,
            )
            saved = self.bundle.table("support/framework/main_model_bootstrap_raw.csv")
            np.testing.assert_allclose(draws.to_numpy(), saved.to_numpy(), atol=1e-10, rtol=1e-10)
            self.cache["main_fit"] = (result, draws, design(frame, predictors, effects), scaling)
        return self.cache["main_fit"]

    def occupancy(self, figure: str) -> None:
        if figure == "Figure_2":
            source = self.reference(figure, "Figure_2a.csv")
            for field in ["x", "y"]:
                source[f"R{field}"] = source[f"W{field}"] / source[f"W{field}_random"]
                source[f"z_R{field}"] = (source[f"R{field}"] - source[f"R{field}"].mean()) / source[
                    f"R{field}"
                ].std(ddof=0)
            source["interaction_raw"] = source.z_Rx * source.z_Ry
            self.emit(
                figure,
                "Figure_2a.csv",
                source,
                "severity ratios from frozen OT evaluations; population scaling",
            )
            pairs = [
                ("Figure_2b.csv", source, ["task_id", "base_strategy"]),
                ("Figure_2b_q005.csv", source, ["task_id", "base_strategy"]),
            ]
        else:
            pairs = []
            for name, raw_name in [
                ("Figure_S2b.csv", "Figure_S2a_composition.csv"),
                ("Figure_S2d.csv", "Figure_S2c_mixed_native_ofm.csv"),
            ]:
                raw = self.reference(figure, raw_name)
                raw = raw[raw.method_short.ne("RandCV")]
                pairs.append((name, raw, ["profile_id", "task_id", "method_short"]))
        for name, data, groups in pairs:
            quantiles = self.reference(figure, name).q.tolist()
            actual = compute_occupancy_sweep(
                data,
                quantiles,
                weighting="weighted",
                group_columns=groups,
                bootstrap_replicates=2000,
                seed=42,
            )[0]
            self.emit(
                figure,
                name,
                actual,
                "weighted occupancy; 2000 fresh independent-marginal resamples",
            )

    def figure2(self) -> None:
        figure = "Figure_2"
        self.occupancy(figure)
        result, draws, matrix, scaling = self.main_fit()
        coefficients = self.reference(figure, "Figure_2c_coefficients.csv")
        for index, row in coefficients.iterrows():
            values = draws[row.predictor]
            coefficients.loc[index, ["estimate", "ci_low", "ci_high", "bootstrap_p"]] = [
                result.coefficients[row.predictor],
                *values.quantile([0.025, 0.975]),
                2 * min(float((values <= 0).mean()), float((values >= 0).mean())),
            ]
        self.emit(
            figure,
            "Figure_2c_coefficients.csv",
            coefficients,
            "OLS and 2000 fresh environment-cluster resamples",
        )
        partial = self.reference(figure, "Figure_2c.csv")
        for predictor, mask in partial.groupby("predictor", sort=False).groups.items():
            raw = "Rx" if predictor == "z_Rx" else "Ry"
            grid = (
                partial.loc[mask, "severity_ratio"] - scaling[raw]["mean"]
            ) / scaling[raw]["population_sd"]
            curve = predict_partial_response(
                result,
                matrix,
                vary_predictor=str(predictor),
                grid=grid.to_numpy(dtype=float),
                zero_predictors=("z_Rx", "z_Ry", "interaction_raw"),
                draws=draws,
            )
            partial.loc[mask, ["estimate", "ci_low", "ci_high"]] = curve[
                ["estimate", "ci_low", "ci_high"]
            ].to_numpy()
        self.emit(
            figure,
            "Figure_2c.csv",
            partial,
            "partial response from fresh fit/bootstrap on frozen grid",
        )
        frame, _ = self.raw_model()
        shares = shapley(
            frame, "nrmse", self.config["blocks"], {"task_id": "task", "model_id": "model"}
        )
        values = self.reference(figure, "Figure_2d.csv")
        mapping = {"Task + model": "baseline", "Residual": "residual"}
        values["r2_share"] = [shares[mapping.get(block, block)] for block in values.block]
        values["percent_total_variance"] = values.r2_share * 100
        self.emit(
            figure, "Figure_2d.csv", values, "all 16 subset fits; exact block Shapley weights"
        )

    def ranking(self) -> None:
        if self.config.get("freeze_figure_3", False):
            for panel in ["a", "b", "c"]:
                result = self.reference("Figure_3", f"Figure_3{panel}.csv")
                self.emit(
                    "Figure_3",
                    f"Figure_3{panel}.csv",
                    result,
                    "frozen published baseline ranks",
                    keys=["task", "method"],
                )
            frozen_canonical = ROOT / "output/reproduction/Figure_3/canonical_comparisons.csv"
            if frozen_canonical.exists():
                shutil.copy2(frozen_canonical, self.output / "Figure_3/canonical_comparisons.csv")
            return
        frames = []
        for category in ["pure_ood", "hybrid_ood/k5"]:
            for path in sorted((self.bundle.root / "predictions" / category).glob("*.csv")):
                frames.append(
                    self.bundle.table(
                        path.relative_to(self.bundle.root).as_posix(), dtype={"sample_id": str}
                    )
                )
        canonical = model_comparisons(
            pd.concat(frames, ignore_index=True), **self.config["ranking"]
        )
        for panel, label, subset in [
            (
                "a",
                "Pure OOD",
                canonical[canonical.split_type.eq("Pure") & canonical.protocol.ne("RandCV")],
            ),
            (
                "b",
                "Hybrid Set A",
                canonical[canonical.split_type.eq("Hybrid") & canonical.subset.eq("Set A")],
            ),
            (
                "c",
                "Hybrid Set B",
                canonical[canonical.split_type.eq("Hybrid") & canonical.subset.eq("Set B")],
            ),
        ]:
            result = (
                subset.groupby(["task", "method"])
                .agg(mean_rank=("rank", "mean"), comparison_count=("rank", "size"))
                .reset_index()
            )
            result["regime"] = label
            result["display_mean_rank"] = result.mean_rank.round(1)
            self.emit(
                "Figure_3",
                f"Figure_3{panel}.csv",
                result,
                "sample prediction errors; declared family selection; complete-case mean ranks",
                keys=["task", "method"],
            )
        atomic_csv(self.output / "Figure_3/canonical_comparisons.csv", canonical)

    def attribution_samples(self, figure: str, name: str) -> None:
        sample = self.reference(figure, name)
        sample["signed_deviation"] = sample.scaled_value - sample.matched_scaled_value
        sample["absolute_contribution_pct"] = (
            100 * sample.feature_wax_relevance / sample.wax_distance
        )
        sample["signed_contribution_pct"] = (
            np.sign(sample.signed_deviation) * sample.absolute_contribution_pct
        )
        limit = float(np.quantile(np.abs(sample.signed_contribution_pct), 0.995))
        sample["contribution_clip_limit_pct"] = limit
        sample["plot_contribution_pct"] = np.clip(sample.signed_contribution_pct, -limit, limit)
        sample["clipped"] = sample.signed_contribution_pct.abs() > limit
        sample["plot_y"] = sample.display_rank - 1 + sample.jitter_offset
        self.emit(
            figure,
            name,
            sample,
            "percentages/signs/clipping from frozen per-sample OT relevance; retained display jitter",
        )

    def task_regression(self, figure: str, task: str, *, raw_scale: bool) -> None:
        data, _ = self.raw_model()
        data = data[data.task_id.eq(task)].copy()
        fields = ["Rx", "Ry", "pattern_distance"]
        response, interaction, seed = ("nrmse", "interaction_raw", 47)
        if not raw_scale:
            data["log_Rx"], data["log_Ry"] = (np.log(data.Rx), np.log(data.Ry))
            data["log_nrmse"] = np.log1p(data.nrmse)
            fields, response, interaction = (
                ["log_Rx", "log_Ry", "pattern_distance"],
                "log_nrmse",
                "interaction",
            )
            task_order = sorted(self.raw_model()[0].task_id.unique())
            seed = 42 + 10 + task_order.index(task)
        data, _ = standardize(data, fields, environment="environment_id")
        data[interaction] = data[f"z_{fields[0]}"] * data[f"z_{fields[1]}"]
        predictors = [f"z_{field}" for field in fields] + [interaction]
        result = fit(data, response, predictors, {"model_id": "model"})
        draws = cluster_bootstrap(
            data,
            response,
            predictors,
            {"model_id": "model"},
            cluster="environment_id",
            strata="task_id",
            replicates=2000,
            seed=seed,
        )
        coefficients = self.reference(figure, f"{figure}d.csv")
        for index, row in coefficients.iterrows():
            values = draws[row.predictor]
            coefficients.loc[index, ["estimate", "ci_low", "ci_high", "bootstrap_p"]] = [
                result.coefficients[row.predictor],
                *values.quantile([0.025, 0.975]),
                2 * min(float((values <= 0).mean()), float((values >= 0).mean())),
            ]
        self.emit(
            figure,
            f"{figure}d.csv",
            coefficients,
            "task-specific fit and 2000 fresh cluster resamples",
        )
        if not raw_scale:
            names = {
                name: "model[" + name.removeprefix("model_") + "]"
                for name in draws
                if name.startswith("model_")
            }
            self.emit(
                figure,
                f"{figure}e.csv",
                draws.rename(columns=names),
                "2000 fresh environment-cluster resamples",
            )

    def attribution(self, figure: str) -> None:
        task = "ti_uts" if figure == "Figure_5" else self.config["task_attribution"][figure]
        sample_name = f"{figure}b.csv"
        self.attribution_samples(figure, sample_name)
        self.task_regression(figure, task, raw_scale=figure == "Figure_5")
        if figure == "Figure_5":
            matrix = self.bundle.table(
                "support/framework/ti_uts_attribution_matrix.csv", header=[0, 1], index_col=0
            )
            extra = matrix["target_extrapolation", "single"].sort_values(ascending=False)
            panel = pd.DataFrame(
                {
                    "feature_name": extra.index.astype(str),
                    "contribution_fraction": extra.to_numpy(float),
                    "contribution_pct": extra.to_numpy(float) * 100,
                    "display_rank": np.arange(1, len(extra) + 1),
                }
            )
            self.emit(
                figure,
                "Figure_5a.csv",
                panel,
                "feature ordering and percentages from frozen global OT relevance",
            )
            panel = self.reference(figure, "Figure_5c.csv")
            for column in panel.columns[1:]:
                strategy, fold = column.removesuffix("_pct").rsplit("__", 1)
                panel[column] = [
                    100 * float(matrix.loc[feature, (strategy, fold)])
                    for feature in panel.feature_name
                ]
            self.emit(
                figure,
                "Figure_5c.csv",
                panel,
                "feature ordering and percentages from frozen global OT relevance",
            )
        else:
            matrix = self.reference(figure, f"{figure}a.csv", header=[0, 1], index_col=0)
            coefficients = self.reference(figure, f"{figure}c.csv")
            raw, _ = self.raw_model()
            env = raw[raw.task_id.eq(task)].drop_duplicates(["base_strategy", "fold_label"])
            distances = env.set_index(["base_strategy", "fold_label"]).Ry
            for index, row in coefficients.iterrows():
                feature = matrix.loc[row.feature_name].astype(float)
                feature = feature[feature.index.get_level_values(0) != "random_cv"]
                correlation = spearmanr(feature, distances.reindex(feature.index))
                coefficients.loc[index, ["mean_share", "spearman_r", "spearman_p"]] = [
                    feature.mean(),
                    correlation.statistic,
                    correlation.pvalue,
                ]
            coefficients["spearman_q"] = false_discovery_control(coefficients.spearman_p.to_numpy())
            self.emit(
                figure,
                f"{figure}c.csv",
                coefficients,
                "Spearman feature associations and BH correction from frozen OT shares",
            )

    def calibration(self) -> None:
        sample = self.bundle.table(
            "support/confidence_inputs.csv",
            dtype={"sample_id": str},
            numeric=["y_true", "y_pred", "abs_error"],
        )
        np.testing.assert_allclose(
            sample.abs_error, (sample.y_pred - sample.y_true).abs(), atol=1e-10
        )
        density = self.bundle.table(
            "support/confidence_density.csv", dtype={"sample_id": str}, numeric=["density"]
        )
        gpt_method = self.config.get("calibration", {}).get("gpt_method", "GPT-5.4")
        keys = ["task_id", "protocol", "method", "sample_id"]
        matched = sample[sample.method.ne(gpt_method)].merge(
            density[keys + ["density"]], on=keys, validate="one_to_one"
        )
        counts = (
            sample[sample.method.eq(gpt_method)]
            .groupby(["task_id", "protocol", "confidence_tier"])
            .size()
        )
        for (task, protocol, _), group in matched.groupby(
            ["task_id", "protocol", "method"], sort=False
        ):
            ordered = group.sort_values(
                ["density", "sample_id"], ascending=[False, True], kind="stable"
            )
            labels = [
                tier
                for tier in self.config["calibration"]["tiers"]
                for _ in range(int(counts.get((task, protocol, tier), 0)))
            ]
            if labels != ordered.confidence_tier.tolist():
                raise ValueError("Confidence density order no longer matches the frozen GPT counts")
        cal_cfg = {k: v for k, v in self.config["calibration"].items() if k != "gpt_method"}
        tables = prepare_integrated_tables(sample, **cal_cfg)
        for panel, table_name, keys in [
            ("a", "method_tier_summary", ["protocol", "method", "confidence_tier"]),
            ("b", "method_protocol_summary", ["method", "protocol"]),
            ("c", "method_protocol_summary", ["method", "protocol"]),
        ]:
            template = self.reference("Figure_6", f"Figure_6{panel}.csv")
            table = tables[table_name]
            template = template[keys + ["display_method"]].merge(
                table, on=keys, how="left", validate="one_to_one"
            )
            self.emit(
                "Figure_6",
                f"Figure_6{panel}.csv",
                template,
                "density tier verification; sample-level errors; fresh 10000-replicate task/protocol-cell bootstrap",
                keys=keys,
            )

    def training(self) -> None:
        config = self.config["training"]
        provenance = json.loads(
            self.bundle.path("reference/Figure_7/source_data/nmae_provenance.json").read_text(
                encoding="utf-8-sig"
            )
        )
        iqrs = provenance["task_iqr"]
        base = self.bundle.table("support/training_size/selected_degradation_ratio_by_repeat.csv")
        gpt = self.bundle.table("support/training_size_gpt54/gpt54_degradation_ratio_by_repeat.csv")
        combined = pd.concat([base, gpt], ignore_index=True)
        combined = combined[combined.task_id.isin(iqrs)]
        np.testing.assert_allclose(
            combined.degradation_ratio, combined.ood_mae / combined.random_cv_mae
        )
        for panel, axis, stream in [
            ("a", "top_tail_distant_loco", 1),
            ("b", "top20_property_extreme", 2),
        ]:
            summary = training_summary(
                combined,
                failure_axis=axis,
                metric="degradation_ratio",
                methods=config["methods"],
                fractions=config["fractions"],
                labels=config["labels"],
                iterations=config["replicates"],
                seed=config["seed"],
                stream_offset=stream,
            )
            self.emit(
                "Figure_7",
                f"Figure_7{panel}.csv",
                summary,
                "task-then-repeat hierarchical bootstrap; fresh 10000 resamples",
            )
        native = self.bundle.table("support/training_size/selected_method_raw_ood_mae_by_task.csv")
        native = native[native.task_id.isin(iqrs)].rename(
            columns={"mean_ood_mae": "native_mean_ood_mae"}
        )
        llm = gpt.groupby(["task_id", "failure_axis", "training_fraction"], as_index=False).agg(
            native_mean_ood_mae=("ood_mae", "mean"), repeat_count=("repeat_id", "nunique")
        )
        llm["display_method"] = "GPT-5.4"
        rows = pd.concat([native, llm], ignore_index=True)
        rows["task_nmae"] = rows.native_mean_ood_mae / rows.task_id.map(iqrs)
        rng = np.random.default_rng(config["seed"])
        for panel, axis in [("c", "top_tail_distant_loco"), ("d", "top20_property_extreme")]:
            actual = []
            for (method, fraction), group in rows[rows.failure_axis.eq(axis)].groupby(
                ["display_method", "training_fraction"], sort=True
            ):
                group = group.sort_values("task_id")
                point, low, high = task_interval(
                    group.task_nmae.to_numpy(), rng=rng, iterations=config["replicates"]
                )
                actual.append(
                    {
                        "source_method": method,
                        "training_fraction": fraction,
                        "mean_task_normalized_nmae": point,
                        "ci95_low": low,
                        "ci95_high": high,
                        "mean_native_ood_mae_audit": group.native_mean_ood_mae.mean(),
                    }
                )
            template = self.reference("Figure_7", f"Figure_7{panel}.csv")
            keys = ["source_method", "training_fraction"]
            derived = pd.DataFrame(actual)
            columns = [column for column in derived if column not in keys]
            template = template.drop(columns=columns).merge(derived, on=keys, validate="one_to_one")
            self.emit(
                "Figure_7",
                f"Figure_7{panel}.csv",
                template,
                "IQR-scaled task means; fresh 10000 task-only resamples",
                keys=keys,
            )

    def taskwise(self) -> None:
        directory = self.output / "Figure_S3"
        rscript = self.config["solver"]["rscript"]
        if self.resample_taskwise:
            command = [
                rscript,
                str(ROOT / "scripts/analysis/taskwise_r2.R"),
                str(self.bundle.path("support/framework/model_runs_raw_nrmse.csv")),
                str(directory / "source_data"),
                str(self.config["solver"]["taskwise_bootstrap"]),
                str(self.config["solver"]["seed"]),
            ]
            subprocess.run(
                command, check=True, cwd=ROOT, env={**os.environ, "LC_ALL": "C", "LANG": "C"}
            )
            for name in ["Figure_S3a.csv", "Figure_S3a_pattern_detail.csv", "Figure_S3b.csv"]:
                self.origins[name] = (
                    "fresh R QR clustered bootstrap; compared strictly to publication reference"
                )
            return
        source = ROOT / "scripts/analysis/taskwise_r2.R"
        text = source.read_text(encoding="utf-8-sig")
        text = text[: text.index("main_figure_path <-")]
        text += '\nwrite.csv(point_rows, file.path(output_dir, "point_estimates.csv"), row.names=FALSE, na="")\n'
        point_script = directory / "derive_points.R"
        point_script.write_text(text, encoding="utf-8")
        subprocess.run(
            [
                rscript,
                str(point_script),
                str(self.bundle.path("support/framework/model_runs_raw_nrmse.csv")),
                str(directory / "analysis_data"),
                "1",
                "42",
            ],
            check=True,
            cwd=ROOT,
            env={**os.environ, "LC_ALL": "C", "LANG": "C"},
        )
        points = pd.read_csv(directory / "analysis_data/point_estimates.csv").fillna(
            {"descriptor": ""}
        )
        boot = self.reference("Figure_S3", "Figure_S3b.csv").fillna({"descriptor": ""})
        keys = ["task_id", "level", "block", "descriptor"]
        intervals = (
            boot.groupby(keys)
            .task_r2_share_pct.agg(
                ci_low_task_r2_share_pct=lambda x: x.quantile(0.025),
                ci_high_task_r2_share_pct=lambda x: x.quantile(0.975),
                valid_replicates="size",
            )
            .reset_index()
        )
        merged = points.merge(intervals, on=keys, validate="one_to_one")
        for name, level in [
            ("Figure_S3a.csv", "top_level"),
            ("Figure_S3a_pattern_detail.csv", "pattern_detail"),
        ]:
            table = merged[merged.level.eq(level)].copy()
            table["descriptor"] = table.descriptor.where(table.descriptor.ne(""), np.nan)
            self.emit(
                "Figure_S3",
                name,
                table,
                "fresh original R QR point estimates; intervals recomputed from released 2000-replicate records",
            )
        self.origins["Figure_S3b.csv"] = (
            "frozen original R bootstrap evaluation records; all 160000 values retained"
        )

    def supplementary_derivation(self, figure: str, directory: Path) -> None:
        upstream = self.output / "Figure_2/source_data/model_runs_raw_nrmse.csv"
        upstream.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(self.bundle.path("support/run_statistics.csv"), upstream)
        source = (
            ROOT
            / "scripts/analysis"
            / {"Figure_S17": "protocol_error.py", "Figure_S19": "protocol_severity.py"}[figure]
        )
        target = directory / "derive_source_data.py"
        shutil.copy2(source, target)
        namespace = runpy.run_path(str(target))
        namespace["main"]()
        for path in (directory / "source_data").glob("*.csv"):
            self.origins[path.name] = (
                "fresh configured decomposition, contrasts, bootstrap and permutation tests"
            )

    def proximity(self, figure: str) -> None:
        if figure == "Figure_S11":
            sample = self.reference(figure, "Figure_S11b.csv")
            table = self.reference(figure, "Figure_S11a.csv")
            grouped = sample.groupby(["case_key", "cluster_id"]).distance_to_centroid.agg(
                ["mean", "median", "min", "max"]
            )
            for index, row in table.iterrows():
                actual = grouped.loc[row.case_key, row.cluster_id]
                for field in ["mean", "median", "min", "max"]:
                    table.loc[index, f"{field}_distance_to_top_tail"] = actual[field]
            self.emit(
                figure,
                "Figure_S11a.csv",
                table,
                "cluster distance summaries from frozen sample-to-centroid evaluations",
            )
        else:
            source = self.reference(figure, "Figure_S12c.csv")
            table = self.reference(figure, "Figure_S12b.csv")
            grouped = source.groupby(
                ["case_key", "threshold", "cluster_id"]
            ).distance_to_centroid.mean()
            for index, row in table.iterrows():
                ordered = grouped.loc[row.case_key, row.threshold].sort_values(kind="stable")
                table.loc[index, "nearest_cluster_mean_distance"] = ordered.iloc[0]
                table.loc[index, "second_nearest_cluster_mean_distance"] = ordered.iloc[1]
                table.loc[index, "concentration_score"] = 1 - ordered.iloc[0] / ordered.iloc[1]
            self.emit(
                figure,
                "Figure_S12b.csv",
                table,
                "threshold/cluster summaries from frozen sample-to-centroid evaluations",
            )

    def matched(self) -> None:
        metrics = self.bundle.table("support/ti_leakage_matched/ti_leakage_matched_combined.csv")
        pairs = self.bundle.table("support/ti_leakage_matched/ti_leakage_matched_pairs.csv")
        for _, row in metrics.iterrows():
            group = pairs[
                pairs.family.eq(row.family)
                & pairs.model.eq(row.model)
                & pairs.target.eq(row.target)
                & pairs.test_set.eq(row.test_set)
            ]
            np.testing.assert_allclose(group.ae, (group.y_pred - group.y_true).abs(), atol=1e-10)
            precision = self.config["matched_metric_precision"][row.model]
            actual = group.y_true.to_numpy(dtype=np.float32 if precision != "float64" else float)
            predicted = group.y_pred.to_numpy(dtype=np.float32 if precision == "float32" else float)
            computed = float(np.abs(predicted - actual).mean())
            np.testing.assert_allclose(computed, row.mae, atol=1e-10, rtol=1e-10)
        self.emit(
            "Figure_S18",
            "Figure_S18_model_metrics.csv",
            metrics,
            "model MAEs verified against released matched sample predictions; imported GPT repeat summary",
        )

    def training_supplement(self, figure: str) -> None:
        base = self.bundle.table("support/training_size/selected_degradation_ratio_by_repeat.csv")
        gpt = self.bundle.table("support/training_size_gpt54/gpt54_degradation_ratio_by_repeat.csv")
        iqrs = self.reference("Figure_S15", "task_iqr.csv").task_id
        combined = pd.concat([base, gpt], ignore_index=True)
        combined = combined[combined.task_id.isin(iqrs)]
        summary = random_baseline_summary(combined, iterations=10000, seed=20260707)
        name = "Figure_S14a.csv" if figure == "Figure_S14" else "Figure_S15b.csv"
        self.emit(
            figure,
            name,
            summary,
            "baseline repeat-level MAEs; fresh 10000 resamples",
            keys=["task_id", "display_method", "training_fraction"],
        )
        for suffix in ["b", "c"] if figure == "Figure_S14" else ["a", "c"]:
            name = (
                f"Figure_S14{suffix}.csv" if figure == "Figure_S14" else f"Figure_S15{suffix}.csv"
            )
            data = self.reference(figure, name)
            data["degradation_ratio"] = data.ood_mae / data.random_cv_mae
            self.emit(
                figure, name, data, "repeat-level evaluation records; degradation ratios recomputed"
            )

    def __call__(self, figure: str, directory: Path) -> dict[str, str]:
        self.origins = {}
        if figure == "Figure_2":
            self.figure2()
        elif figure == "Figure_3":
            self.ranking()
        elif figure == "Figure_5" or figure in self.config["task_attribution"]:
            self.attribution(figure)
        elif figure == "Figure_6":
            self.calibration()
        elif figure == "Figure_7":
            self.training()
        elif figure == "Figure_S2":
            self.occupancy(figure)
        elif figure == "Figure_S3":
            self.taskwise()
        elif figure in ["Figure_S17", "Figure_S19"]:
            self.supplementary_derivation(figure, directory)
        elif figure in ["Figure_S11", "Figure_S12"]:
            self.proximity(figure)
        elif figure in ["Figure_S14", "Figure_S15", "Figure_S16"]:
            self.training_supplement(figure)
        elif figure == "Figure_S18":
            self.matched()
        return dict(self.origins)
