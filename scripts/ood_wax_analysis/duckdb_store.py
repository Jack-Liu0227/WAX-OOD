from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable

import duckdb
import pandas as pd

from .predictions import (
    BERT_MODELS,
    TABPFN_MODELS,
    TRADITIONAL_MODELS,
    normalize_sample_id,
)
from .splits import SplitJob
from .task_scope import (
    base_strategy,
    job_task_id,
    normalized_subset,
    strategy_family,
    task_display_name,
)


SCHEMA_VERSION = 3


_SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS analysis_runs (
    analysis_id VARCHAR PRIMARY KEY,
    schema_version INTEGER NOT NULL,
    p DOUBLE NOT NULL,
    q DOUBLE NOT NULL,
    alpha DOUBLE NOT NULL,
    beta DOUBLE NOT NULL,
    solver VARCHAR NOT NULL,
    reg DOUBLE,
    attribution_mode VARCHAR NOT NULL,
    fit_scope VARCHAR NOT NULL,
    scaler VARCHAR NOT NULL,
    missing_policy VARCHAR NOT NULL,
    variance_floor_abs DOUBLE NOT NULL,
    variance_floor_rel DOUBLE NOT NULL,
    max_dense_bytes BIGINT NOT NULL,
    max_iter BIGINT NOT NULL,
    bootstrap INTEGER NOT NULL,
    min_inference_n INTEGER NOT NULL,
    random_state INTEGER NOT NULL,
    config_json VARCHAR NOT NULL,
    task_scope_json VARCHAR NOT NULL,
    status VARCHAR NOT NULL,
    created_at TIMESTAMP NOT NULL,
    updated_at TIMESTAMP NOT NULL
);

CREATE TABLE IF NOT EXISTS tasks (
    task_id VARCHAR PRIMARY KEY,
    alloy VARCHAR NOT NULL,
    dataset VARCHAR NOT NULL,
    target VARCHAR NOT NULL,
    display_name VARCHAR NOT NULL
);

CREATE TABLE IF NOT EXISTS splits (
    split_id VARCHAR PRIMARY KEY,
    task_id VARCHAR NOT NULL,
    ood_mode VARCHAR NOT NULL,
    strategy VARCHAR NOT NULL,
    base_strategy VARCHAR NOT NULL,
    strategy_family VARCHAR NOT NULL,
    fold_label VARCHAR NOT NULL,
    fold_index INTEGER,
    train_n INTEGER NOT NULL,
    test_n INTEGER NOT NULL,
    feature_count INTEGER NOT NULL,
    manifest_path VARCHAR NOT NULL,
    train_path VARCHAR NOT NULL,
    test_path VARCHAR NOT NULL,
    source_identity_json VARCHAR NOT NULL
);

CREATE TABLE IF NOT EXISTS models (
    model_id VARCHAR PRIMARY KEY,
    display_name VARCHAR NOT NULL,
    model_family VARCHAR NOT NULL
);

CREATE TABLE IF NOT EXISTS features (
    split_id VARCHAR NOT NULL,
    feature_name VARCHAR NOT NULL,
    role VARCHAR NOT NULL,
    feature_order INTEGER NOT NULL,
    PRIMARY KEY (split_id, feature_name)
);

CREATE TABLE IF NOT EXISTS samples (
    split_id VARCHAR NOT NULL,
    sample_id VARCHAR NOT NULL,
    test_subset VARCHAR NOT NULL,
    y_true DOUBLE,
    PRIMARY KEY (split_id, sample_id)
);

CREATE TABLE IF NOT EXISTS sample_wax (
    analysis_id VARCHAR NOT NULL,
    split_id VARCHAR NOT NULL,
    sample_id VARCHAR NOT NULL,
    wax_distance DOUBLE NOT NULL,
    sample_wax_relevance DOUBLE NOT NULL,
    sample_wax_share DOUBLE NOT NULL,
    sample_wax_intensity DOUBLE NOT NULL,
    composition_wax_relevance DOUBLE NOT NULL,
    process_wax_relevance DOUBLE NOT NULL,
    PRIMARY KEY (analysis_id, split_id, sample_id)
);

CREATE TABLE IF NOT EXISTS sample_support (
    analysis_id VARCHAR NOT NULL,
    split_id VARCHAR NOT NULL,
    sample_id VARCHAR NOT NULL,
    knn_distance_k1 DOUBLE,
    knn_effective_k1 INTEGER NOT NULL,
    knn_distance_k5 DOUBLE,
    knn_effective_k5 INTEGER NOT NULL,
    knn_distance_k10 DOUBLE,
    knn_effective_k10 INTEGER NOT NULL,
    target_extremity DOUBLE,
    target_train_mean DOUBLE,
    target_train_sd DOUBLE,
    PRIMARY KEY (analysis_id, split_id, sample_id)
);

CREATE TABLE IF NOT EXISTS global_feature_wax (
    analysis_id VARCHAR NOT NULL,
    split_id VARCHAR NOT NULL,
    feature_name VARCHAR NOT NULL,
    global_feature_wax_relevance DOUBLE NOT NULL,
    PRIMARY KEY (analysis_id, split_id, feature_name)
);

CREATE TABLE IF NOT EXISTS sample_feature_wax (
    analysis_id VARCHAR NOT NULL,
    split_id VARCHAR NOT NULL,
    sample_id VARCHAR NOT NULL,
    feature_name VARCHAR NOT NULL,
    raw_value DOUBLE,
    scaled_value DOUBLE,
    matched_scaled_value DOUBLE,
    signed_deviation DOUBLE,
    absolute_deviation DOUBLE,
    feature_wax_relevance DOUBLE NOT NULL,
    PRIMARY KEY (analysis_id, split_id, sample_id, feature_name)
);

CREATE TABLE IF NOT EXISTS feature_preprocessing (
    analysis_id VARCHAR NOT NULL,
    split_id VARCHAR NOT NULL,
    feature_name VARCHAR NOT NULL,
    role VARCHAR NOT NULL,
    active BOOLEAN NOT NULL,
    exclusion_reason VARCHAR,
    training_mean DOUBLE,
    training_std DOUBLE,
    fit_mean DOUBLE,
    fit_std DOUBLE,
    variance_floor DOUBLE NOT NULL,
    PRIMARY KEY (analysis_id, split_id, feature_name)
);

CREATE TABLE IF NOT EXISTS model_predictions (
    analysis_id VARCHAR NOT NULL,
    split_id VARCHAR NOT NULL,
    model_id VARCHAR NOT NULL,
    sample_id VARCHAR NOT NULL,
    y_pred DOUBLE,
    absolute_error DOUBLE,
    relative_error DOUBLE,
    zero_true_target BOOLEAN NOT NULL,
    prediction_path VARCHAR NOT NULL,
    PRIMARY KEY (analysis_id, split_id, model_id, sample_id)
);

CREATE TABLE IF NOT EXISTS correlations (
    analysis_id VARCHAR NOT NULL,
    split_id VARCHAR NOT NULL,
    model_id VARCHAR NOT NULL,
    scope VARCHAR NOT NULL,
    relation VARCHAR NOT NULL,
    feature VARCHAR NOT NULL,
    role VARCHAR NOT NULL,
    x VARCHAR NOT NULL,
    y VARCHAR NOT NULL,
    control VARCHAR NOT NULL DEFAULT '',
    n INTEGER,
    spearman_r DOUBLE,
    spearman_p DOUBLE,
    pearson_r DOUBLE,
    pearson_p DOUBLE,
    spearman_q DOUBLE,
    pearson_q DOUBLE
);

CREATE TABLE IF NOT EXISTS mediation (
    analysis_id VARCHAR NOT NULL,
    split_id VARCHAR NOT NULL,
    model_id VARCHAR NOT NULL,
    scope VARCHAR NOT NULL,
    feature VARCHAR NOT NULL,
    role VARCHAR NOT NULL,
    n INTEGER,
    status VARCHAR NOT NULL,
    a DOUBLE,
    b DOUBLE,
    total_effect DOUBLE,
    direct_effect DOUBLE,
    indirect_effect DOUBLE,
    indirect_ci_low DOUBLE,
    indirect_ci_high DOUBLE,
    indirect_p DOUBLE,
    bootstrap_valid INTEGER,
    indirect_q DOUBLE
);

CREATE TABLE IF NOT EXISTS coverage (
    analysis_id VARCHAR NOT NULL,
    split_id VARCHAR NOT NULL,
    job_key VARCHAR NOT NULL,
    model_id VARCHAR NOT NULL,
    ood_mode VARCHAR NOT NULL,
    status VARCHAR NOT NULL,
    prediction_path VARCHAR NOT NULL,
    message VARCHAR NOT NULL,
    updated_at TIMESTAMP NOT NULL,
    PRIMARY KEY (analysis_id, split_id, model_id)
);
"""


_VIEWS_SQL = """
CREATE OR REPLACE VIEW v_samples AS
SELECT
    ar.analysis_id,
    ar.p,
    ar.q,
    ar.alpha,
    ar.beta,
    ar.attribution_mode,
    ar.fit_scope,
    ar.scaler,
    ar.missing_policy,
    ar.variance_floor_abs,
    ar.variance_floor_rel,
    sp.split_id,
    sp.task_id,
    t.display_name AS task_name,
    t.alloy,
    t.dataset,
    t.target,
    sp.ood_mode,
    sp.strategy,
    sp.base_strategy,
    sp.strategy_family,
    sp.fold_label,
    sp.fold_index,
    mp.model_id,
    m.display_name AS model_name,
    m.model_family,
    s.sample_id,
    s.test_subset,
    s.y_true,
    mp.y_pred,
    mp.absolute_error,
    mp.relative_error,
    mp.relative_error * 100.0 AS relative_error_pct,
    mp.zero_true_target,
    sw.wax_distance,
    sw.sample_wax_relevance,
    sw.sample_wax_share,
    sw.sample_wax_intensity,
    sw.composition_wax_relevance,
    sw.process_wax_relevance,
    ss.knn_distance_k1,
    ss.knn_distance_k5,
    ss.knn_distance_k10,
    ss.target_extremity,
    mp.prediction_path
FROM model_predictions AS mp
JOIN analysis_runs AS ar USING (analysis_id)
JOIN splits AS sp USING (split_id)
JOIN tasks AS t USING (task_id)
JOIN models AS m USING (model_id)
JOIN samples AS s USING (split_id, sample_id)
JOIN sample_wax AS sw USING (analysis_id, split_id, sample_id)
LEFT JOIN sample_support AS ss USING (analysis_id, split_id, sample_id);

CREATE OR REPLACE VIEW v_sample_features AS
SELECT
    vs.*,
    sf.feature_name,
    f.role,
    f.feature_order,
    sf.raw_value,
    sf.scaled_value,
    sf.matched_scaled_value,
    sf.signed_deviation,
    sf.absolute_deviation,
    sf.feature_wax_relevance,
    gf.global_feature_wax_relevance,
    CASE
        WHEN vs.sample_wax_relevance > 0
        THEN sf.feature_wax_relevance / vs.sample_wax_relevance
        ELSE NULL
    END AS sample_feature_share
FROM v_samples AS vs
JOIN sample_feature_wax AS sf USING (analysis_id, split_id, sample_id)
JOIN features AS f USING (split_id, feature_name)
JOIN global_feature_wax AS gf USING (analysis_id, split_id, feature_name);

CREATE OR REPLACE VIEW v_feature_effects AS
SELECT
    c.analysis_id,
    ar.p,
    ar.q,
    ar.alpha,
    ar.beta,
    c.split_id,
    sp.task_id,
    t.display_name AS task_name,
    t.alloy,
    t.dataset,
    t.target,
    sp.ood_mode,
    sp.strategy,
    sp.base_strategy,
    sp.strategy_family,
    sp.fold_label,
    c.model_id,
    m.display_name AS model_name,
    m.model_family,
    c.scope,
    c.relation,
    c.feature,
    c.role,
    c.x,
    c.y,
    c.control,
    c.n,
    c.spearman_r,
    c.spearman_p,
    c.spearman_q,
    c.pearson_r,
    c.pearson_p,
    c.pearson_q
FROM correlations AS c
JOIN analysis_runs AS ar USING (analysis_id)
JOIN splits AS sp USING (split_id)
JOIN tasks AS t USING (task_id)
JOIN models AS m USING (model_id);

CREATE OR REPLACE VIEW v_mediation AS
SELECT
    md.analysis_id,
    ar.p,
    ar.q,
    ar.alpha,
    ar.beta,
    md.split_id,
    sp.task_id,
    t.display_name AS task_name,
    t.alloy,
    t.dataset,
    t.target,
    sp.ood_mode,
    sp.strategy,
    sp.base_strategy,
    sp.strategy_family,
    sp.fold_label,
    md.model_id,
    m.display_name AS model_name,
    m.model_family,
    md.scope,
    md.feature,
    md.role,
    md.n,
    md.status,
    md.a,
    md.b,
    md.total_effect,
    md.direct_effect,
    md.indirect_effect,
    md.indirect_ci_low,
    md.indirect_ci_high,
    md.indirect_p,
    md.indirect_q,
    md.bootstrap_valid
FROM mediation AS md
JOIN analysis_runs AS ar USING (analysis_id)
JOIN splits AS sp USING (split_id)
JOIN tasks AS t USING (task_id)
JOIN models AS m USING (model_id);

CREATE OR REPLACE VIEW v_coverage AS
SELECT
    c.analysis_id,
    sp.task_id,
    t.display_name AS task_name,
    t.alloy,
    t.dataset,
    t.target,
    c.split_id,
    c.job_key,
    c.ood_mode,
    sp.strategy,
    sp.base_strategy,
    sp.strategy_family,
    sp.fold_label,
    c.model_id,
    m.display_name AS model_name,
    m.model_family,
    c.status,
    c.prediction_path,
    c.message,
    c.updated_at
FROM coverage AS c
JOIN splits AS sp USING (split_id)
JOIN tasks AS t USING (task_id)
JOIN models AS m USING (model_id);

CREATE OR REPLACE VIEW v_subset_summary AS
WITH scoped AS (
    SELECT v.*, v.test_subset AS scope
    FROM v_samples AS v
    WHERE v.test_subset <> 'combined'
    UNION ALL
    SELECT v.*, 'combined' AS scope
    FROM v_samples AS v
),
summary AS (
    SELECT
        analysis_id,
        split_id,
        task_id,
        task_name,
        alloy,
        dataset,
        target,
        ood_mode,
        strategy,
        base_strategy,
        strategy_family,
        fold_label,
        model_id,
        model_name,
        model_family,
        scope,
        COUNT(*) AS sample_count,
        MAX(wax_distance) AS wax_distance,
        SUM(sample_wax_relevance) AS subset_wax_relevance,
        CASE
            WHEN MAX(wax_distance) > 0
            THEN SUM(sample_wax_relevance) / MAX(wax_distance)
            ELSE 0
        END AS subset_wax_share,
        MEDIAN(relative_error) AS median_relative_error,
        QUANTILE_CONT(relative_error, 0.25) AS relative_error_q25,
        QUANTILE_CONT(relative_error, 0.75) AS relative_error_q75,
        AVG(relative_error) AS mean_relative_error
    FROM scoped
    GROUP BY ALL
),
sample_correlations AS (
    SELECT analysis_id, split_id, model_id, scope, spearman_r, spearman_q, pearson_r, pearson_q
    FROM correlations
    WHERE relation = 'sample_wax_to_error' AND feature = '__all__'
),
feature_counts AS (
    SELECT analysis_id, split_id, model_id, scope,
           SUM(CASE WHEN spearman_q < 0.05 THEN 1 ELSE 0 END) AS significant_feature_count
    FROM correlations
    WHERE relation = 'feature_wax_to_error'
    GROUP BY ALL
),
mediation_counts AS (
    SELECT analysis_id, split_id, model_id, scope,
           SUM(CASE WHEN status = 'ok' AND indirect_q < 0.05 THEN 1 ELSE 0 END)
               AS significant_mediation_count
    FROM mediation
    GROUP BY ALL
)
SELECT
    s.*,
    c.spearman_r AS sample_wax_spearman_r,
    c.spearman_q AS sample_wax_spearman_q,
    c.pearson_r AS sample_wax_pearson_r,
    c.pearson_q AS sample_wax_pearson_q,
    COALESCE(f.significant_feature_count, 0) AS significant_feature_count,
    COALESCE(md.significant_mediation_count, 0) AS significant_mediation_count
FROM summary AS s
LEFT JOIN sample_correlations AS c USING (analysis_id, split_id, model_id, scope)
LEFT JOIN feature_counts AS f USING (analysis_id, split_id, model_id, scope)
LEFT JOIN mediation_counts AS md USING (analysis_id, split_id, model_id, scope);

CREATE OR REPLACE VIEW v_task_overview AS
SELECT
    cv.*,
    ss.sample_count,
    ss.wax_distance,
    ss.subset_wax_relevance,
    ss.subset_wax_share,
    ss.median_relative_error,
    ss.relative_error_q25,
    ss.relative_error_q75,
    ss.mean_relative_error,
    ss.sample_wax_spearman_r,
    ss.sample_wax_spearman_q,
    ss.significant_feature_count,
    ss.significant_mediation_count
FROM v_coverage AS cv
LEFT JOIN v_subset_summary AS ss
  ON ss.analysis_id = cv.analysis_id
 AND ss.split_id = cv.split_id
 AND ss.model_id = cv.model_id
 AND ss.scope = 'combined';
"""


_ANALYSIS_TABLES = (
    "correlations",
    "mediation",
    "model_predictions",
    "global_feature_wax",
    "feature_preprocessing",
    "sample_feature_wax",
    "sample_support",
    "sample_wax",
    "coverage",
)

_APPEND_ONLY_INSERT_TABLES = {"correlations", "mediation"}


def utc_now() -> datetime:
    return datetime.now(timezone.utc).replace(tzinfo=None)


def model_metadata(model: str) -> tuple[str, str]:
    labels = {
        "fewshot_gpt54": "GPT-5.4",
        "llmprop": "LLM-Prop",
        "matscibert": "MatSciBERT",
        "scibert": "SciBERT",
        "steelbert": "SteelBERT",
        "sklearn_rf": "RF",
        "tabpfn25p_numeric": "TabPFN-2.5-Plus-Numeric",
        "tabpfn25p_text": "TabPFN-2.5-Plus-Text",
    }
    if model in TRADITIONAL_MODELS:
        family = "Traditional"
    elif model in BERT_MODELS:
        family = "BERT"
    elif model in TABPFN_MODELS:
        family = "TabPFN"
    elif model == "llmprop":
        family = "LLMProp"
    else:
        family = "LLM"
    return labels.get(model, model.replace("_", " ").title()), family


class DuckDBStore:
    def __init__(self, path: str | Path) -> None:
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.connection = duckdb.connect(str(self.path))
        self.connection.execute(_SCHEMA_SQL)
        self._migrate_schema()
        self.connection.execute(_VIEWS_SQL)

    def _migrate_schema(self) -> None:
        """Add backward-compatible method and local-support columns."""

        existing = {
            str(row[0]) for row in self.connection.execute("DESCRIBE analysis_runs").fetchall()
        }
        migrations = {
            "attribution_mode": "VARCHAR DEFAULT 'gradient'",
            "fit_scope": "VARCHAR DEFAULT 'joint'",
            "scaler": "VARCHAR DEFAULT 'standard'",
            "missing_policy": "VARCHAR DEFAULT 'median'",
            "variance_floor_abs": "DOUBLE DEFAULT 0.0",
            "variance_floor_rel": "DOUBLE DEFAULT 0.0",
            "max_dense_bytes": f"BIGINT DEFAULT {1 << 30}",
            "max_iter": "BIGINT DEFAULT 10000",
        }
        for column, definition in migrations.items():
            if column not in existing:
                self.connection.execute(
                    f'ALTER TABLE analysis_runs ADD COLUMN "{column}" {definition}'
                )
        correlation_columns = {
            str(row[0]) for row in self.connection.execute("DESCRIBE correlations").fetchall()
        }
        if "control" not in correlation_columns:
            self.connection.execute(
                "ALTER TABLE correlations ADD COLUMN control VARCHAR DEFAULT ''"
            )

    def close(self) -> None:
        self.connection.close()

    def __enter__(self) -> "DuckDBStore":
        return self

    def __exit__(self, *_: object) -> None:
        self.close()

    def _upsert(self, table: str, frame: pd.DataFrame, columns: Iterable[str]) -> None:
        ordered = list(columns)
        if frame.empty:
            return
        prepared = frame.reindex(columns=ordered)
        self.connection.register("_incoming_frame", prepared)
        names = ", ".join(f'"{column}"' for column in ordered)
        insert = "INSERT INTO" if table in _APPEND_ONLY_INSERT_TABLES else "INSERT OR REPLACE INTO"
        try:
            self.connection.execute(
                f'{insert} "{table}" ({names}) SELECT {names} FROM _incoming_frame'
            )
        finally:
            self.connection.unregister("_incoming_frame")

    def prepare_analysis(
        self,
        *,
        analysis_id: str,
        settings: dict[str, Any],
        effective_alpha: float,
        effective_beta: float,
        bootstrap: int,
        min_inference_n: int,
        random_state: int,
        task_scope: dict[str, list[str]],
        replace: bool,
        dry_run: bool,
    ) -> None:
        config = {
            "settings": settings,
            "effective_alpha": effective_alpha,
            "effective_beta": effective_beta,
            "bootstrap": bootstrap,
            "min_inference_n": min_inference_n,
            "random_state": random_state,
        }
        config_json = json.dumps(config, sort_keys=True, separators=(",", ":"))
        scope_json = json.dumps(task_scope, sort_keys=True, separators=(",", ":"))
        existing = self.connection.execute(
            "SELECT config_json, task_scope_json FROM analysis_runs WHERE analysis_id = ?",
            [analysis_id],
        ).fetchone()
        if existing and (existing[0] != config_json or existing[1] != scope_json):
            if not replace:
                raise ValueError(
                    f"analysis_id {analysis_id!r} already exists with different parameters or task scope"
                )
        if replace and existing:
            self.connection.execute("BEGIN")
            try:
                for table in _ANALYSIS_TABLES:
                    self.connection.execute(
                        f"DELETE FROM {table} WHERE analysis_id = ?", [analysis_id]
                    )
                self.connection.execute(
                    "DELETE FROM analysis_runs WHERE analysis_id = ?", [analysis_id]
                )
                self.connection.execute("COMMIT")
            except Exception:
                self.connection.execute("ROLLBACK")
                raise
        now = utc_now()
        row = pd.DataFrame(
            [
                {
                    "analysis_id": analysis_id,
                    "schema_version": SCHEMA_VERSION,
                    "p": settings["p"],
                    "q": settings["q"],
                    "alpha": effective_alpha,
                    "beta": effective_beta,
                    "solver": settings["solver"],
                    "reg": settings.get("reg"),
                    "attribution_mode": settings["attribution_mode"],
                    "fit_scope": settings["fit_scope"],
                    "scaler": settings["scaler"],
                    "missing_policy": settings["missing"],
                    "variance_floor_abs": settings["variance_floor_abs"],
                    "variance_floor_rel": settings["variance_floor_rel"],
                    "max_dense_bytes": settings["max_dense_bytes"],
                    "max_iter": settings["max_iter"],
                    "bootstrap": bootstrap,
                    "min_inference_n": min_inference_n,
                    "random_state": random_state,
                    "config_json": config_json,
                    "task_scope_json": scope_json,
                    "status": "dry_run" if dry_run else "running",
                    "created_at": now,
                    "updated_at": now,
                }
            ]
        )
        if existing and not replace:
            created_at = self.connection.execute(
                "SELECT created_at FROM analysis_runs WHERE analysis_id = ?", [analysis_id]
            ).fetchone()[0]
            row.loc[0, "created_at"] = created_at
        self._upsert("analysis_runs", row, row.columns)

    def finalize_analysis(self, analysis_id: str, status: str) -> None:
        self.connection.execute(
            "UPDATE analysis_runs SET status = ?, updated_at = ? WHERE analysis_id = ?",
            [status, utc_now(), analysis_id],
        )

    def upsert_model(self, model: str) -> None:
        display, family = model_metadata(model)
        frame = pd.DataFrame([{"model_id": model, "display_name": display, "model_family": family}])
        self._upsert("models", frame, frame.columns)

    def upsert_split(self, job: SplitJob, train: pd.DataFrame, test: pd.DataFrame) -> None:
        task_id = job_task_id(job)
        task = pd.DataFrame(
            [
                {
                    "task_id": task_id,
                    "alloy": job.alloy,
                    "dataset": job.dataset,
                    "target": job.target,
                    "display_name": task_display_name(job),
                }
            ]
        )
        self._upsert("tasks", task, task.columns)
        identity = json.dumps(
            {"train": job.train_identity, "test": job.test_identity},
            sort_keys=True,
            separators=(",", ":"),
        )
        split = pd.DataFrame(
            [
                {
                    "split_id": job.key,
                    "task_id": task_id,
                    "ood_mode": job.mode,
                    "strategy": job.strategy,
                    "base_strategy": base_strategy(job.strategy),
                    "strategy_family": strategy_family(job.strategy),
                    "fold_label": "single" if job.fold_index is None else f"fold_{job.fold_index}",
                    "fold_index": job.fold_index,
                    "train_n": len(train),
                    "test_n": len(test),
                    "feature_count": len(job.feature_columns),
                    "manifest_path": str(job.manifest_path),
                    "train_path": str(job.train_path),
                    "test_path": str(job.test_path),
                    "source_identity_json": identity,
                }
            ]
        )
        self._upsert("splits", split, split.columns)
        features = pd.DataFrame(
            [
                {
                    "split_id": job.key,
                    "feature_name": feature,
                    "role": job.feature_roles[feature],
                    "feature_order": index,
                }
                for index, feature in enumerate(job.feature_columns)
            ]
        )
        self._upsert("features", features, features.columns)
        ids = test["ID"].map(normalize_sample_id)
        samples = pd.DataFrame(
            {
                "split_id": job.key,
                "sample_id": ids,
                "test_subset": [
                    normalized_subset(job.test_subsets.get(sample_id, "combined"))
                    for sample_id in ids
                ],
                "y_true": pd.to_numeric(test[job.target], errors="coerce"),
            }
        )
        self._upsert("samples", samples, samples.columns)

    def has_wax(self, analysis_id: str, split_id: str) -> bool:
        wax_count, support_count = self.connection.execute(
            """
            SELECT
                (SELECT COUNT(*) FROM sample_wax WHERE analysis_id = ? AND split_id = ?),
                (SELECT COUNT(*) FROM sample_support WHERE analysis_id = ? AND split_id = ?)
            """,
            [analysis_id, split_id, analysis_id, split_id],
        ).fetchone()
        return bool(wax_count and wax_count == support_count)

    def write_wax(
        self,
        analysis_id: str,
        split_id: str,
        samples: pd.DataFrame,
        feature_table: pd.DataFrame,
        preprocessing: pd.DataFrame | None = None,
    ) -> None:
        sample_rows = samples.assign(analysis_id=analysis_id, split_id=split_id).rename(
            columns={"sample_id": "sample_id"}
        )
        sample_columns = [
            "analysis_id",
            "split_id",
            "sample_id",
            "wax_distance",
            "sample_wax_relevance",
            "sample_wax_share",
            "sample_wax_intensity",
            "composition_wax_relevance",
            "process_wax_relevance",
        ]
        self._upsert("sample_wax", sample_rows, sample_columns)
        support_columns = [
            "analysis_id",
            "split_id",
            "sample_id",
            "knn_distance_k1",
            "knn_effective_k1",
            "knn_distance_k5",
            "knn_effective_k5",
            "knn_distance_k10",
            "knn_effective_k10",
            "target_extremity",
            "target_train_mean",
            "target_train_sd",
        ]
        self._upsert("sample_support", sample_rows, support_columns)
        global_rows = (
            feature_table[["feature", "global_feature_wax_relevance"]]
            .drop_duplicates()
            .rename(columns={"feature": "feature_name"})
            .assign(analysis_id=analysis_id, split_id=split_id)
        )
        self._upsert(
            "global_feature_wax",
            global_rows,
            ["analysis_id", "split_id", "feature_name", "global_feature_wax_relevance"],
        )
        feature_rows = feature_table.rename(columns={"feature": "feature_name"}).assign(
            analysis_id=analysis_id, split_id=split_id
        )
        self._upsert(
            "sample_feature_wax",
            feature_rows,
            [
                "analysis_id",
                "split_id",
                "sample_id",
                "feature_name",
                "raw_value",
                "scaled_value",
                "matched_scaled_value",
                "signed_deviation",
                "absolute_deviation",
                "feature_wax_relevance",
            ],
        )
        if preprocessing is not None:
            preprocessing_rows = preprocessing.assign(
                analysis_id=analysis_id, split_id=split_id
            ).rename(columns={"feature": "feature_name"})
            self._upsert(
                "feature_preprocessing",
                preprocessing_rows,
                [
                    "analysis_id",
                    "split_id",
                    "feature_name",
                    "role",
                    "active",
                    "exclusion_reason",
                    "training_mean",
                    "training_std",
                    "fit_mean",
                    "fit_std",
                    "variance_floor",
                ],
            )

    def load_wax_tables(self, analysis_id: str, split_id: str) -> tuple[pd.DataFrame, pd.DataFrame]:
        samples = self.connection.execute(
            """
            SELECT w.sample_id, s.test_subset, w.wax_distance, w.sample_wax_relevance,
                   w.sample_wax_share, w.sample_wax_intensity,
                   w.composition_wax_relevance, w.process_wax_relevance,
                   ss.knn_distance_k1, ss.knn_effective_k1,
                   ss.knn_distance_k5, ss.knn_effective_k5,
                   ss.knn_distance_k10, ss.knn_effective_k10,
                   ss.target_extremity, ss.target_train_mean, ss.target_train_sd
            FROM sample_wax AS w
            JOIN samples AS s USING (split_id, sample_id)
            LEFT JOIN sample_support AS ss USING (analysis_id, split_id, sample_id)
            WHERE w.analysis_id = ? AND w.split_id = ?
            ORDER BY w.sample_id
            """,
            [analysis_id, split_id],
        ).fetchdf()
        features = self.connection.execute(
            """
            SELECT sf.sample_id, sf.feature_name AS feature, f.role, sf.raw_value,
                   sf.scaled_value, sf.matched_scaled_value, sf.signed_deviation,
                   sf.absolute_deviation, sf.feature_wax_relevance,
                   gf.global_feature_wax_relevance
            FROM sample_feature_wax AS sf
            JOIN features AS f USING (split_id, feature_name)
            JOIN global_feature_wax AS gf
              ON gf.analysis_id = sf.analysis_id AND gf.split_id = sf.split_id
             AND gf.feature_name = sf.feature_name
            WHERE sf.analysis_id = ? AND sf.split_id = ?
            ORDER BY sf.sample_id, f.feature_order
            """,
            [analysis_id, split_id],
        ).fetchdf()
        return samples, features

    def coverage_status(self, analysis_id: str, split_id: str, model: str) -> str | None:
        row = self.connection.execute(
            "SELECT status FROM coverage WHERE analysis_id = ? AND split_id = ? AND model_id = ?",
            [analysis_id, split_id, model],
        ).fetchone()
        return None if row is None else str(row[0])

    def write_coverage(
        self,
        *,
        analysis_id: str,
        job: SplitJob,
        model: str,
        status: str,
        prediction_path: str = "",
        message: str = "",
    ) -> None:
        self.upsert_model(model)
        frame = pd.DataFrame(
            [
                {
                    "analysis_id": analysis_id,
                    "split_id": job.key,
                    "job_key": job.key,
                    "model_id": model,
                    "ood_mode": job.mode,
                    "status": status,
                    "prediction_path": prediction_path,
                    "message": message,
                    "updated_at": utc_now(),
                }
            ]
        )
        self._upsert("coverage", frame, frame.columns)

    def write_model_analysis(
        self,
        *,
        analysis_id: str,
        job: SplitJob,
        model: str,
        prediction_path: str,
        samples: pd.DataFrame,
        correlations: pd.DataFrame,
        mediation: pd.DataFrame,
    ) -> None:
        self.upsert_model(model)
        prediction_rows = samples.assign(
            analysis_id=analysis_id,
            split_id=job.key,
            model_id=model,
            prediction_path=prediction_path,
            absolute_error=(samples["y_pred"] - samples["y_true"]).abs(),
            zero_true_target=samples["y_true"].eq(0.0),
        )
        self._upsert(
            "model_predictions",
            prediction_rows,
            [
                "analysis_id",
                "split_id",
                "model_id",
                "sample_id",
                "y_pred",
                "absolute_error",
                "relative_error",
                "zero_true_target",
                "prediction_path",
            ],
        )
        self.connection.execute(
            "DELETE FROM correlations WHERE analysis_id = ? AND split_id = ? AND model_id = ?",
            [analysis_id, job.key, model],
        )
        correlation_rows = correlations.copy()
        if not correlation_rows.empty:
            correlation_rows["scope"] = correlation_rows["scope"].map(normalized_subset)
            correlation_rows = correlation_rows.assign(
                analysis_id=analysis_id, split_id=job.key, model_id=model
            )
            self._upsert(
                "correlations",
                correlation_rows,
                [
                    "analysis_id",
                    "split_id",
                    "model_id",
                    "scope",
                    "relation",
                    "feature",
                    "role",
                    "x",
                    "y",
                    "control",
                    "n",
                    "spearman_r",
                    "spearman_p",
                    "pearson_r",
                    "pearson_p",
                    "spearman_q",
                    "pearson_q",
                ],
            )
        self.connection.execute(
            "DELETE FROM mediation WHERE analysis_id = ? AND split_id = ? AND model_id = ?",
            [analysis_id, job.key, model],
        )
        mediation_rows = mediation.copy()
        if not mediation_rows.empty:
            mediation_rows["scope"] = mediation_rows["scope"].map(normalized_subset)
            mediation_rows = mediation_rows.assign(
                analysis_id=analysis_id, split_id=job.key, model_id=model
            )
            self._upsert(
                "mediation",
                mediation_rows,
                [
                    "analysis_id",
                    "split_id",
                    "model_id",
                    "scope",
                    "feature",
                    "role",
                    "n",
                    "status",
                    "a",
                    "b",
                    "total_effect",
                    "direct_effect",
                    "indirect_effect",
                    "indirect_ci_low",
                    "indirect_ci_high",
                    "indirect_p",
                    "bootstrap_valid",
                    "indirect_q",
                ],
            )
        self.write_coverage(
            analysis_id=analysis_id,
            job=job,
            model=model,
            status="analyzed",
            prediction_path=prediction_path,
        )

    def table_count(self, table: str, *, analysis_id: str | None = None) -> int:
        if analysis_id is None:
            return int(self.connection.execute(f"SELECT COUNT(*) FROM {table}").fetchone()[0])
        return int(
            self.connection.execute(
                f"SELECT COUNT(*) FROM {table} WHERE analysis_id = ?", [analysis_id]
            ).fetchone()[0]
        )
