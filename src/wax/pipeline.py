"""High-level orchestration for explainable Wasserstein analyses."""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
import pandas as pd
import torch

from .attribution import DenseMemoryError, compute_attribution, estimate_dense_bytes
from .config import AttributionConfig, OTConfig, PreprocessConfig, UWaXConfig
from .ot import TransportResult, pairwise_cost, solve_transport, validate_coupling
from .preprocessing import PreparedInputs, prepare_inputs
from .result import WaxResult


class WaxPipeline:
    """Configurable one-pair analysis pipeline for WaX and U-WaX."""

    def __init__(
        self,
        *,
        preprocess: PreprocessConfig | None = None,
        ot: OTConfig | None = None,
        attribution: AttributionConfig | None = None,
        uwax: UWaXConfig | None = None,
        device: str = "auto",
    ) -> None:
        self.preprocess = preprocess or PreprocessConfig()
        self.ot = ot or OTConfig()
        self.attribution = attribution or AttributionConfig()
        self.uwax_config = uwax or UWaXConfig()
        if device == "auto":
            self.device = "cuda" if torch.cuda.is_available() else "cpu"
        else:
            try:
                torch.empty(0, device=device)
            except (RuntimeError, TypeError) as exc:
                raise ValueError(f"unavailable torch device {device!r}") from exc
            self.device = device

    def analyze(
        self,
        source_df: pd.DataFrame,
        target_df: pd.DataFrame,
        *,
        feature_cols: Sequence[str],
        source_weights=None,
        target_weights=None,
        coupling: np.ndarray | None = None,
    ) -> WaxResult:
        """Analyze one source/target pair using arbitrary numeric feature columns."""

        external_gamma: np.ndarray | None = None
        if coupling is not None:
            external_gamma, row_mass, column_mass = validate_coupling(coupling)
            if external_gamma.shape != (len(source_df), len(target_df)):
                raise ValueError("external coupling shape must match the input DataFrames before preprocessing")
            if source_weights is None:
                source_weights = row_mass
            if target_weights is None:
                target_weights = column_mass

        prepared = prepare_inputs(
            source_df,
            target_df,
            feature_cols=feature_cols,
            source_weights=source_weights,
            target_weights=target_weights,
            config=self.preprocess,
        )
        estimated = estimate_dense_bytes(
            prepared.source.shape[0],
            prepared.target.shape[0],
            prepared.source.shape[1],
            mode=self.attribution.mode,
        )
        if estimated > self.attribution.max_dense_bytes:
            raise DenseMemoryError(
                f"dense WaX working set is estimated at {estimated / 2**30:.2f} GiB, "
                f"above max_dense_bytes={self.attribution.max_dense_bytes / 2**30:.2f} GiB; "
                "reduce the sample count, raise max_dense_bytes, or use a future sparse workflow"
            )

        if external_gamma is None:
            transport = solve_transport(
                prepared.source,
                prepared.target,
                prepared.source_weights,
                prepared.target_weights,
                self.ot,
                device="cpu" if self.ot.solver == "exact" else self.device,
            )
        else:
            external_gamma, _, _ = validate_coupling(
                external_gamma,
                prepared.source_weights,
                prepared.target_weights,
            )
            cost_tensor = pairwise_cost(
                prepared.source,
                prepared.target,
                p=self.ot.p,
                q=self.ot.q,
                device=self.device,
            )
            cost_matrix = cost_tensor.detach().cpu().numpy()
            distance = float(np.sum(external_gamma * cost_matrix)) ** (1.0 / self.ot.p)
            transport = TransportResult(
                distance=distance,
                coupling=external_gamma,
                cost_matrix=cost_matrix,
                metadata={"solver": "external", "device": self.device},
            )

        attribution = compute_attribution(
            prepared.source,
            prepared.target,
            transport.coupling,
            p=self.ot.p,
            q=self.ot.q,
            config=self.attribution,
            device=self.device,
        )
        if not np.isclose(attribution.distance, transport.distance, rtol=1e-8, atol=1e-10):
            raise RuntimeError("transport and attribution distances disagree")
        return self._build_result(prepared, transport, attribution)

    def analyze_groups(
        self,
        df: pd.DataFrame,
        *,
        group_col: str,
        source_group,
        target_group,
        feature_cols: Sequence[str],
        weight_col: str | None = None,
        coupling: np.ndarray | None = None,
    ) -> WaxResult:
        """Analyze two equality-selected groups from one DataFrame."""

        if group_col not in df.columns:
            raise KeyError(f"group column {group_col!r} does not exist")
        if source_group == target_group:
            raise ValueError("source_group and target_group must be different")
        source_mask = df[group_col] == source_group
        target_mask = df[group_col] == target_group
        if not source_mask.any() or not target_mask.any():
            raise ValueError("source_group and target_group must both select at least one row")
        source_weights = df.loc[source_mask, weight_col].to_numpy(float) if weight_col else None
        target_weights = df.loc[target_mask, weight_col].to_numpy(float) if weight_col else None
        return self.analyze(
            df.loc[source_mask],
            df.loc[target_mask],
            feature_cols=feature_cols,
            source_weights=source_weights,
            target_weights=target_weights,
            coupling=coupling,
        )

    def analyze_group_pairs(
        self,
        groups,
        *,
        feature_cols: Sequence[str],
        source_weights=None,
        target_weights=None,
    ):
        """Analyze named ``(source_subset, target_subset)`` pairs.

        The returned mapping keeps group identity outside the mathematical
        result, allowing callers to merge groups without changing the set-level
        WaX calculation.
        """

        if not groups:
            raise ValueError("at least one group pair is required")
        results = {}
        for name, pair in groups.items():
            if not isinstance(pair, (tuple, list)) or len(pair) != 2:
                raise ValueError(f"group {name!r} must be a (source_subset, target_subset) pair")
            source, target = pair
            results[str(name)] = self.analyze(
                source,
                target,
                feature_cols=feature_cols,
                source_weights=source_weights,
                target_weights=target_weights,
            )
        return results

    def _build_result(self, prepared: PreparedInputs, transport, attribution) -> WaxResult:
        source_mean = np.average(prepared.raw_source, axis=0, weights=prepared.source_weights)
        target_mean = np.average(prepared.raw_target, axis=0, weights=prepared.target_weights)
        source_scaled = np.average(prepared.source, axis=0, weights=prepared.source_weights)
        target_scaled = np.average(prepared.target, axis=0, weights=prepared.target_weights)
        direction = pd.DataFrame(
            {
                "source_mean": source_mean,
                "target_mean": target_mean,
                "delta": target_mean - source_mean,
                "source_mean_scaled": source_scaled,
                "target_mean_scaled": target_scaled,
                "delta_scaled": target_scaled - source_scaled,
            },
            index=pd.Index(prepared.feature_names, name="feature"),
        )
        return WaxResult(
            distance=transport.distance,
            coupling=transport.coupling.copy(),
            pair_relevance=attribution.pair_relevance.copy(),
            feature_relevance=pd.Series(
                attribution.feature_relevance,
                index=prepared.feature_names,
                name="relevance",
            ),
            source_relevance=pd.Series(
                attribution.source_relevance,
                index=prepared.source_index,
                name="relevance",
            ),
            target_relevance=pd.Series(
                attribution.target_relevance,
                index=prepared.target_index,
                name="relevance",
            ),
            direction=direction,
            source_weights=prepared.source_weights.copy(),
            target_weights=prepared.target_weights.copy(),
            identical_distributions=attribution.identical_distributions,
            metadata={
                "ot": transport.metadata,
                "attribution": attribution.metadata,
                "preprocess": prepared.preprocess_metadata,
                "feature_names": list(prepared.feature_names),
            },
            scaler=prepared.scaler,
            _source_scaled=prepared.source.copy(),
            _target_scaled=prepared.target.copy(),
            _feature_names=prepared.feature_names,
            _ot_config=self.ot,
            _uwax_config=self.uwax_config,
        )
