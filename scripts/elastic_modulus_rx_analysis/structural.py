"""Dataset-agnostic structural descriptors and high-tail effect summaries."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import numpy as np
import pandas as pd


DEFAULT_STRUCTURAL_METRICS: tuple[str, ...] = (
    "density_g_cm3",
    "volume_per_atom_a3",
    "packing_fraction",
    "mean_coordination",
    "sd_coordination",
)


def _site_radius(site: Any) -> float:
    weighted_radius = 0.0
    occupancy_sum = 0.0
    missing: list[str] = []
    for species, occupancy in site.species.items():
        element = getattr(species, "element", species)
        radius = getattr(element, "atomic_radius", None)
        if radius is None:
            radius = getattr(element, "atomic_radius_calculated", None)
        if radius is None or not np.isfinite(float(radius)) or float(radius) <= 0:
            missing.append(str(element))
            continue
        weighted_radius += float(occupancy) * float(radius)
        occupancy_sum += float(occupancy)
    if missing or occupancy_sum <= 0:
        raise ValueError(f"atomic radius unavailable for species {sorted(set(missing))}")
    return weighted_radius / occupancy_sum


def _packing_fraction(structure: Any) -> float:
    sphere_volume = sum((4.0 / 3.0) * np.pi * _site_radius(site) ** 3 for site in structure)
    volume = float(structure.volume)
    if not np.isfinite(volume) or volume <= 0:
        raise ValueError("structure volume must be finite and positive")
    value = float(sphere_volume / volume)
    if not np.isfinite(value) or value < 0:
        raise ValueError("packing fraction is not finite and non-negative")
    return value


def compute_structural_descriptors(
    structures: Sequence[Any],
    *,
    sample_ids: Sequence[object] | None = None,
    compute_packing_fraction: bool = True,
    compute_crystalnn: bool = True,
) -> pd.DataFrame:
    """Compute one descriptor/status row per Pymatgen Structure.

    Optional descriptor failures produce ``status='partial'`` and a metric-scoped
    message in ``error``. A failure of density, volume, or sample validation produces
    ``status='error'``; no failed calculation is silently discarded.
    """

    try:
        from pymatgen.analysis.local_env import CrystalNN
        from pymatgen.core import Structure
    except ImportError as exc:  # pragma: no cover - optional dependency path
        raise ImportError("pymatgen is required for structural descriptors") from exc

    values = list(structures)
    ids = list(range(len(values))) if sample_ids is None else list(sample_ids)
    if len(ids) != len(values):
        raise ValueError("sample_ids length must match structures")
    if pd.isna(pd.Series(ids, dtype=object)).any() or pd.Index(ids).has_duplicates:
        raise ValueError("sample_ids must be unique and non-missing")
    crystal_nn = CrystalNN() if compute_crystalnn else None

    rows: list[dict[str, Any]] = []
    for sample_id, structure in zip(ids, values, strict=True):
        record: dict[str, Any] = {
            "sample_id": sample_id,
            **{metric: np.nan for metric in DEFAULT_STRUCTURAL_METRICS},
            "status": "ok",
            "error": "",
        }
        errors: list[str] = []
        if not isinstance(structure, Structure):
            record["status"] = "error"
            record["error"] = f"structure: expected pymatgen Structure, got {type(structure).__name__}"
            rows.append(record)
            continue
        try:
            site_count = len(structure)
            density = float(structure.density)
            volume = float(structure.volume)
            if site_count <= 0 or not np.isfinite(density) or density <= 0:
                raise ValueError("density and site count must be positive")
            if not np.isfinite(volume) or volume <= 0:
                raise ValueError("volume must be finite and positive")
            record["density_g_cm3"] = density
            record["volume_per_atom_a3"] = volume / site_count
        except Exception as exc:  # scientific artifact records the exact sample failure
            record["status"] = "error"
            record["error"] = f"core: {type(exc).__name__}: {exc}"
            rows.append(record)
            continue

        if compute_packing_fraction:
            try:
                record["packing_fraction"] = _packing_fraction(structure)
            except Exception as exc:
                errors.append(f"packing_fraction: {type(exc).__name__}: {exc}")
        if crystal_nn is not None:
            try:
                coordination = np.asarray(
                    [crystal_nn.get_cn(structure, index) for index in range(len(structure))],
                    dtype=float,
                )
                if not np.isfinite(coordination).all():
                    raise ValueError("coordination contains non-finite values")
                record["mean_coordination"] = float(coordination.mean())
                record["sd_coordination"] = float(coordination.std(ddof=0))
            except Exception as exc:
                errors.append(f"crystalnn: {type(exc).__name__}: {exc}")
        if errors:
            record["status"] = "partial"
            record["error"] = "; ".join(errors)
        rows.append(record)
    return pd.DataFrame.from_records(rows)


def _standardized_effect(high: np.ndarray, complement: np.ndarray) -> float:
    high_variance = float(high.var(ddof=1))
    complement_variance = float(complement.var(ddof=1))
    degrees = len(high) + len(complement) - 2
    pooled_variance = (
        (len(high) - 1) * high_variance + (len(complement) - 1) * complement_variance
    ) / degrees
    if not np.isfinite(pooled_variance) or pooled_variance <= 0:
        raise ValueError("pooled standard deviation is zero or non-finite")
    cohen_d = float((high.mean() - complement.mean()) / np.sqrt(pooled_variance))
    correction = 1.0 - 3.0 / (4.0 * (len(high) + len(complement)) - 9.0)
    return cohen_d * correction


def summarize_structural_effects(
    descriptors: pd.DataFrame,
    high_membership: Sequence[bool],
    *,
    metric_columns: Sequence[str] = DEFAULT_STRUCTURAL_METRICS,
    bootstrap_replicates: int = 2_000,
    seed: int = 314159,
) -> pd.DataFrame:
    """Compare high and complement structures with paired-configured bootstrap CIs.

    Hedges' g is used as the standardized mean effect. Bootstrap resampling is
    stratified within high/complement groups and reports percentile 95% intervals.
    Failed descriptor rows remain visible through per-metric counts and status/error.
    """

    missing = [column for column in metric_columns if column not in descriptors.columns]
    if missing:
        raise KeyError(f"structural descriptors are missing metrics: {missing}")
    membership = np.asarray(high_membership)
    if membership.ndim != 1 or len(membership) != len(descriptors):
        raise ValueError("high_membership must be one-dimensional and match descriptor rows")
    if membership.dtype.kind != "b":
        if membership.dtype.kind not in "iu" or not np.isin(membership, [0, 1]).all():
            raise ValueError("high_membership must contain only boolean values")
    high_mask = membership.astype(bool, copy=False)
    if high_mask.sum() < 2 or (~high_mask).sum() < 2:
        raise ValueError("high and complement groups must each contain at least two rows")
    if bootstrap_replicates <= 0:
        raise ValueError("bootstrap_replicates must be positive")
    rng = np.random.default_rng(seed)
    rows: list[dict[str, Any]] = []
    for metric in metric_columns:
        values = pd.to_numeric(descriptors[metric], errors="coerce").to_numpy(dtype=float)
        high = values[high_mask & np.isfinite(values)]
        complement = values[(~high_mask) & np.isfinite(values)]
        record: dict[str, Any] = {
            "metric": metric,
            "high_n": int(len(high)),
            "complement_n": int(len(complement)),
            "missing_n": int((~np.isfinite(values)).sum()),
            "status": "ok",
            "error": "",
        }
        if len(high) < 2 or len(complement) < 2:
            record.update({"status": "error", "error": "fewer than two finite values in a group"})
            rows.append(record)
            continue
        try:
            effect = _standardized_effect(high, complement)
            difference = float(high.mean() - complement.mean())
            boot_difference = np.empty(bootstrap_replicates, dtype=float)
            boot_effect = np.empty(bootstrap_replicates, dtype=float)
            for index in range(bootstrap_replicates):
                high_sample = rng.choice(high, size=len(high), replace=True)
                complement_sample = rng.choice(complement, size=len(complement), replace=True)
                boot_difference[index] = high_sample.mean() - complement_sample.mean()
                try:
                    boot_effect[index] = _standardized_effect(high_sample, complement_sample)
                except ValueError:
                    boot_effect[index] = np.nan
            finite_effect = boot_effect[np.isfinite(boot_effect)]
            if len(finite_effect) < max(10, int(0.95 * bootstrap_replicates)):
                raise ValueError("too many bootstrap standardized effects are non-finite")
            record.update(
                {
                    "high_mean": float(high.mean()),
                    "high_median": float(np.median(high)),
                    "complement_mean": float(complement.mean()),
                    "complement_median": float(np.median(complement)),
                    "mean_difference": difference,
                    "mean_difference_ci_low": float(np.quantile(boot_difference, 0.025)),
                    "mean_difference_ci_high": float(np.quantile(boot_difference, 0.975)),
                    "standardized_effect_hedges_g": effect,
                    "standardized_effect_ci_low": float(np.quantile(finite_effect, 0.025)),
                    "standardized_effect_ci_high": float(np.quantile(finite_effect, 0.975)),
                    "bootstrap_replicates": int(bootstrap_replicates),
                    "bootstrap_seed": int(seed),
                }
            )
        except Exception as exc:
            record.update({"status": "error", "error": f"{type(exc).__name__}: {exc}"})
        rows.append(record)
    return pd.DataFrame.from_records(rows)
