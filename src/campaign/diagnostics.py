"""Distribution drift tracking and Wasserstein severity trajectory calculations."""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.stats import wasserstein_distance
from sklearn.preprocessing import StandardScaler

from .data import CampaignData


def compute_drift_trajectory(
    data: CampaignData,
    rounds_df: pd.DataFrame,
    selections_df: pd.DataFrame,
) -> pd.DataFrame:
    """Track relative input space drift (Rx) and target convergence (Ry) per round.

    Rx measures W_1(L_t, U_0) / W_1(L_0, U_0) in standardized X-space.
    Ry measures W_1(L_t, Top) / W_1(L_0, Top) in target property space.
    """
    scaler = StandardScaler().fit(data.features.to_numpy(dtype=float))
    scaled_x = scaler.transform(data.features.to_numpy(dtype=float))
    y = data.targets.astype(float)
    top_indices = np.flatnonzero(data.top)

    id_to_idx = {str(sample_id): i for i, sample_id in enumerate(data.ids)}

    drift_records: list[dict] = []
    group_cols = ["case", "scenario", "hidden_cluster", "seed", "policy"]

    for keys, group in rounds_df.groupby(group_cols, dropna=False, sort=False):
        group = group.sort_values("round")
        case, scenario, hidden_cluster, seed, policy = keys

        picks = selections_df.loc[
            (selections_df["case"] == case)
            & (selections_df["seed"] == seed)
            & (selections_df["policy"] == policy)
        ]

        # Reconstruct initial labelled set L0
        if len(picks) == 0:
            continue
        first_round_picks = picks.loc[picks["round"] == 1]
        if first_round_picks.empty:
            continue

        # Initial baseline computation at round 0
        w0_x: float | None = None
        w0_y: float | None = None

        current_labelled_indices: list[int] = []

        for _, round_row in group.iterrows():
            r = int(round_row["round"])
            if r == 0:
                # Prior to any acquisitions
                continue

            current_picks = picks.loc[picks["round"] <= r, "sample_id"].tolist()
            current_labelled_indices = [id_to_idx[str(sid)] for sid in current_picks]

            if not current_labelled_indices:
                continue

            # 1D Wasserstein distance in Y-space to Top alloys
            current_wy = float(
                wasserstein_distance(y[current_labelled_indices], y[top_indices])
            )

            # Approximate W1 in X-space using mean feature-wise 1D Wasserstein distances
            current_wx = float(
                np.mean([
                    wasserstein_distance(
                        scaled_x[current_labelled_indices, col_idx],
                        scaled_x[:, col_idx],
                    )
                    for col_idx in range(scaled_x.shape[1])
                ])
            )

            if w0_x is None:
                w0_x = current_wx if current_wx > 1e-12 else 1.0
                w0_y = current_wy if current_wy > 1e-12 else 1.0

            rx = current_wx / w0_x
            ry = current_wy / w0_y

            drift_records.append({
                "case": case,
                "scenario": scenario,
                "hidden_cluster": hidden_cluster,
                "seed": seed,
                "policy": policy,
                "round": r,
                "acquired": int(round_row["acquired"]),
                "Wx": current_wx,
                "Wy": current_wy,
                "Rx": rx,
                "Ry": ry,
            })

    return pd.DataFrame(drift_records)
