"""Display names for campaign acquisition policies."""

from collections.abc import Iterable

import pandas as pd

METHOD_NAMES = {
    "random": "Random",
    "greedy": "Greedy",
    "ucb": "UCB",
    "ei": "Standard BO",
    "state_aware": "Coverage-aware batch acquisition",
    "state_aware_nn": "Nearest-neighbor distance ablation",
    "ei_global": "Global recalibration",
    "ei_severity": "Severity calibration",
    "ei_gate_raw": "Gate only",
    "ei_gate_severity": "Full SA-BO",
    "ei_shift_weighted": "Shift-weighted conformal",
}
SET_METHOD_NAMES = {
    "set_ry_grid": "Set Ry (grid CV)",
    "set_ry": "Set Ry calibration",
    "set_ry_bidir": "Set Ry bidirectional",
    "set_rx": "Set Rx batch coverage",
    "set_rx_fixed": "Set Rx fixed diversity",
    "set_sa_bo": "Full Set-Level SA-BO",
}
ALL_METHOD_NAMES = {**METHOD_NAMES, **SET_METHOD_NAMES}
DESIGN_METHOD_NAMES = {
    "random": "Random", "greedy": "Greedy", "ucb": "UCB", "ei": "EI",
    "regime_aware": "Regime-aware",
}


def method_label(policy: str, *, design: bool = False) -> str:
    """Return a clean human-readable display name for any configured policy key."""
    names = DESIGN_METHOD_NAMES if design else ALL_METHOD_NAMES
    return names.get(policy) or policy.replace("_", " ").strip().title()


def method_registry(
    policies: Iterable[str] | None = None, *, design: bool = False,
) -> pd.DataFrame:
    names = DESIGN_METHOD_NAMES if design else ALL_METHOD_NAMES
    source = (DESIGN_METHOD_NAMES if design else METHOD_NAMES) if policies is None else policies
    return pd.DataFrame([
        {
            "policy": policy,
            "method_name": names[policy] if design else method_label(policy, design=False),
        }
        for policy in source
    ])
