"""Evidence grading that prevents observational outputs from becoming causal proof."""

from __future__ import annotations

import pandas as pd


def build_evidence_summary(
    wax_summary: pd.DataFrame,
    response_summary: pd.DataFrame,
    regions: pd.DataFrame,
) -> pd.DataFrame:
    keys = ["task_id", "feature_name"]
    wax = wax_summary.loc[:, [*keys, "hps", "stable_wax_candidate", "status"]].rename(
        columns={"status": "wax_status"}
    )
    response = response_summary.loc[:, [*keys, "status", "source_validation"]].drop_duplicates(keys).rename(
        columns={"status": "response_status"}
    )
    region_status = (
        regions.groupby(keys, as_index=False)["status"]
        .agg(lambda x: ",".join(sorted(set(map(str, x)))))
        .rename(columns={"status": "region_status"})
        if not regions.empty
        else pd.DataFrame(columns=[*keys, "region_status"])
    )
    result = wax.merge(response, on=keys, how="outer").merge(region_status, on=keys, how="outer")
    grades: list[str] = []
    allowed: list[str] = []
    for row in result.itertuples(index=False):
        region = str(getattr(row, "region_status", ""))
        raw_stable = getattr(row, "stable_wax_candidate", False)
        wax_stable = bool(raw_stable) if pd.notna(raw_stable) else False
        if "direction_conflict" in region:
            grade = "unsupported_or_conflicting"
            wording = "WaX distribution direction conflicts with the supported response direction"
        elif "wax_causal_candidate" in region:
            grade = "strong_observational_candidate"
            wording = "supported candidate intervention region; experimental confirmation required"
        elif "source_validation_unavailable" in region or (
            wax_stable
            and getattr(row, "response_status", "") == "supported"
        ):
            grade = "moderate_observational_candidate"
            wording = "causal-compatible response with incomplete source validation"
        elif wax_stable:
            grade = "distribution_discovery_only"
            wording = "stable WaX distribution feature; no supported intervention response"
        else:
            grade = "insufficient_or_conflicting"
            wording = "no stable design conclusion"
        grades.append(grade)
        allowed.append(wording)
    result["evidence_grade"] = grades
    result["allowed_wording"] = allowed
    result["causal_proof"] = False
    return result
