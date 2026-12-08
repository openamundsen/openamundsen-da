"""Weight concentration, immediate parent retention and snow-state spread at a terrain PF update."""

import numpy as np
import pandas as pd

from openamundsen_da.util.stats import weighted_std


def terrain_diversity(analysis: pd.DataFrame, state_means: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Return one row per terrain unit and one coverage/spread summary for the update.

    Both spreads use the original member states at analysis time. The incoming
    and updated weights determine prior and posterior spread, respectively.
    """
    keys = ["unit_id", "member_id"]
    rows = analysis.set_index(keys, verify_integrity=True).sort_index()
    states = state_means.set_index(keys, verify_integrity=True).sort_index()
    unit_ids = rows.index.unique("unit_id")
    member_ids = rows.index.unique("member_id")
    if rows.empty or len(rows) != len(unit_ids) * len(member_ids) or not rows.index.equals(states.index):
        raise ValueError("Terrain analysis and state means must contain exactly one row for every unit and member")
    if not rows["source_member_id"].isin(member_ids).all():
        raise ValueError("Terrain analysis contains an unknown source member ID")

    rows = rows.join(states[["swe_mm", "snow_depth_m"]])
    records = []
    for unit, group in rows.groupby(level="unit_id"):
        n = len(group)
        first = group.iloc[0]  # The terrain analysis repeats these unit-level fields on each member.
        resampled = first["resampled"]
        parents = group["source_member_id"].nunique() if resampled else None
        record = {
            "unit_id": unit, "accepted": first["accepted"], "reason": first["reason"], "ensemble_size": n,
            "posterior_ess": first["posterior_ess"], "posterior_ess_fraction": first["posterior_ess"] / n,
            "resampled": resampled, "unique_parents": parents,
            "retained_parent_fraction": parents / n if resampled else np.nan,
        }
        for field, spread in (("swe_mm", "swe_sd_mm"), ("snow_depth_m", "snow_depth_sd_m")):
            values = group[field].to_numpy(dtype=float)
            # A common offset leaves spread invariant and gives identical states exactly zero spread.
            centered = values - values[0]
            prior = weighted_std(centered, group["prior_weight"].to_numpy())
            posterior = weighted_std(centered, group["weight"].to_numpy())
            record[f"prior_{spread}"] = prior
            record[f"posterior_{spread}"] = posterior
            record[f"delta_{spread}"] = posterior - prior
        records.append(record)

    units = pd.DataFrame.from_records(records).astype({"unique_parents": "Int64"})
    accepted = units.loc[units["accepted"]]
    summary = pd.DataFrame([{
        "accepted_units": len(accepted),
        "total_units": len(units),
        "median_delta_swe_sd_mm": accepted["delta_swe_sd_mm"].median(),
        "median_delta_snow_depth_sd_m": accepted["delta_snow_depth_sd_m"].median(),
    }])
    return units, summary
