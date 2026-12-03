"""Dated likelihood validation shared by particle filters and batch smoothers."""

from __future__ import annotations

from collections.abc import Sequence
from numbers import Integral

import numpy as np
import pandas as pd


def support_member_index(unit_ids: Sequence[int] | None, member_ids: Sequence[str]) -> pd.MultiIndex:
    """Pair every member with each positive terrain unit, or with ID 0 for the entire domain."""
    if unit_ids is None:
        unit_ids = [0]
    elif not len(unit_ids) or any(
        not isinstance(unit, Integral) or isinstance(unit, bool) or unit <= 0 for unit in unit_ids
    ) or len(set(unit_ids)) != len(unit_ids):
        raise ValueError("Terrain analysis requires distinct positive integer terrain unit IDs")
    if not len(member_ids) or any(
        not isinstance(member, str) or not member for member in member_ids
    ) or len(set(member_ids)) != len(member_ids):
        raise ValueError("Observation analysis requires distinct nonempty member IDs")
    return pd.MultiIndex.from_product([sorted(unit_ids), sorted(member_ids)], names=["unit_id", "member_id"])


def align_observation_evidence(evidence: pd.DataFrame, expected: pd.MultiIndex) -> pd.DataFrame:
    """Validate one event and align its support and member IDs to the supplied index."""
    keys = ["unit_id", "member_id"]
    missing = {*keys, "accepted", "reason", "log_likelihood"} - set(evidence.columns)
    if missing:
        raise ValueError(f"Observation evidence missing columns: {sorted(missing)}")
    rows = evidence.set_index(keys)
    if not rows.index.is_unique or len(rows) != len(expected) or not expected.isin(rows.index).all():
        raise ValueError("Observation evidence must contain exactly one row for every unit and member")
    rows = rows.reindex(expected)
    accepted = rows["accepted"]
    if not accepted.map(lambda value: isinstance(value, (bool, np.bool_))).all():
        raise ValueError("Observation acceptance must be a boolean")
    if rows["reason"].isna().any() or rows["reason"].astype(str).str.strip().eq("").any():
        raise ValueError("Observation evidence requires a reason for each unit")
    if (rows.groupby(level="unit_id")[["accepted", "reason"]].nunique() != 1).any().any():
        raise ValueError("Observation acceptance and reason must be consistent across a unit's members")
    ll = pd.to_numeric(rows["log_likelihood"], errors="raise").to_numpy(dtype=float)
    mask = accepted.to_numpy(dtype=bool)
    if not np.isfinite(ll[mask]).all() or not np.isnan(ll[~mask]).all():
        raise ValueError("Observation log likelihood must be finite for accepted evidence and missing otherwise")
    rows["log_likelihood"] = ll
    return rows
