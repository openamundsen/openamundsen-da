"""Combine dated observation likelihoods over one smoothing window."""

from __future__ import annotations

from collections.abc import Sequence
from math import fsum
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd

from openamundsen_da.manifests import load_manifest, sha256_file, write_manifest_atomic
from openamundsen_da.methods.observation_evidence import align_observation_evidence, support_member_index
from openamundsen_da.util.da_events import AssimilationEvent
from openamundsen_da.util.stats import effective_sample_size, logsumexp


def dated_evidence(event: AssimilationEvent, rows: pd.DataFrame) -> pd.DataFrame:
    """Attach the scheduled observation identity to raw operator evidence for one date."""
    required = {"member_id", "accepted", "reason", "log_likelihood"}
    if missing := required - set(rows.columns):
        raise ValueError(f"PBS requires raw observation evidence, missing {sorted(missing)}")
    evidence = rows.copy()
    if "unit_id" not in evidence:
        evidence.insert(0, "unit_id", 0)
    stamp = event.observation_time.isoformat() if event.observation_time is not None else None
    evidence.insert(0, "scheduled_observation_time", stamp)
    evidence.insert(0, "source_id", event.source_id)
    evidence.insert(0, "product", event.product)
    evidence.insert(0, "variable", event.variable)
    evidence.insert(0, "date", event.date.isoformat())
    return evidence


def _window_evidence(events: Sequence[pd.DataFrame], index: pd.MultiIndex) -> list[pd.DataFrame]:
    """Enforce one observation variable per date and one row per support and member."""
    ordered = {}
    for frame in events:
        if frame.empty or frame[["date", "variable", "product"]].drop_duplicates().shape[0] != 1:
            raise ValueError("Each PBS event must describe one scheduled date, variable and product")
        date = frame["date"].iloc[0]
        if date in ordered:
            raise ValueError(f"Repeated PBS observation date: {date}")
        ordered[date] = align_observation_evidence(frame, index)
    return [ordered[date] for date in sorted(ordered)]


def _terminal_weights(rows: list[pd.DataFrame], index: pd.MultiIndex) -> pd.DataFrame:
    units = index.unique("unit_id")
    n_members = len(index.unique("member_id"))
    total = np.zeros((len(units), n_members))
    # Accumulate log likelihood ratios against the same reference trajectory
    # on every date. Accurate signed sums retain weaker observations even
    # when two other dates give opposite, very large likelihood ratios.
    ratios = np.zeros((len(rows), len(units), n_members))
    accepted_dates = np.zeros(len(units), dtype=int)
    for i, event in enumerate(rows):
        accepted = event["accepted"].to_numpy(dtype=bool).reshape(total.shape)[:, 0]
        contribution = event["log_likelihood"].to_numpy(dtype=float).reshape(total.shape)[accepted]
        total[accepted] += contribution
        ratios[i, accepted] = contribution - contribution[:, :1]
        accepted_dates += accepted

    relative = np.array([[fsum(member) for member in unit] for unit in ratios.transpose(1, 2, 0)])
    relative -= relative.max(axis=1, keepdims=True)
    log_weights = relative - np.asarray([logsumexp(unit) for unit in relative])[:, None]
    weights = np.exp(log_weights)
    weights[accepted_dates == 0] = 1.0 / n_members
    ess = np.asarray([effective_sample_size(unit) for unit in weights])
    ess[accepted_dates == 0] = n_members
    return index.to_frame(index=False).assign(
        prior_weight=1.0 / n_members,
        log_likelihood=total.ravel(),
        log_weight=log_weights.ravel(),
        weight=weights.ravel(),
        accepted_dates=accepted_dates.repeat(n_members),
        status=np.where(accepted_dates > 0, "observed", "no_observations").repeat(n_members),
        ess=ess.repeat(n_members),
        ess_ratio=(ess / n_members).repeat(n_members),
    )


def analyze_batch(
    *, output_dir: Path, events: Sequence[pd.DataFrame], member_ids: Sequence[str],
    unit_ids: Sequence[int] | None, overwrite: bool = False,
) -> pd.DataFrame:
    """Publish dated evidence and terminal trajectory weights for an equal-prior window.

    Pass the output of `dated_evidence` for each event. No events is valid.
    Domain-wide estimates use support ID 0, while terrain estimates retain the
    positive IDs of the configured grid. Linear weights may underflow to zero;
    normalized log weights retain the corresponding log probability.
    """
    index = support_member_index(unit_ids, member_ids)
    rows = _window_evidence(events, index)
    result = _terminal_weights(rows, index)
    evidence = pd.concat(rows).reset_index() if rows else pd.DataFrame(columns=[
        "unit_id", "member_id", "date", "variable", "product", "source_id", "scheduled_observation_time",
        "accepted", "reason", "log_likelihood",
    ])
    directory = Path(output_dir)
    directory.mkdir(parents=True, exist_ok=True)
    manifest_path = directory / "analysis_manifest.json"
    with TemporaryDirectory(dir=directory) as temp:
        artifacts = {"evidence.csv": evidence, "weights.csv": result}
        digests = {}
        for name, frame in artifacts.items():
            staged = Path(temp) / name
            frame.to_csv(staged, index=False)
            digests[name] = sha256_file(staged)
        if not overwrite:
            existing = load_manifest(manifest_path)
            if existing is not None and (
                existing.get("pbs_analysis_version") != 1 or existing.get("sha256") != digests
            ):
                raise ValueError(f"PBS window inputs changed in {directory}; rerun with overwrite")
            for name, digest in digests.items():
                target = directory / name
                if target.exists() and sha256_file(target) != digest:
                    raise ValueError(f"PBS window hash mismatch in {target}; rerun with overwrite")
        for name in artifacts:
            target = directory / name
            if overwrite or not target.exists():
                (Path(temp) / name).replace(target)
        write_manifest_atomic(manifest_path, {"pbs_analysis_version": 1, "sha256": digests})
    return result
