"""Sequential particle weights and immediate ancestry for individual terrain units."""

from __future__ import annotations

from collections.abc import Sequence
from numbers import Integral
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd

from openamundsen_da.manifests import load_manifest, sha256_file, write_manifest_atomic
from openamundsen_da.util.keyed_rng import RNG_SCHEME, keyed_rng
from openamundsen_da.util.stats import effective_sample_size, systematic_resample


def terrain_analysis_paths(step_dir: Path) -> tuple[Path, Path, Path]:
    """Return the local analysis, observation evidence and completion manifest paths."""
    assim = Path(step_dir) / "assim"
    return assim / "terrain_analysis.csv", assim / "terrain_evidence.csv", assim / "terrain_analysis_manifest.json"


def _analysis_manifest(step_dir: Path) -> dict:
    analysis, evidence, path = terrain_analysis_paths(step_dir)
    manifest = load_manifest(path)
    if manifest is None:
        raise FileNotFoundError(f"Missing terrain analysis manifest: {path}")
    if manifest.get("terrain_analysis_version") != 1 or manifest.get("step") != step_dir.name:
        raise ValueError(f"Incompatible terrain analysis manifest: {path}")
    for artifact, key in ((analysis, "analysis_sha256"), (evidence, "evidence_sha256")):
        if not artifact.is_file() or sha256_file(artifact) != manifest.get(key):
            raise ValueError(f"Terrain analysis hash mismatch: {artifact}")
    source = manifest["previous_step"]
    if source is not None:
        if not isinstance(source, str) or Path(source).name != source or source in {".", ".."}:
            raise ValueError(f"Invalid previous step in {path}")
        previous_manifest = terrain_analysis_paths(step_dir.parent / source)[2]
        if not previous_manifest.is_file() or sha256_file(previous_manifest) != manifest["previous_manifest_sha256"]:
            raise ValueError(f"Terrain analysis ancestry changed: {previous_manifest}")
    return manifest


def load_terrain_analysis(step_dir: Path) -> pd.DataFrame:
    """Load a completed local analysis, verifying its evidence and immediate ancestry."""
    _analysis_manifest(step_dir)
    path, _, _ = terrain_analysis_paths(step_dir)
    return pd.read_csv(
        path, dtype={"member_id": str, "source_member_id": str}, float_precision="round_trip",
    )


def _ordered_evidence(
    evidence: pd.DataFrame, unit_ids: Sequence[int], member_ids: Sequence[str],
) -> pd.DataFrame:
    if not len(unit_ids) or any(
        not isinstance(unit, Integral) or isinstance(unit, bool) or unit <= 0 for unit in unit_ids
    ) or len(set(unit_ids)) != len(unit_ids):
        raise ValueError("Terrain analysis requires distinct positive integer terrain unit IDs")
    if not len(member_ids) or any(
        not isinstance(member, str) or not member for member in member_ids
    ) or len(set(member_ids)) != len(member_ids):
        raise ValueError("Terrain analysis requires distinct nonempty member IDs")
    keys = ["unit_id", "member_id"]
    missing = {*keys, "accepted", "reason", "log_likelihood"} - set(evidence.columns)
    if missing:
        raise ValueError(f"Terrain observation evidence missing columns: {sorted(missing)}")
    expected = pd.MultiIndex.from_product([sorted(unit_ids), sorted(member_ids)], names=keys)
    rows = evidence.set_index(keys)
    if not rows.index.is_unique or len(rows) != len(expected) or not expected.isin(rows.index).all():
        raise ValueError("Terrain evidence must contain exactly one row for every unit and member")
    rows = rows.reindex(expected)
    accepted = rows["accepted"]
    if not accepted.map(lambda value: isinstance(value, (bool, np.bool_))).all():
        raise ValueError("Observation acceptance must be a boolean")
    if rows["reason"].isna().any() or rows["reason"].astype(str).str.strip().eq("").any():
        raise ValueError("Terrain observation evidence requires a reason for each unit")
    if (rows.groupby(level="unit_id")[["accepted", "reason"]].nunique() != 1).any().any():
        raise ValueError("Observation acceptance and reason must be consistent across a unit's members")
    ll = pd.to_numeric(rows["log_likelihood"], errors="raise").to_numpy(dtype=float)
    mask = accepted.to_numpy(dtype=bool)
    if not np.isfinite(ll[mask]).all() or not np.isnan(ll[~mask]).all():
        raise ValueError("Terrain log likelihood must be finite for accepted evidence and missing otherwise")
    rows["log_likelihood"] = ll
    return rows


def _assign_parent_ids(draw: np.ndarray) -> np.ndarray:
    """Retain one surviving copy at its parent ID, then fill vacancies in ID order."""
    counts = np.bincount(draw, minlength=len(draw))
    parents = np.arange(len(draw))
    vacated = counts == 0
    parents[vacated] = np.repeat(parents[~vacated], counts[~vacated] - 1)
    return parents


def _analyze_unit(
    unit: int, evidence: pd.DataFrame, prior: pd.DataFrame, event_key: str, seed: int, threshold: float,
) -> pd.DataFrame:
    ids = evidence.index.get_level_values("member_id").to_numpy()
    prior_log = prior["next_log_weight"].to_numpy(dtype=float)
    prior_weights = prior["next_weight"].to_numpy(dtype=float)
    log_likelihood = evidence["log_likelihood"].to_numpy(dtype=float)
    accepted = bool(evidence["accepted"].iloc[0])
    posterior_log = prior_log
    posterior = prior_weights
    if accepted:
        # Center before normalization so tiny relative differences survive a large common offset.
        centered = log_likelihood - log_likelihood.max() + prior_log
        centered -= centered.max()
        posterior_log = centered - np.log(np.exp(centered).sum())
        posterior = np.exp(posterior_log)
    ess = effective_sample_size(posterior)
    # Account for roundoff at equality (e.g. ESS of 30 equal weights).
    resample = accepted and ess < threshold and not np.isclose(ess, threshold, rtol=2e-15, atol=0)
    parents = ids
    if resample:
        rng = keyed_rng(seed, "terrain_resampling", event_key, unit)
        parents = ids[_assign_parent_ids(systematic_resample(rng, posterior))]

    return pd.DataFrame({
        "unit_id": unit, "member_id": ids, "source_member_id": parents,
        "accepted": accepted, "reason": evidence["reason"].iloc[0],
        "prior_log_weight": prior_log, "prior_weight": prior_weights, "log_likelihood": log_likelihood,
        "log_weight": posterior_log, "weight": posterior,
        "prior_ess": effective_sample_size(prior_weights), "posterior_ess": ess,
        "resampling_threshold": threshold, "resampled": resample,
        "next_log_weight": -np.log(len(ids)) if resample else posterior_log,
        "next_weight": 1.0 / len(ids) if resample else posterior,
    })


def load_terrain_prior(
    step_dir: Path, previous_step_dir: Path | None, index: pd.MultiIndex,
) -> tuple[pd.DataFrame, str | None]:
    """Align the verified incoming weights to the requested terrain units and member IDs."""
    if previous_step_dir is None:
        count = len(index.unique("member_id"))
        return pd.DataFrame({
            "next_weight": 1.0 / count, "next_log_weight": -np.log(count),
        }, index=index), None

    previous = Path(previous_step_dir)
    if previous.resolve().parent != Path(step_dir).resolve().parent or previous.name == Path(step_dir).name:
        raise ValueError("Previous terrain analysis must belong to a different step of the same project")
    manifest = terrain_analysis_paths(previous)[2]
    digest = sha256_file(manifest)
    prior = load_terrain_analysis(previous).set_index(["unit_id", "member_id"])
    if not prior.index.is_unique or len(prior) != len(index) or not index.isin(prior.index).all():
        raise ValueError("Terrain analysis unit or member IDs changed since the preceding window")
    if sha256_file(manifest) != digest:
        raise ValueError("Previous terrain analysis changed while reading prior weights")
    return prior.loc[index, ["next_weight", "next_log_weight"]], digest


def analyze_terrain_event(
    *, step_dir: Path, previous_step_dir: Path | None, unit_ids: Sequence[int],
    member_ids: Sequence[str], evidence: pd.DataFrame, event_key: str, seed: int,
    ess_threshold: float, resampling_algorithm: str = "systematic", overwrite: bool = False,
    selection_prior_sha256: str | None = None,
) -> pd.DataFrame:
    """Update each unit and persist child ancestry, posterior weights and next-window priors.

    The absolute ESS threshold is applied only to units with accepted evidence.
    Unit/member rows may arrive in any order. Passing no previous step initializes
    the first window with uniform weights. Later windows consume the preceding
    analysis by unit ID and child member ID.
    """
    if resampling_algorithm != "systematic":
        raise ValueError("Terrain resampling algorithm must be 'systematic'")
    if isinstance(seed, bool) or not isinstance(seed, Integral) or seed < 0:
        raise ValueError("A nonnegative integer terrain resampling seed is required")
    if not event_key or not np.isfinite(ess_threshold) or ess_threshold <= 0:
        raise ValueError("Terrain analysis requires an event key and a positive absolute ESS threshold")
    step_dir = Path(step_dir)
    rows = _ordered_evidence(evidence, unit_ids, member_ids)
    prior, previous_sha = load_terrain_prior(step_dir, previous_step_dir, rows.index)
    previous_name = Path(previous_step_dir).name if previous_step_dir is not None else None
    if selection_prior_sha256 is not None and selection_prior_sha256 != previous_sha:
        raise ValueError("Previous terrain analysis changed during station selection")

    csv_path, evidence_path, manifest_path = terrain_analysis_paths(step_dir)
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=csv_path.parent) as temp:
        staged_evidence = Path(temp) / evidence_path.name
        # Domain-compatible operators also return likelihood-only provisional weights.
        # The sequential weights belong to the analysis table.
        rows.drop(columns=["weight", "log_weight"], errors="ignore").to_csv(staged_evidence)
        inputs = {
            "terrain_analysis_version": 1, "step": step_dir.name, "event_key": event_key,
            "algorithm": resampling_algorithm, "seed": int(seed), "rng_scheme": RNG_SCHEME,
            "resampling_threshold": float(ess_threshold), "evidence_sha256": sha256_file(staged_evidence),
            "previous_step": previous_name, "previous_manifest_sha256": previous_sha,
        }
        if not overwrite and manifest_path.exists():
            manifest = _analysis_manifest(step_dir)
            if any(manifest.get(key) != value for key, value in inputs.items()):
                raise ValueError(f"Terrain analysis inputs changed for {step_dir}; rerun with overwrite")
            return load_terrain_analysis(step_dir)

        result = pd.concat([
            _analyze_unit(unit, group, prior.loc[group.index], event_key, int(seed), float(ess_threshold))
            for unit, group in rows.groupby(level="unit_id", sort=False)
        ], ignore_index=True)
        staged_analysis = Path(temp) / csv_path.name
        result.to_csv(staged_analysis, index=False)
        manifest = {**inputs, "analysis_sha256": sha256_file(staged_analysis)}
        artifacts = (
            (staged_evidence, evidence_path, "evidence_sha256"),
            (staged_analysis, csv_path, "analysis_sha256"),
        )
        # An interrupted first publication can leave either CSV without a manifest.
        # Verify all surviving outputs before completing the unfinished publication.
        if not overwrite:
            for _, destination, digest_key in artifacts:
                if destination.exists() and sha256_file(destination) != manifest[digest_key]:
                    raise ValueError(f"Incomplete terrain analysis differs at {destination}; rerun with overwrite")
        for staged, destination, _ in artifacts:
            if overwrite or not destination.exists():
                staged.replace(destination)
        write_manifest_atomic(manifest_path, manifest)
    return result
