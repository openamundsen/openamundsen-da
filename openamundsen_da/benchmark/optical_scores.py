"""Paired cellwise Brier scores for acquisition-matched optical PF updates."""

from __future__ import annotations

from dataclasses import dataclass, replace
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np
import pandas as pd

from openamundsen_da.benchmark.extract import AnalysisEventContext, analysis_event_contexts
from openamundsen_da.benchmark.optical_reference import (
    OpticalReferenceSettings, classify_reference, optical_model_operator, optical_reference_fields, optical_scene_identity,
)
from openamundsen_da.io.model_grids import configured_model_grid_format, resolve_model_grid_slice
from openamundsen_da.io.paths import default_results_dir, list_member_dirs, open_loop_dir
from openamundsen_da.manifests import inventory_digest, load_manifest, sha256_file
from openamundsen_da.methods.h_of_x.model_scf import compute_model_scf_grid
from openamundsen_da.methods.pf.terrain_analysis import load_terrain_analysis, terrain_analysis_paths
from openamundsen_da.methods.pf.weights import validated_event_weights_manifest
from openamundsen_da.terrain_units import read_terrain_unit_grid
from openamundsen_da.util.atomic import durable_replace
from openamundsen_da.util.da_events import load_assimilation_events
from openamundsen_da.util.da_observables import weights_csv_name
from openamundsen_da.util.landcover_mask import resolve_landcover_mask
from openamundsen_da.util.roi_grid import ensure_setup_roi_vector, resolve_setup_grid_spec
from openamundsen_da.util.retention import completed_retention_paths
from openamundsen_da.util.runtime_generation import LEGACY_LAYOUT, load_runtime_generation
from openamundsen_da.util.terrain_weights import uses_terrain_weights


@dataclass(frozen=True)
class OpticalUpdateFields:
    source: str
    observation_time: str
    matched_model_time: str
    model_h0: float
    weight_sha256: str
    control: np.ndarray
    prior: np.ndarray
    posterior: np.ndarray
    accepted: bool | np.ndarray | None = None  # Reconstructed from the verified event ledger on every read.


def _accepted_support(weights: pd.DataFrame, unit_grid: np.ndarray | None) -> bool | np.ndarray:
    if "accepted" in weights:
        flags = weights["accepted"]
    elif "support_gate_triggered" in weights and pd.api.types.is_bool_dtype(weights["support_gate_triggered"]):
        flags = ~weights["support_gate_triggered"]
    else:
        raise ValueError("Optical event ledger lacks the SCF likelihood acceptance decision")
    if not pd.api.types.is_bool_dtype(flags) or flags.isna().any():
        raise ValueError("Optical event acceptance must be boolean")
    groups = flags.groupby(weights["unit_id"])
    if (groups.nunique() != 1).any():
        raise ValueError("Optical event acceptance differs between members of the same unit")
    accepted = groups.first()
    if unit_grid is None:
        return bool(accepted.loc[1])
    if set(np.unique(unit_grid[unit_grid > 0])) != set(accepted.index):
        raise ValueError("Optical event acceptance units differ from the prepared terrain mapping")
    return np.isin(unit_grid, accepted.index[accepted])


def optical_update_fields(
    *, setup_dir: Path, project_dir: Path, context: AnalysisEventContext, allow_retained: bool = True,
) -> OpticalUpdateFields:
    """Load exact event fields or reconstruct them from pre-resampling members and weights."""
    from openamundsen_da.benchmark.optical_support import read_optical_update

    step = context.step_dir
    if context.variable != "scf":
        raise ValueError("Optical update fields require a scheduled SCF event")
    method, variable, params = optical_model_operator(project_dir)
    spatial = uses_terrain_weights(project_dir)
    if spatial:
        weights = load_terrain_analysis(step)
        _, evidence_file, manifest_file = terrain_analysis_paths(step)
        manifest = load_manifest(manifest_file)
        if manifest["event_key"] != f"{context.event_date}:scf":
            raise ValueError(f"Terrain ledger differs from scheduled optical event in {step}")
        evidence = pd.read_csv(evidence_file)
        weight_sha256 = manifest["analysis_sha256"]
    else:
        path = step / "assim" / weights_csv_name("scf", context.assimilation_dt)
        manifest = validated_event_weights_manifest(path)
        if manifest["step"] != step.name or Path(manifest["weights_csv"]) != path.relative_to(project_dir):
            raise ValueError(f"Weight ledger differs from scheduled optical event in {step}")
        weights = pd.read_csv(path, float_precision="round_trip")
        evidence = weights
        weights = weights.assign(unit_id=1)
        weight_sha256 = manifest["weights_sha256"]

    terrain = read_terrain_unit_grid(project_dir) if spatial else None
    accepted = _accepted_support(weights, terrain)
    source, observation_time, matched_model_time = optical_scene_identity(evidence, event_date=context.event_date)
    identity = dict(source=source, observation_time=observation_time, matched_model_time=matched_model_time,
                    model_h0=params.h0, weight_sha256=weight_sha256)
    if allow_retained:
        retained = read_optical_update(project_dir, event_time=pd.Timestamp(context.event_date), **identity)
        if retained is not None:
            return replace(retained, accepted=accepted)

    grid_inventory = None
    if not spatial:
        inventory = manifest["input_inventory"]
        if inventory_digest(inventory) != manifest["input_inventory_sha256"]:
            raise ValueError(f"Optical event input inventory hash mismatch in {step}")
        grid_inventory = {entry["path"]: entry["sha256"] for entry in inventory}
    grid_format = configured_model_grid_format(setup_dir)
    model_time = pd.Timestamp(matched_model_time).to_pydatetime()
    grid = resolve_setup_grid_spec(setup_dir)
    unit_grid = terrain if terrain is not None else np.ones((grid.rows, grid.cols), dtype=int)
    if unit_grid.shape != (grid.rows, grid.cols):
        raise ValueError("Terrain units and optical model grids differ in shape")
    # Row zero excludes cells outside mapped units. The other rows select each unit's verified weights.
    units = np.unique(unit_grid[unit_grid > 0])
    lookup = np.searchsorted(np.concatenate(([0], units)), unit_grid)
    members = list_member_dirs(step / "ensembles", "prior")
    ids = [member.name for member in members]
    index = pd.MultiIndex.from_product([units, ids], names=["unit_id", "member_id"])
    table = weights.set_index(["unit_id", "member_id"])
    if not ids or not table.index.is_unique or len(table) != len(index) or not index.isin(table.index).all():
        raise ValueError(f"Optical PF weights must match every model unit and member in {step}")
    weights = table.loc[index, ["prior_weight", "weight"]].to_numpy(dtype=float).reshape(len(units), len(ids), 2)
    if not np.isfinite(weights).all() or (weights < 0).any() or not np.allclose(weights.sum(axis=1), 1, atol=1e-12, rtol=0):
        raise ValueError(f"Optical prior and posterior weights must each sum to one per unit in {step}")
    weights = np.pad(weights, ((1, 0), (0, 0), (0, 0)))
    roi = ensure_setup_roi_vector(setup_dir)
    landcover = resolve_landcover_mask(setup_dir, project_dir)

    def binary_grid(member_dir: Path) -> np.ndarray:
        results_dir = default_results_dir(member_dir)
        # Domain event manifests fingerprint original member grids. The control and terrain
        # model grids have no equivalent file inventory in the PF evidence contract.
        if grid_inventory is not None and member_dir.name != "open_loop":
            raw = resolve_model_grid_slice(
                results_dir=results_dir, variable="hs_instantaneous", date=model_time, grid_format=grid_format,
            ).path
            relative = raw.resolve().relative_to(project_dir.resolve()).as_posix()
            if grid_inventory.get(relative) != sha256_file(raw):
                raise ValueError(f"Optical model grid differs from the event-weight input inventory: {raw}")
        return compute_model_scf_grid(
            setup_dir=setup_dir, project_dir=project_dir, results_dir=results_dir,
            aoi_path=roi, landcover_cfg=landcover, date=model_time,
            method=method, variable=variable, params=params, expected_grid=grid,
        )

    control = binary_grid(open_loop_dir(step))
    prior = np.zeros_like(control)
    posterior = np.zeros_like(control)
    valid = np.isfinite(control) & (unit_grid > 0)
    for position, member in enumerate(members):
        field = binary_grid(member)
        valid &= np.isfinite(field)
        prior += field * weights[lookup, position, 0]
        posterior += field * weights[lookup, position, 1]
    # Remove roundoff at 0/1 and keep the same support for all forecast streams.
    prior = np.clip(prior, 0, 1)
    posterior = np.clip(posterior, 0, 1)
    for field in (control, prior, posterior):
        field[~valid] = np.nan
    return OpticalUpdateFields(**identity, control=control, prior=prior, posterior=posterior, accepted=accepted)


def _paired_scores(reference: np.ndarray, fields: OpticalUpdateFields) -> dict:
    forecasts = {"prior": fields.prior, "posterior": fields.posterior, "control": fields.control}
    valid = np.isfinite(reference)
    for field in forecasts.values():
        if field.shape != reference.shape:
            raise ValueError("Optical reference and forecast grids differ in shape")
        valid &= np.isfinite(field)
    observed = reference[valid]
    scores = {
        f"brier_{name}": float(np.mean((field[valid] - observed) ** 2)) if observed.size else np.nan
        for name, field in forecasts.items()
    }
    if fields.accepted is None:
        raise ValueError("Missing optical likelihood acceptance on the evaluation grid")
    return {
        "n_valid_cells": observed.size, "n_snow_cells": np.count_nonzero(observed),
        "n_valid_cells_in_accepted_units": np.count_nonzero(valid & fields.accepted), **scores,
    }


def write_optical_update_scores(
    *, setup_dir: Path, project_dir: Path, results_dir: Path, settings: OpticalReferenceSettings,
    reuse_retained: bool = False,
) -> Path | None:
    """Write all configured reference thresholds on a common support within each scene."""
    from openamundsen_da.benchmark.optical_support import optical_update_path, write_optical_update

    contexts = analysis_event_contexts(project_dir, variables=["scf"])
    expected = [event for event in load_assimilation_events(project_dir) if event.variable == "scf"]
    if len(contexts) != len(expected):
        raise ValueError("Optical update scoring requires a model step for each scheduled SCF event")
    if not contexts:
        return None
    runtime = load_runtime_generation(project_dir)
    retired_generation = runtime is not None and runtime["status"] == "complete"
    retired_steps = set()
    if not retired_generation and (runtime is None or runtime.get("layout") == LEGACY_LAYOUT):
        for relative in completed_retention_paths(project_dir):
            path = Path(relative)
            if path.match("steps/step_*/ensembles/prior/*/results/output_grids.nc") or path.match(
                "steps/step_*/ensembles/prior/*/results/snowdepth_instantaneous_*.tif"
            ):
                retired_steps.add(path.parts[1])
    rows = []
    for context in contexts:
        retired = retired_generation or context.step_name in retired_steps
        event_time = pd.Timestamp(context.event_date)
        retained = optical_update_path(project_dir, event_time).is_file()
        if retired and not retained:
            raise FileNotFoundError(f"Optical update support is missing after compact cleanup: {context.event_date}")
        use_cache = retained and (retired or reuse_retained)
        fields = optical_update_fields(
            project_dir=project_dir, setup_dir=setup_dir, context=context, allow_retained=use_cache,
        )
        if not use_cache:
            write_optical_update(project_dir, event_time=event_time, fields=fields)
        fsc, coverage = optical_reference_fields(setup_dir=setup_dir, project_dir=project_dir, source=fields.source)
        for fsc_threshold in settings.fsc_thresholds:
            for coverage_threshold in settings.coverage_thresholds:
                reference = classify_reference(
                    fsc, coverage, fsc_threshold=fsc_threshold, coverage_threshold=coverage_threshold,
                )
                rows.append({
                    "stream": "assimilation_fit" if np.any(fields.accepted) else "no_update",
                    "step": context.step_name, "date": context.event_date,
                    "product": context.product, "source": fields.source, "observation_time": fields.observation_time,
                    "matched_model_time": fields.matched_model_time, "model_hs_threshold_m": fields.model_h0,
                    "fsc_percent": fsc_threshold, "min_valid_area_percent": coverage_threshold,
                    "primary": (fsc_threshold == settings.primary_fsc_percent
                                and coverage_threshold == settings.min_valid_area_percent),
                    **_paired_scores(reference, fields),
                })
    results_dir.mkdir(parents=True, exist_ok=True)
    path = results_dir / "optical_update_brier.csv"
    with NamedTemporaryFile(dir=results_dir, delete=False) as temp:
        staged = Path(temp.name)
    try:
        pd.DataFrame(rows).to_csv(staged, index=False)
        return durable_replace(staged, path)
    finally:
        staged.unlink(missing_ok=True)
