"""Prepare gridded forcing and snow restarts from the same particle ancestry."""

from __future__ import annotations

import os
import shutil
from pathlib import Path

import pandas as pd

from openamundsen_da.core.constants import MEMBER_SOURCE_POINTER, RESTART_BLOCK, RESTART_STATE_PATTERN, STATE_DEFAULT_NAME
from openamundsen_da.core.env import _read_yaml_file
from openamundsen_da.core.forcing_persistence import pf_forcing_mode
from openamundsen_da.core.runner import _resolve_state_file
from openamundsen_da.core.terrain_forcing import (
    FORCING_FILENAME, TERMINAL_FORCING_FILENAME, active_unit_ids,
    read_terminal_forcing, read_unit_forcing, write_unit_forcing,
)
from openamundsen_da.io.paths import (
    default_results_dir, find_project_yaml, find_setup_yaml, find_step_yaml, infer_project_dir,
    member_dir_for_index, meteo_dir_for_member, open_loop_dir, prior_root, resolve_member_source_dir,
    state_pointer_path,
)
from openamundsen_da.manifests import file_inventory, recursive_files, write_manifest_atomic
from openamundsen_da.methods.pf.terrain_analysis import load_terrain_analysis, terrain_analysis_paths
from openamundsen_da.methods.pf.weights import prior_weight_paths
from openamundsen_da.terrain_units import read_terrain_unit_grid, terrain_unit_paths
from openamundsen_da.util.meteo import filter_and_write_meteo


def _checkpoints(step: Path, da: dict) -> dict[str, Path]:
    pattern = (da.get(RESTART_BLOCK) or {}).get(RESTART_STATE_PATTERN) or STATE_DEFAULT_NAME
    name = STATE_DEFAULT_NAME if any(c in str(pattern) for c in "*?[]") else pattern
    count = int(da["prior_forcing"]["ensemble_size"])
    members = [open_loop_dir(step), *(member_dir_for_index(step, i) for i in range(1, count + 1))]
    return {member.name: default_results_dir(member) / name for member in members}


def transition_inputs(setup: Path, prev_step: Path, next_step: Path, da: dict) -> list[dict]:
    project = infer_project_dir(next_step)
    checkpoints = _checkpoints(prev_step, da)
    members = [name for name in checkpoints if name != "open_loop"]
    files = [find_setup_yaml(setup), find_project_yaml(project), find_step_yaml(next_step), *checkpoints.values()]
    forcing_filename = FORCING_FILENAME
    if pf_forcing_mode(da):
        forcing_filename = TERMINAL_FORCING_FILENAME
        files.append(find_step_yaml(prev_step))
    files.extend(prior_root(prev_step) / member / forcing_filename for member in members)
    if da.get("spatial_mode") == "semi_distributed":
        files.extend([terrain_unit_paths(project)[0], *terrain_analysis_paths(prev_step)])
    else:
        posterior = prev_step / "ensembles" / "posterior"
        for name in members:
            files.extend([posterior / name / MEMBER_SOURCE_POINTER, state_pointer_path(posterior / name)])
        files.extend((prev_step / "assim").glob("resample_indices_*.csv"))
        files.extend((prev_step / "assim").glob("resample_manifest_*.json"))
        files.extend(prior_weight_paths(next_step))
    return file_inventory(root=setup, files=files)


def _domain_parents(step: Path, members: list[str], checkpoints: dict[str, Path]) -> dict[str, dict[int, str]]:
    """Use the posterior source selection produced by domain-wide resampling."""
    prior = prior_root(step).resolve()
    parents = {}
    for member in members:
        posterior = step / "ensembles" / "posterior" / member
        selected = resolve_member_source_dir(posterior).resolve()
        if selected.parent != prior or selected.name not in members:
            raise ValueError(f"Missing or invalid posterior particle parent: {posterior}")
        if state_pointer_path(posterior).is_file():
            snow_state = _resolve_state_file(default_results_dir(posterior))
            if snow_state != checkpoints[selected.name].resolve():
                raise ValueError(f"Posterior snow checkpoint differs from selected particle parent: {posterior}")
        parents[member] = {1: selected.name}
    return parents


def _terrain_parents(step: Path, members: list[str], units: list[int]) -> dict[str, dict[int, str]]:
    analysis = load_terrain_analysis(step)
    keys = pd.MultiIndex.from_product([members, units], names=["member_id", "unit_id"])
    lineage = analysis.set_index(["member_id", "unit_id"])["source_member_id"]
    if not lineage.index.is_unique or len(lineage) != len(keys) or not keys.isin(lineage.index).all():
        raise ValueError(f"Incomplete ancestry for the configured terrain units and members: {step}")
    if not lineage.isin(members).all():
        raise ValueError(f"Unknown terrain-particle parent: {step}")
    return {name: lineage.loc[name].to_dict() for name in members}


def inherit_forcing_particles(
    prev_step: Path, next_step: Path, source_meteo: Path, da: dict,
    start: pd.Timestamp, end: pd.Timestamp, *, model_timestep: pd.Timedelta,
) -> int:
    """Prepare neutral station inputs and inherit forcing and restart state together."""
    checkpoints = _checkpoints(prev_step, da)
    for path in checkpoints.values():
        if not path.is_file():
            raise FileNotFoundError(f"Missing particle checkpoint: {path}")
    members = [member for member in checkpoints if member != "open_loop"]
    local = da.get("spatial_mode") == "semi_distributed"
    if local:
        units = active_unit_ids(read_terrain_unit_grid(infer_project_dir(next_step)))
        lineage = _terrain_parents(prev_step, members, units)
    else:
        units = [1]
        lineage = _domain_parents(prev_step, members, checkpoints)

    if pf_forcing_mode(da):
        previous_end = pd.Timestamp(_read_yaml_file(find_step_yaml(prev_step))["end_date"])
        priors = {
            name: read_terminal_forcing(prior_root(prev_step) / name, units, previous_end)
            for name in members
        }
    else:
        priors = {name: read_unit_forcing(prior_root(prev_step) / name, units) for name in members}

    # The model applies each child's corrections to these neutral station inputs.
    next_open = open_loop_dir(next_step)
    next_open.mkdir(parents=True, exist_ok=True)
    station_window = meteo_dir_for_member(next_open)
    filter_and_write_meteo(source_meteo, station_window, start, end, model_timestep=model_timestep)
    open_pointer = state_pointer_path(next_open)
    write_manifest_atomic(open_pointer, {"path": os.path.relpath(checkpoints["open_loop"], open_pointer.parent)})
    for name in members:
        child = prior_root(next_step) / name
        child.mkdir(parents=True, exist_ok=True)
        station_dir = meteo_dir_for_member(child)
        station_dir.mkdir(parents=True, exist_ok=True)
        for src in recursive_files(station_window):
            shutil.copyfile(src, station_dir / src.name)
        parents = lineage[name]
        write_unit_forcing(child, {unit: priors[parents[unit]][unit] for unit in units})
        pointer = state_pointer_path(child)
        base_parent = name if local else parents[1]
        restart = {"path": os.path.relpath(checkpoints[base_parent], pointer.parent)}
        if local:
            restart["unit_checkpoints"] = {
                str(unit): os.path.relpath(checkpoints[parents[unit]], pointer.parent)
                for unit in units
            }
        write_manifest_atomic(pointer, restart)
    return len(members)
