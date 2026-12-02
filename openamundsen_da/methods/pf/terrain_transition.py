"""Prepare the next full-grid ensemble from terrain-unit particle ancestry."""

from __future__ import annotations

import os
import shutil
from pathlib import Path

import pandas as pd

from openamundsen_da.core.constants import RESTART_BLOCK, RESTART_STATE_PATTERN, STATE_DEFAULT_NAME
from openamundsen_da.core.terrain_forcing import (
    FORCING_FILENAME, active_unit_ids, read_unit_forcing, write_unit_forcing,
)
from openamundsen_da.io.paths import (
    default_results_dir, find_project_yaml, find_step_yaml, infer_project_dir,
    member_dir_for_index, meteo_dir_for_member, open_loop_dir, prior_root, state_pointer_path,
)
from openamundsen_da.manifests import file_inventory, recursive_files, write_manifest_atomic
from openamundsen_da.methods.pf.terrain_analysis import load_terrain_analysis, terrain_analysis_paths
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
    return file_inventory(root=setup, files=[
        find_project_yaml(project), find_step_yaml(next_step), terrain_unit_paths(project)[0],
        *terrain_analysis_paths(prev_step), *checkpoints.values(),
        *(prior_root(prev_step) / member / FORCING_FILENAME for member in checkpoints if member != "open_loop"),
    ])


def inherit_terrain_particles(
    prev_step: Path, next_step: Path, source_meteo: Path, da: dict,
    start: pd.Timestamp, end: pd.Timestamp,
) -> int:
    """Prepare neutral station forcing and a portable multi-parent restart pointer per child."""
    project = infer_project_dir(next_step)
    units = active_unit_ids(read_terrain_unit_grid(project))
    analysis = load_terrain_analysis(prev_step)
    checkpoints = _checkpoints(prev_step, da)
    for path in checkpoints.values():
        if not path.is_file():
            raise FileNotFoundError(f"Missing terrain-particle checkpoint: {path}")
    members = [member for member in checkpoints if member != "open_loop"]
    keys = pd.MultiIndex.from_product([members, units], names=["member_id", "unit_id"])
    lineage = analysis.set_index(["member_id", "unit_id"])["source_member_id"]
    if not lineage.index.is_unique or len(lineage) != len(keys) or not keys.isin(lineage.index).all():
        raise ValueError(f"Incomplete ancestry for the configured terrain units and members: {prev_step}")
    if not lineage.isin(members).all():
        raise ValueError(f"Unknown terrain-particle parent: {prev_step}")
    priors = {name: read_unit_forcing(prior_root(prev_step) / name, units) for name in members}

    # All children use the same unperturbed interpolation inputs. Apply and
    # inherit corrections only on the grid, with no new temporal parameter draw.
    next_open = open_loop_dir(next_step)
    next_open.mkdir(parents=True, exist_ok=True)
    station_window = meteo_dir_for_member(next_open)
    filter_and_write_meteo(source_meteo, station_window, start, end)
    open_pointer = state_pointer_path(next_open)
    write_manifest_atomic(open_pointer, {"path": os.path.relpath(checkpoints["open_loop"], open_pointer.parent)})
    for name in members:
        child = prior_root(next_step) / name
        child.mkdir(parents=True, exist_ok=True)
        station_dir = meteo_dir_for_member(child)
        station_dir.mkdir(parents=True, exist_ok=True)
        for src in recursive_files(station_window):
            shutil.copyfile(src, station_dir / src.name)
        parents = lineage.loc[name]
        write_unit_forcing(child, {unit: priors[parents.at[unit]][unit] for unit in units})
        pointer = state_pointer_path(child)
        write_manifest_atomic(pointer, {
            "path": os.path.relpath(checkpoints[name], pointer.parent),
            "unit_checkpoints": {
                str(unit): os.path.relpath(checkpoints[parents.at[unit]], pointer.parent)
                for unit in units
            },
        })
    return len(members)
