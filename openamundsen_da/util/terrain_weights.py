"""Read the terrain-unit filter ledgers for maps, grid summaries and station scores."""

from pathlib import Path

import numpy as np
import pandas as pd
import rasterio
import xarray as xr

from openamundsen_da.core.env import _read_yaml_file
from openamundsen_da.io.paths import find_project_yaml, list_steps_sorted
from openamundsen_da.terrain_units import terrain_unit_paths


def uses_terrain_weights(project_dir: Path) -> bool:
    try:
        path = find_project_yaml(project_dir)
    except FileNotFoundError:
        return False
    return (_read_yaml_file(path) or {}).get("data_assimilation", {}).get("spatial_mode") == "semi_distributed"


def unit_weight_table(step_dir: Path, members: list[str], *, posterior: bool) -> pd.DataFrame | None:
    """Return one normalized weight per unit and member. Cold-start priors are uniform."""
    from openamundsen_da.methods.pf.terrain_analysis import load_terrain_analysis

    source = step_dir
    if not posterior:
        steps = list_steps_sorted(step_dir.parent.parent)
        index = steps.index(step_dir)
        if index == 0:
            return None
        source = steps[index - 1]
    frame = load_terrain_analysis(source)
    table = frame.pivot(index="unit_id", columns="member_id", values="weight" if posterior else "next_weight")
    if set(table.columns) != set(members):
        raise ValueError(f"Terrain ledger members differ from model members in {source}")
    return table.loc[:, members]


def member_weight_grids(step_dir: Path, members: list[str], *, posterior: bool) -> dict[str, xr.DataArray]:
    """Expand unit weights onto the georeferenced model grid, with zero outside the ROI."""
    table = unit_weight_table(step_dir, members, posterior=posterior)
    path, _ = terrain_unit_paths(step_dir.parent.parent)
    with rasterio.open(path) as src:
        grid = src.read(1)
        x = src.transform.c + (np.arange(src.width) + 0.5) * src.transform.a
        y = src.transform.f + (np.arange(src.height) + 0.5) * src.transform.e
    units = np.unique(grid[grid > 0])
    if table is not None and set(units) != set(table.index):
        raise ValueError(f"Terrain ledger does not match the prepared map in {step_dir}")
    result = {}
    for member in members:
        lookup = np.zeros(int(grid.max()) + 1)
        lookup[units] = 1 / len(members) if table is None else table.loc[units, member]
        result[member] = xr.DataArray(lookup[grid], dims=("y", "x"), coords={"x": x, "y": y})
    return result
