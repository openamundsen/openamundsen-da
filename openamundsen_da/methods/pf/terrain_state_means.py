"""Instantaneous snow-state means over the active cells of each terrain unit."""

from __future__ import annotations

from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
import rasterio

from openamundsen_da.core.config import merge_configs
from openamundsen_da.io.model_grids import ModelGridFormat, model_grid_reader
from openamundsen_da.io.paths import (
    default_results_dir, find_project_yaml, find_setup_yaml, infer_project_dir,
    infer_setup_dir_from_project, list_member_dirs, read_step_config,
)
from openamundsen_da.util.grid_roi import validate_model_grid
from openamundsen_da.util.roi_grid import SetupGridSpec, resolve_setup_grid_spec
from openamundsen_da.util.yaml_utils import read_yaml_mapping


def validate_terrain_state_outputs(grids: dict) -> None:
    """Require both physical model fields as named, instantaneous gridded outputs."""
    variables = grids.get("variables") or []
    for field, name in (("snow.swe", "swe_instantaneous"), ("snow.depth", "snowdepth_instantaneous")):
        matches = [v for v in variables if isinstance(v, dict) and v.get("name") == name]
        if len(matches) != 1 or matches[0].get("var") != field or matches[0].get("agg") is not None:
            raise ValueError(
                f"Terrain state spread requires exactly one output_data.grids.variables entry with "
                f"var: {field}, name: {name} and no aggregation."
            )


def terrain_unit_forecasts(
    members: list[Path], date: datetime, spec: SetupGridSpec, unit_grid: np.ndarray,
    grid_format: ModelGridFormat, variable: str,
) -> pd.DataFrame:
    """Average each fixed footprint. An invalid cell makes the unit/member mean missing."""
    if grid_format == ModelGridFormat.GEOTIFF and (date.second or date.microsecond):
        raise ValueError(f"GeoTIFF model grids cannot resolve a subminute event at {date}")
    reader = model_grid_reader(grid_format)
    active = unit_grid > 0
    units, inverse, counts = np.unique(unit_grid[active], return_inverse=True, return_counts=True)
    means = {}
    for member in members:
        grid_slice = reader.resolve(default_results_dir(member), variable, date)
        path = grid_slice.path
        if grid_slice.kind == "netcdf":
            path = f'NETCDF:"{path}":{grid_slice.nc_var}'
        with rasterio.open(path) as src:
            if src.crs is None:
                raise ValueError(f"Model grid has no CRS: {path}")
            validate_model_grid(src.shape, src.transform, src.crs, spec)
            values = src.read(grid_slice.band, masked=True)[active].astype(float).filled(np.nan)
        values[~np.isfinite(values) | (values < 0)] = np.nan
        means[member.name] = np.bincount(inverse, weights=values) / counts
    return pd.DataFrame(means, index=units)


def read_terrain_state_means(
    step_dir: Path, analysis: pd.DataFrame, *, analysis_time: datetime, unit_grid: np.ndarray,
) -> pd.DataFrame:
    """Read each original particle at the operator's model time on every unit's full footprint.

    openAMUNDSEN reports snow.swe in kg per square metre (equivalent to mm of
    water) and snow.depth in metres. Both fields must be finite and nonnegative
    on the same active cells for all members.
    """
    project = infer_project_dir(step_dir)
    setup = infer_setup_dir_from_project(project)
    model_cfg = merge_configs(
        read_yaml_mapping(find_setup_yaml(setup)), read_yaml_mapping(find_project_yaml(project)),
        read_step_config(step_dir),
    )
    grids = (model_cfg.get("output_data") or {}).get("grids") or {}
    validate_terrain_state_outputs(grids)
    grid_format = ModelGridFormat(grids["format"])
    spec = resolve_setup_grid_spec(setup)
    if (unit_grid.shape != (spec.rows, spec.cols) or unit_grid.dtype.kind not in "iu"
            or (unit_grid < 0).any() or not (unit_grid > 0).any()):
        raise ValueError("Terrain units must be a nonnegative integer grid matching the setup with active cells")

    members = list_member_dirs(step_dir / "ensembles", "prior")
    units = np.unique(unit_grid[unit_grid > 0])
    keys = ["unit_id", "member_id"]
    expected = pd.MultiIndex.from_product([units, [member.name for member in members]], names=keys)
    actual = pd.MultiIndex.from_frame(analysis[keys])
    if not members or not actual.is_unique or len(actual) != len(expected) or not expected.isin(actual).all():
        raise ValueError(f"Terrain analysis must contain one row per active unit and original prior member: {step_dir}")

    result = expected.to_frame(index=False)
    for variable, column in (("swe_instantaneous", "swe_mm"), ("hs_instantaneous", "snow_depth_m")):
        means = terrain_unit_forecasts(members, analysis_time, spec, unit_grid, grid_format, variable)
        result[column] = means.to_numpy().ravel()
        invalid = result[column].isna()
        if invalid.any():
            unit, member = result.loc[invalid, keys].iloc[0]
            raise ValueError(
                f"Invalid {variable} on the active footprint of unit {unit}, {member}, "
                f"at {analysis_time} in {step_dir}"
            )
    return result
