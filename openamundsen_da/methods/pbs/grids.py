"""Read daily snow states on the fixed setup grid and stream their PBS summaries."""

from __future__ import annotations

from contextlib import contextmanager
from pathlib import Path

import netCDF4
import numpy as np
import pandas as pd
import rasterio
import xarray as xr
from pyproj import CRS

from openamundsen_da.io.model_grids import ModelGridFormat, model_grid_reader
from openamundsen_da.terrain_units import read_terrain_unit_grid, terrain_unit_paths
from openamundsen_da.util.grid_roi import crs_from_netcdf, validate_model_grid
from openamundsen_da.util.roi_grid import SetupGridSpec, read_setup_roi

# Keys match the existing model-grid adapter. SWE in kg m-2 equals mm of liquid water.
FIELDS = {"swe": ("swe_daily", "snow.swe", "mm"), "hs": ("snowdepth_daily", "snow.depth", "m")}
STATISTICS = ("prior_mean", "prior_q05", "prior_q95", "posterior_mean", "posterior_q05", "posterior_q95")


def validate_summary_grids(setup_cfg: dict) -> None:
    """Require one daily instantaneous output per state throughout the window."""
    entries = ((setup_cfg.get("output_data") or {}).get("grids") or {}).get("variables") or []
    for name, state, _ in FIELDS.values():
        matches = [entry for entry in entries if isinstance(entry, dict) and entry.get("name") == name]
        if len(matches) == 1:
            field = matches[0]
            freq = field.get("freq", setup_cfg.get("timestep"))
            try:
                daily = pd.tseries.frequencies.to_offset(freq) == pd.offsets.Day()
            except (TypeError, ValueError):
                daily = False
            if daily and field.get("var") == state and field.get("agg") is None and "dates" not in field:
                continue
        raise ValueError(f"PBS requires daily {state} in output_data.grids.variables "
                         f"with name: {name}, freq: D and no aggregation or date restriction")


def grid_coordinates(spec: SetupGridSpec) -> tuple[np.ndarray, np.ndarray]:
    """Get projected cell centers in model row and column order."""
    x = spec.transform.c + (np.arange(spec.cols) + 0.5) * spec.transform.a
    y = spec.transform.f + (np.arange(spec.rows) + 0.5) * spec.transform.e
    return x, y


@contextmanager
def member_daily_reader(results: Path, fmt: ModelGridFormat, spec: SetupGridSpec, dates: pd.DatetimeIndex):
    """Keep the member NetCDF open across dates or read individual GeoTIFFs on demand."""
    if fmt == ModelGridFormat.GEOTIFF:
        reader = model_grid_reader(fmt)

        def read_tiff(variable, index):
            grid = reader.resolve(results, variable, dates[index])
            with rasterio.open(grid.path) as src:
                validate_model_grid(src.shape, src.transform, src.crs, spec)
                return src.read(1, masked=True, out_dtype="float32").filled(np.nan)

        yield read_tiff
        return

    path = results / "output_grids.nc"
    if next(results.glob("*.tif"), None) is not None:
        raise ValueError(f"Mixed model-grid artifacts in {results} with configured NetCDF output")
    with xr.open_dataset(path) as ds:
        if crs_from_netcdf(ds) != CRS.from_user_input(spec.crs):
            raise ValueError(f"Model NetCDF CRS differs from setup: {path}")
        for dim, expected in zip(("x", "y"), grid_coordinates(spec)):
            if (dim not in ds.coords or ds[dim].shape != expected.shape
                    or not np.allclose(ds[dim], expected, rtol=0, atol=1e-7)):
                raise ValueError(f"Model NetCDF {dim} coordinates differ from setup: {path}")
        fields = {}
        for variable, (name, _, _) in FIELDS.items():
            if name not in ds:
                raise ValueError(f"Missing daily PBS source {name} in {path}")
            field = ds[name]
            dims = [dim for dim in field.dims if dim.startswith("time")]
            if len(dims) != 1 or set(field.dims) != {dims[0], "x", "y"}:
                raise ValueError(f"Invalid daily grid dimensions {field.dims} for {name} in {path}")
            if not pd.DatetimeIndex(ds[dims[0]].values).equals(dates):
                raise ValueError(f"Daily timestamps for {name} differ from PBS window in {path}")
            fields[variable] = field.transpose(dims[0], "y", "x")

        def read_nc(variable, index):
            return fields[variable][index].values

        yield read_nc


@contextmanager
def summary_grid_file(path: Path, spec: SetupGridSpec, dates: pd.DatetimeIndex):
    """Create a CF-georeferenced NetCDF with one compressed map per variable/statistic/day."""
    with netCDF4.Dataset(path, "w") as ds:
        ds.createDimension("time", len(dates))
        time = ds.createVariable("time", "f8", ("time",))
        time.units = f"days since {dates[0]:%Y-%m-%d %H:%M:%S}"
        time.standard_name = "time"
        time[:] = np.arange(len(dates))
        for dim, values in zip(("x", "y"), grid_coordinates(spec)):
            ds.createDimension(dim, len(values))
            coord = ds.createVariable(dim, "f8", (dim,))
            coord[:] = values
            coord.units = "m"
            coord.standard_name = f"projection_{dim}_coordinate"
        crs = ds.createVariable("crs", "i4")
        crs.assignValue(0)
        crs.setncatts(CRS.from_user_input(spec.crs).to_cf())
        ds.Conventions = "CF-1.8"
        for var, (_, _, units) in FIELDS.items():
            for stat in STATISTICS:
                field = ds.createVariable(f"{var}_{stat}", "f4", ("time", "y", "x"),
                                          zlib=True, complevel=2, fill_value=np.float32(np.nan))
                field.units = units
                field.grid_mapping = "crs"
        yield ds


def window_support(setup_dir: Path, project_dir: Path, unit_ids):
    """Read the fixed catchment mask and its spatial weight supports."""
    active, spec = read_setup_roi(setup_dir)
    with rasterio.open(spec.dem_path) as dem:
        active &= np.isfinite(dem.read(1, masked=True, out_dtype="float64").filled(np.nan))
    if not active.any():
        raise ValueError("Empty catchment mask for PBS storage summaries")
    crs = CRS.from_user_input(spec.crs)
    if (not crs.is_projected or not np.isclose(crs.axis_info[0].unit_conversion_factor, 1)
            or spec.transform.b != 0 or spec.transform.d != 0):
        raise ValueError("PBS snow storage requires a projected metre grid aligned with the coordinate axes")
    if list(unit_ids) == [0]:
        unit_grid = np.zeros(active.shape, dtype=np.int32)
    else:
        unit_grid = read_terrain_unit_grid(project_dir)
        with rasterio.open(terrain_unit_paths(project_dir)[0]) as src:
            validate_model_grid(src.shape, src.transform, src.crs, spec)
        if not np.array_equal(unit_grid > 0, active) or set(unit_grid[active]) != set(unit_ids):
            raise ValueError("Final PBS terrain-unit IDs and fixed catchment mask must match the terrain raster")
    return active, unit_grid, spec
