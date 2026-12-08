"""Apply the configured wet-snow operator to one instantaneous member state."""
from __future__ import annotations

from datetime import datetime
from pathlib import Path

import numpy as np
import rasterio
import xarray as xr
from pyproj import CRS

from openamundsen_da.io.model_grids import ModelGridFormat, model_grid_reader
from openamundsen_da.methods.pbs.grids import grid_coordinates
from openamundsen_da.methods.wet_snow.classify import (
    CLASSIFICATION_METHOD_FRACTION,
    DEFAULT_MIN_DEPTH_MM,
    DEFAULT_WATER_DENSITY_KG_M3,
    classify_wet_snow_arrays,
    load_wet_snow_classification_config,
)
from openamundsen_da.util.grid_roi import crs_from_netcdf, read_grid_slice_roi_masked_array, validate_model_grid
from openamundsen_da.util.landcover_mask import LandcoverMaskConfig
from openamundsen_da.util.roi_grid import SetupGridSpec

_LWC = "liquid_water_content_instantaneous"


def wet_snow_operator_attrs(project_dir: Path) -> dict:
    """Describe the exact model wet-snow classification shared by export and scoring."""
    config = load_wet_snow_classification_config(project_dir)
    if config.method == CLASSIFICATION_METHOD_FRACTION:
        threshold = {"classification_threshold_percent": config.threshold_percent}
    else:
        threshold = {"liquid_water_amount_threshold_mm": config.liquid_water_amount_threshold_mm}
    if not np.isfinite(next(iter(threshold.values()))):
        raise ValueError(f"Wet-snow classification requires a finite threshold in {project_dir}")
    return {"classification_method": config.method, **threshold, "min_depth_m": DEFAULT_MIN_DEPTH_MM / 1000,
            "water_density_kg_m3": DEFAULT_WATER_DENSITY_KG_M3}


def _liquid_water_at(
    results_dir: Path, date: datetime, fmt: ModelGridFormat, spec: SetupGridSpec, layer_count: int,
) -> list[np.ndarray]:
    """Read only layers at this instant, in the same model grid order as snow depth."""
    if fmt == ModelGridFormat.GEOTIFF:
        suffix = f"_{date:%Y-%m-%dT%H%M}.tif"
        layers = [results_dir / f"{_LWC}_{index}{suffix}" for index in range(layer_count)]
        if set(results_dir.glob(f"{_LWC}_*{suffix}")) != set(layers):
            raise ValueError(f"Expected {layer_count} instantaneous liquid-water layers at {date} in {results_dir}")
        arrays = []
        for path in layers:
            with rasterio.open(path) as src:
                validate_model_grid(src.shape, src.transform, src.crs, spec)
                if src.count != 1:
                    raise ValueError(f"Expected a single liquid-water layer in {path}")
                arrays.append(src.read(1, masked=True, out_dtype="float32").filled(np.nan))
        return arrays

    path = results_dir / "output_grids.nc"
    with xr.open_dataset(path) as ds:
        if crs_from_netcdf(ds) != CRS.from_user_input(spec.crs):
            raise ValueError(f"Model NetCDF CRS differs from setup: {path}")
        for dim, expected in zip(("x", "y"), grid_coordinates(spec), strict=True):
            if ds[dim].shape != expected.shape or not np.allclose(ds[dim], expected, rtol=0, atol=1e-7):
                raise ValueError(f"Model NetCDF {dim} coordinates differ from setup: {path}")
        if _LWC not in ds:
            raise ValueError(f"Missing {_LWC} in {path}")
        water = ds[_LWC]
        times = [d for d in water.dims if d.startswith("time")]
        if len(times) != 1 or set(water.dims) != {times[0], "snow_layer", "y", "x"} or water.sizes["snow_layer"] != layer_count:
            raise ValueError(f"Invalid instantaneous liquid-water dimensions in {path}: {water.dims}")
        indices = np.flatnonzero(ds[times[0]].values == np.datetime64(date))
        if len(indices) != 1:
            raise ValueError(f"Expected exactly one liquid-water timestamp at {date} in {path}")
        return list(water.isel({times[0]: int(indices[0])}).transpose("snow_layer", "y", "x").values)


def wet_member_grid(
    results_dir: Path, model_time: datetime, roi: Path, landcover: LandcoverMaskConfig,
    spec: SetupGridSpec, fmt: ModelGridFormat, attrs: dict, layer_count: int,
) -> np.ndarray:
    """Return one member's wet classification within the project footprint."""
    depth_slice = model_grid_reader(fmt).resolve(results_dir, "hs_instantaneous", model_time)
    depth = read_grid_slice_roi_masked_array(depth_slice, roi, landcover_cfg=landcover, expected_grid=spec)
    layers = _liquid_water_at(results_dir, model_time, fmt, spec, layer_count)
    wet, _ = classify_wet_snow_arrays(
        depth.astype("float32").filled(np.nan), layers, depth_nodata=None,
        threshold_frac=attrs.get("classification_threshold_percent", np.nan) / 100.,
        classification_method=attrs["classification_method"],
        liquid_water_amount_threshold_mm=attrs.get("liquid_water_amount_threshold_mm", np.nan),
    )
    return np.where(wet <= 1, wet, np.nan)
