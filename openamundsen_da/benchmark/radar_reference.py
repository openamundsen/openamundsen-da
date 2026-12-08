"""Read reserved radar acquisitions as binary wet-snow references on the model grid."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import rasterio
import xarray as xr
from pyproj import CRS

from openamundsen_da.benchmark.withheld_inputs import Request
from openamundsen_da.io.paths import find_project_yaml, infer_setup_dir_from_project
from openamundsen_da.manifests import hash_json, sha256_file
from openamundsen_da.methods.pbs.grids import grid_coordinates
from openamundsen_da.methods.pf.fraction_support import (
    _eligible_model_mask,
    _netcdf_variable_from_ref,
    _source_dataset_ref,
    _source_path_from_token,
    _split_source_tokens,
)
from openamundsen_da.methods.wet_snow.area import project_wet_snow_classes
from openamundsen_da.observer.class_config import load_wetsnow_classes
from openamundsen_da.util.landcover_mask import resolve_landcover_mask
from openamundsen_da.util.observation_raster import is_netcdf_path, open_netcdf_variable_raster
from openamundsen_da.util.observation_time import parse_utc_timestamp, resolve_acquisition_time
from openamundsen_da.util.roi_grid import discover_setup_roi_vector
from openamundsen_da.util.yaml_utils import read_yaml_mapping


def _netcdf_slice(path: Path, token: str, ingest: dict, request: Request):
    variable = ingest.get("wet_snow_variable")
    if not variable:
        ref = _source_dataset_ref(path, token=token, observable="wet_snow")
        variable = _netcdf_variable_from_ref(ref, source_path=path, observable="wet_snow")
    time_name = ingest.get("time_variable", "time")
    with xr.open_dataset(path) as ds:
        field = ds[variable]
        for axis in ("x", "y"):
            if axis not in ds.coords or ds[axis].dims != (axis,):
                raise ValueError(f"Expected a rectilinear radar coordinate {axis} in {path}")
            spacing = np.diff(np.asarray(ds[axis], dtype=float))
            if not spacing.size or not np.isfinite(spacing).all() or spacing[0] == 0 or not np.allclose(spacing, spacing[0]):
                raise ValueError(f"Radar coordinate {axis} must have uniform, nonzero spacing in {path}")
        extra = set(field.dims) - {"y", "x"}
        if time_name not in ds and not extra and "@" not in token:
            return open_netcdf_variable_raster(path, variable=variable), None
        if time_name not in ds or ds[time_name].ndim != 1 or extra != set(ds[time_name].dims):
            raise ValueError(f"No acquisition time coordinate for {variable} in {path}")
        times = pd.DatetimeIndex(ds[time_name].values)
        if not times.is_unique:
            raise ValueError(f"Duplicate acquisition time in {path}")
        index = times.get_indexer([pd.Timestamp(request.acquired).tz_convert(None)])[0]
        if index < 0:
            raise ValueError(f"Radar acquisition time mismatch in {path}")
        if len(times) > 1 and "@" not in token:
            raise ValueError(f"A multi-acquisition radar source requires a file@timestamp identifier: {path}")
        if "@" in token and parse_utc_timestamp(token.split("@", 1)[1], field="radar source timestamp") != request.acquired:
            raise ValueError(f"Radar source token does not match the requested acquisition: {token}")
        return open_netcdf_variable_raster(path, variable=variable, band_index=int(index + 1)), times[index]


def _verified_digest(path: Path, setup: Path, inputs: dict[str, str]) -> str:
    relative = path.resolve().relative_to(setup).as_posix()
    digest = sha256_file(path)
    if inputs.get(relative) != digest:
        raise ValueError(f"Radar reference input differs from the completed run inventory: {path}")
    return digest


def radar_reference_scenes(project_dir: Path, requests: list[Request], *, inputs: dict[str, str]) -> xr.Dataset:
    """Classify the timestamp-verified source tiles using project masks and model-cell centers."""
    setup = infer_setup_dir_from_project(project_dir)
    config = read_yaml_mapping(find_project_yaml(project_dir), error_cls=ValueError)
    product = config["obs"]["wetsnow"]
    directory = setup / product["dir"]
    manifest = setup / product["acquisition_manifest"] if product.get("acquisition_manifest") else None
    if manifest is not None:
        _verified_digest(manifest, setup, inputs)
    ingest = config["data_assimilation"].get("uncertainty", {}).get("wet_snow", {}).get("ingest", {})
    wet_codes, valid_codes, excluded = load_wetsnow_classes(project_dir)
    landcover = resolve_landcover_mask(setup, project_dir)
    eligible, spec = _eligible_model_mask(setup_dir=setup, landcover_cfg=landcover, read_only=True)
    _verified_digest(spec.dem_path, setup, inputs)
    if landcover.path is not None:
        _verified_digest(landcover.path, setup, inputs)
    if spec.roi_grid_path.is_file() or spec.roi_grid_path.relative_to(setup).as_posix() in inputs:
        _verified_digest(spec.roi_grid_path, setup, inputs)
    else:
        roi = discover_setup_roi_vector(setup)
        if roi is None:
            raise ValueError(f"No recorded ROI for radar verification in {setup}")
        for path in roi.parent.glob(roi.stem + ".*"):
            _verified_digest(path, setup, inputs)
    if spec.transform.b or spec.transform.d:
        raise ValueError("Radar verification requires a rectilinear model grid")
    fields, digests = [], []
    for request in requests:
        scene = np.full(eligible.shape, np.nan, dtype="float32")
        inventory = {}
        for token in _split_source_tokens(request.source):
            path = _source_path_from_token(directory, token)
            inventory[token] = _verified_digest(path, setup, inputs)
            companions = (path.with_suffix(".json"), *(Path(str(path) + suffix)
                          for suffix in (".json", ".aux.json", ".aux.xml", ".msk")))
            for companion in companions:
                if companion.exists() or companion.relative_to(setup).as_posix() in inputs:
                    _verified_digest(companion, setup, inputs)
            cf_time = None
            if is_netcdf_path(path):
                raster, cf_time = _netcdf_slice(path, token, ingest, request)
            else:
                if "@" in token:
                    raise ValueError(f"Unexpected slice selector on radar GeoTIFF: {token}")
                raster = rasterio.open(path)
            with raster as src:
                if src.count != 1:
                    raise ValueError(f"Expected a single radar classification band for {token}")
                acquisition = resolve_acquisition_time(
                    source_path=path, product=product["product_tag"], observation_date=request.acquired.date(),
                    cf_time=cf_time, filename_parser=product.get("filename_time_parser"), manifest_path=manifest,
                )
                if (acquisition.source == "midnight_fallback" or acquisition.quality == "fallback_midnight"
                        or acquisition.value != request.acquired):
                    raise ValueError(f"Radar acquisition time mismatch for {token}: {acquisition.value}")
                valid, wet = project_wet_snow_classes(
                    src, 1, spec, eligible, wet_values=wet_codes, valid_values=valid_codes, exclude_values=excluded,
                )
            if np.any(valid & np.isfinite(scene) & (scene != wet)):
                raise ValueError(f"Conflicting valid wet-snow classes on overlapping radar tiles for {request.source}")
            scene[valid] = wet[valid]
        if not inventory:
            raise ValueError("Missing radar source ID")
        fields.append(scene)
        digests.append(next(iter(inventory.values())) if len(inventory) == 1 else hash_json(inventory))

    x, y = grid_coordinates(spec)
    times = pd.DatetimeIndex([r.acquired for r in requests]).tz_convert(None)
    dims = ("time", "y", "x")
    attrs = {"grid_mapping": "crs", "units": "1"}
    crs = CRS.from_user_input(spec.crs)
    dataset = xr.Dataset(
        data_vars={
            "wet_snow": (dims, np.stack(fields), attrs),
            "valid": (dims, np.isfinite(fields).astype("uint8"), attrs),
            "eligible": (("y", "x"), eligible.astype("uint8"), attrs),
            "source_id": ("time", [r.source for r in requests]),
            "reference_sha256": ("time", digests),
            "crs": ((), 0, crs.to_cf()),
        },
        coords={"time": times, "x": x, "y": y},
    )
    dataset.time.attrs.update(timezone="UTC", standard_name="time")
    for axis in crs.cs_to_cf():
        dataset[axis["axis"].lower()].attrs.update(axis)
    return dataset
