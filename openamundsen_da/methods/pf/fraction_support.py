from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import re

import numpy as np
import pandas as pd
import rasterio
from pyproj import CRS
from rasterio.errors import WindowError
from rasterio.features import geometry_window
from rasterio.warp import Resampling, reproject, transform_bounds
from shapely.geometry import box

from openamundsen_da.methods.pf.pixel_overlap import FractionFootprint, PixelOverlap
from openamundsen_da.util.uncertainty_common import assert_same_grid

from openamundsen_da.core.env import _read_yaml_file
from openamundsen_da.io.paths import abspath_relative_to, find_project_yaml
from openamundsen_da.observer.class_config import load_observation_classes, load_wetsnow_classes
from openamundsen_da.subdomain.manifest import SubdomainManifest
from openamundsen_da.util.config_validators import require_mapping
from openamundsen_da.util.landcover_mask import LandcoverMaskConfig, apply_landcover_mask
from openamundsen_da.util.observation_raster import (
    is_netcdf_path,
    netcdf_band_index_for_token,
    open_netcdf_variable_raster,
)
from openamundsen_da.util.roi_grid import SetupGridSpec, load_setup_roi_mask, read_setup_roi

_GEOTIFF_SUFFIXES = {".tif", ".tiff"}
_NETCDF_SUFFIXES = {".nc", ".nc4", ".netcdf"}

_NETCDF_VARIABLES_BY_OBSERVABLE = {
    "scf": ("fsc", "scf", "snow_cover_fraction", "snowcover"),
    "wet_snow": ("wet_snow", "wet_snow_fraction", "wet_snow_mask", "wetsnow"),
    "wet_snow_line": ("wet_snow", "wet_snow_fraction", "wet_snow_mask", "wetsnow"),
}


@dataclass(frozen=True)
class ObservationSupportMask:
    mask: np.ndarray
    eligible_mask: np.ndarray
    n_valid: int
    n_eligible: int
    coverage_ratio: float
    footprint: FractionFootprint | None = None
    grid_spec: SetupGridSpec | None = None


def _observation_dir(project_dir: Path, *, observable: str, setup_dir: Path) -> Path:
    cfg = require_mapping(_read_yaml_file(find_project_yaml(project_dir)) or {}, path="project")
    obs_cfg = require_mapping(cfg.get("obs"), path="project.obs")
    key = "snowcover" if observable == "scf" else "wetsnow"
    section = require_mapping(obs_cfg.get(key), path=f"project.obs.{key}")
    raw_dir = section.get("dir")
    if raw_dir is None:
        raise ValueError(f"Missing 'obs.{key}.dir' in {find_project_yaml(project_dir)}")
    return Path(abspath_relative_to(setup_dir, Path(str(raw_dir))))


def _split_source_tokens(value: object) -> tuple[str, ...]:
    text = str(value or "").strip()
    if not text:
        return ()
    tokens = [token.strip() for token in re.split(r"[;,]", text) if token.strip()]
    return tuple(sorted(set(tokens)))


def _fallback_observation_dir_for_project(project_dir: Path, *, observable: str) -> Path | None:
    project_resolved = Path(project_dir).resolve()
    for base in project_resolved.parents:
        manifest_path = base / "subdomain_manifest.json"
        if not manifest_path.is_file():
            continue
        try:
            manifest = SubdomainManifest.load(manifest_path)
        except Exception:
            continue
        for sub in manifest.subdomains.values():
            try:
                if Path(sub.project_dir).resolve() != project_resolved:
                    continue
            except Exception:
                continue
            if observable == "scf":
                return Path(manifest.raw_snowcover_dir)
            if observable == "wet_snow":
                return Path(manifest.raw_wetsnow_dir)
            return None
    return None


def _source_path_from_token(obs_dir: Path, token: str, *, fallback_dir: Path | None = None) -> Path:
    source_token = str(token).strip()
    source_name = source_token.split("@", 1)[0]
    source_path = Path(source_name)
    if not source_path.is_absolute():
        source_path = obs_dir / source_path
    if not source_path.is_file() and fallback_dir is not None:
        candidate = Path(fallback_dir) / source_name
        if candidate.is_file():
            source_path = candidate
    if not source_path.is_file():
        raise FileNotFoundError(f"Observation source raster not found: {source_path}")
    if source_path.suffix.lower() not in _GEOTIFF_SUFFIXES | _NETCDF_SUFFIXES:
        raise NotImplementedError(
            f"Observation support masking supports GeoTIFF and NetCDF sources only, got: {source_path.name}"
        )
    return source_path


def _subdataset_variable_name(subdataset: str) -> str:
    return str(subdataset).rsplit(":", 1)[-1].strip().strip('"').strip("'")


def _source_dataset_ref(source_path: Path, *, token: str, observable: str) -> str:
    suffix = source_path.suffix.lower()
    if suffix in _GEOTIFF_SUFFIXES:
        return str(source_path)
    if suffix not in _NETCDF_SUFFIXES:
        raise NotImplementedError(
            f"Observation support masking supports GeoTIFF and NetCDF sources only, got: {source_path.name}"
        )

    preferred_variables = _NETCDF_VARIABLES_BY_OBSERVABLE.get(observable, ())
    token_suffix = str(token).split("@", 1)[1].strip().lower() if "@" in str(token) else ""
    if token_suffix in preferred_variables:
        preferred_variables = (token_suffix,) + tuple(v for v in preferred_variables if v != token_suffix)

    with rasterio.open(source_path) as src:
        subdatasets = tuple(src.subdatasets)
        if src.count > 0:
            return str(source_path)

    if not subdatasets:
        raise ValueError(f"NetCDF observation source has no raster variables: {source_path}")

    for variable in preferred_variables:
        for subdataset in subdatasets:
            if _subdataset_variable_name(subdataset).lower() == variable:
                return subdataset

    available = ", ".join(_subdataset_variable_name(subdataset) for subdataset in subdatasets)
    preferred = ", ".join(preferred_variables) or "<none>"
    raise ValueError(
        f"Could not select NetCDF raster variable for {observable} in {source_path.name}; "
        f"preferred [{preferred}], available [{available}]"
    )


def _netcdf_time_variable(project_dir: Path, *, observable: str) -> str | None:
    cfg = require_mapping(_read_yaml_file(find_project_yaml(project_dir)) or {}, path="project")
    da_cfg = cfg.get("data_assimilation")
    if not isinstance(da_cfg, dict):
        return None
    unc_cfg = da_cfg.get("uncertainty")
    if not isinstance(unc_cfg, dict):
        return None
    key = "scf" if observable == "scf" else "wet_snow"
    obs_unc = unc_cfg.get(key)
    if not isinstance(obs_unc, dict):
        return None
    ingest = obs_unc.get("ingest")
    if not isinstance(ingest, dict):
        return None
    raw = ingest.get("time_variable")
    return str(raw).strip() if raw is not None and str(raw).strip() else None


def _netcdf_variable_from_ref(
    dataset_ref: str,
    *,
    source_path: Path | None = None,
    observable: str | None = None,
) -> str:
    variable = _subdataset_variable_name(dataset_ref)
    if source_path is not None and Path(str(variable)) == Path(source_path):
        variable = ""
    if variable.lower().endswith(tuple(_NETCDF_SUFFIXES)):
        variable = ""
    if not variable and source_path is not None and observable is not None:
        try:
            import xarray as xr
        except Exception as exc:  # pragma: no cover - dependency guard
            raise RuntimeError("xarray is required to infer NetCDF observation variables") from exc
        preferred_variables = _NETCDF_VARIABLES_BY_OBSERVABLE.get(observable, ())
        with xr.open_dataset(source_path) as ds:
            for preferred in preferred_variables:
                if preferred in ds:
                    return preferred
    if not variable:
        raise ValueError(f"Could not determine NetCDF variable from dataset reference: {dataset_ref}")
    return variable


def _scf_valid_pixels(data: np.ndarray, *, nodata: float | int | None, project_dir: Path) -> np.ndarray:
    classes = load_observation_classes(project_dir, obs_key="snowcover")
    valid = np.isfinite(data)
    if nodata is not None and not (isinstance(nodata, float) and np.isnan(nodata)):
        valid &= data != nodata
    valid_classes = set(classes.get("valid", []))
    if valid_classes:
        valid &= np.isin(data, list(valid_classes))
    invalid_classes = set(classes.get("cloud", [])) | set(classes.get("water", [])) | set(classes.get("nodata", []))
    if invalid_classes:
        valid &= ~np.isin(data, list(invalid_classes))
    return valid


def _wet_snow_valid_pixels(data: np.ndarray, *, nodata: float | int | None, project_dir: Path) -> np.ndarray:
    _wet, valid_values, exclude_values = load_wetsnow_classes(project_dir)
    valid = np.isfinite(data)
    if nodata is not None and not (isinstance(nodata, float) and np.isnan(nodata)):
        valid &= data != nodata
    if valid_values:
        valid &= np.isin(data, list(valid_values))
    if exclude_values:
        valid &= ~np.isin(data, list(exclude_values))
    return valid


def _observation_valid_pixels(
    *,
    data: np.ndarray,
    nodata: float | int | None,
    observable: str,
    project_dir: Path,
) -> np.ndarray:
    if observable == "scf":
        return _scf_valid_pixels(data, nodata=nodata, project_dir=project_dir)
    if observable in {"wet_snow", "wet_snow_line"}:
        return _wet_snow_valid_pixels(data, nodata=nodata, project_dir=project_dir)
    raise ValueError(f"Unsupported observable for observation support: {observable}")


def _eligible_model_mask(
    *,
    setup_dir: Path,
    landcover_cfg: LandcoverMaskConfig | None,
    read_only: bool = False,
) -> tuple[np.ndarray, object]:
    if read_only:
        roi_mask, spec = read_setup_roi(setup_dir)
    else:
        roi_mask, spec, _ = load_setup_roi_mask(setup_dir, ensure_grid=True)
    with rasterio.open(spec.dem_path) as dem:
        heights = dem.read(1, masked=True)
        roi_mask = roi_mask & ~np.ma.getmaskarray(heights) & np.isfinite(heights.data)
    arr = np.ma.array(np.ones(roi_mask.shape, dtype=float), mask=~roi_mask, copy=False)
    if landcover_cfg is not None and landcover_cfg.enabled:
        target_crs = CRS.from_user_input(spec.crs) if spec.crs is not None else None
        if target_crs is None:
            raise ValueError(f"Setup grid CRS is missing for {setup_dir}")
        arr, _ = apply_landcover_mask(
            arr,
            transform=spec.transform,
            target_crs=target_crs,
            roi_mask=roi_mask,
            lc_cfg=landcover_cfg,
        )
    eligible = (~np.ma.getmaskarray(arr)) & np.isfinite(np.ma.getdata(arr))
    return eligible, spec


def _source_raster(source_path, token, observable, ingest):
    """Select the configured raster variable and exact acquisition slice."""
    if not is_netcdf_path(source_path):
        return rasterio.open(source_path), 1
    variable_key = "scf_variable" if observable == "scf" else "wet_snow_variable"
    variable = ingest.get(variable_key)
    if not variable:
        ref = _source_dataset_ref(source_path, token=token, observable=observable)
        variable = _netcdf_variable_from_ref(ref, source_path=source_path, observable=observable)
    band = netcdf_band_index_for_token(source_path, token=token, time_variable=ingest.get("time_variable"))
    return open_netcdf_variable_raster(source_path, variable=variable, band_index=band), band


def _uncertainty_grid(src, source_path, project_dir, observable, ingest, band, window, data, lc_cfg):
    if observable == "scf" and ingest.get("uncertainty_source") == "internal":
        from openamundsen_da.observer.snowcover import _compute_internal_uncertainty, _load_uncertainty_ingest_config
        values, mask, _ = _compute_internal_uncertainty(
            data=data, lc_cfg=lc_cfg, template=src, transform=src.window_transform(window),
            uncertainty_cfg=_load_uncertainty_ingest_config(project_dir),
        )
        return np.where(mask, np.nan, values)
    if is_netcdf_path(source_path):
        companion = source_path
        context = open_netcdf_variable_raster(companion, variable=ingest["uncertainty_variable"], band_index=band)
    else:
        companion = source_path.with_name(source_path.stem + "_uncertainty.tif")
        context = rasterio.open(companion)
    with context as unc:
        assert_same_grid(src, unc, left=source_path, right=companion)
        return unc.read(1, window=window, masked=True, out_dtype="float64").filled(np.nan)


def _fraction_footprint(tokens, obs_dir, fallback_dir, spec, eligible, project_dir, observable, lc_cfg, with_uncertainty):
    overlap = PixelOverlap(eligible, spec.transform, spec.crs, mosaic=len(tokens) > 1)
    cfg = _read_yaml_file(find_project_yaml(project_dir)) or {}
    ingest = ((cfg.get("data_assimilation") or {}).get("uncertainty") or {}).get(observable, {}).get("ingest", {})
    optical = observable == "scf"
    classes = load_observation_classes(project_dir, obs_key="snowcover" if optical else "wetsnow")
    wet_classes = [] if optical else load_wetsnow_classes(project_dir)[0]
    bounds = rasterio.transform.array_bounds(*eligible.shape, spec.transform)
    clouds = []
    for token in tokens:
        path = _source_path_from_token(obs_dir, token, fallback_dir=fallback_dir)
        context, band = _source_raster(path, token, observable, ingest)
        with context as src:
            # Read only candidate pixels. Exact intersections determine their contribution.
            source_bounds = transform_bounds(spec.crs, src.crs, *bounds)
            try:
                window = geometry_window(src, [box(*source_bounds)])
            except WindowError:
                continue
            data = src.read(1, window=window, masked=True, out_dtype="float64").filled(np.nan)
            transform = src.window_transform(window)
            valid = _observation_valid_pixels(data=data, nodata=src.nodata, observable=observable, project_dir=project_dir)
            rows, cols = np.nonzero(valid)
            values = data[valid] / 100 if optical else np.isin(data[valid], wet_classes)
            if np.any((values < 0) | (values > 1)):
                raise ValueError(f"Optical snow-cover percentage outside [0,100] in {path}")
            uncertainty = None
            if with_uncertainty and rows.size:
                uncertainty = _uncertainty_grid(
                    src, path, project_dir, observable, ingest, band, window, data, lc_cfg,
                )[valid]
            overlap.add(rows, cols, transform, src.crs, values, uncertainty, cloud=False)
            if optical and classes.get("cloud"):
                rows, cols = np.nonzero(np.isin(data, classes["cloud"]))
                clouds.append((rows, cols, transform, src.crs))
    for rows, cols, transform, crs in clouds:
        overlap.add(rows, cols, transform, crs, None, None, cloud=True)
    return overlap.footprint


def load_observation_support_mask(
    *,
    setup_dir: Path,
    project_dir: Path,
    obs_csv: Path,
    observable: str,
    landcover_cfg: LandcoverMaskConfig | None,
    with_uncertainty: bool = False,
) -> ObservationSupportMask:
    df = pd.read_csv(obs_csv)
    if df.empty:
        raise ValueError(f"Observation CSV has no rows: {obs_csv}")
    row = df.iloc[0]
    return observation_source_support(
        setup_dir=setup_dir, project_dir=project_dir, source=row.get("source"),
        observable=observable, landcover_cfg=landcover_cfg, with_uncertainty=with_uncertainty,
    )


def observation_source_support(
    *, setup_dir: Path, project_dir: Path, source: object, observable: str,
    landcover_cfg: LandcoverMaskConfig | None, read_only: bool = False, with_uncertainty: bool = False,
) -> ObservationSupportMask:
    """Measure observed support on the same eligible grid used by the likelihood."""
    tokens = _split_source_tokens(source)
    if not tokens:
        raise ValueError("Observation CSV missing source token(s)")
    eligible_mask, spec = _eligible_model_mask(
        setup_dir=setup_dir, landcover_cfg=landcover_cfg, read_only=read_only,
    )
    obs_dir = _observation_dir(project_dir, observable=observable, setup_dir=setup_dir)
    fallback_dir = _fallback_observation_dir_for_project(project_dir, observable=observable)

    if observable in {"scf", "wet_snow"}:
        footprint = _fraction_footprint(
            tokens, obs_dir, fallback_dir, spec, eligible_mask, project_dir, observable, landcover_cfg, with_uncertainty,
        )
        mask = footprint.valid_area > 0
        count = int(eligible_mask.sum())
        coverage = footprint.valid_area.sum() / (footprint.cell_area * count) if count else 0.0
        return ObservationSupportMask(mask, eligible_mask, int(mask.sum()), count, float(coverage), footprint, spec)

    # The aspect-wide snow line retains its original model-grid categorical support.
    support_mask = np.zeros(eligible_mask.shape, dtype=bool)
    ingest = {"time_variable": _netcdf_time_variable(project_dir, observable=observable)}
    for token in tokens:
        source_path = _source_path_from_token(obs_dir, token, fallback_dir=fallback_dir)
        src_context, _ = _source_raster(source_path, token, observable, ingest)
        with src_context as src:
            data = src.read(1).astype(float)
            valid_src = _observation_valid_pixels(
                data=data,
                nodata=src.nodata,
                observable=observable,
                project_dir=project_dir,
            ).astype(np.uint8)
            dst = np.zeros(eligible_mask.shape, dtype=np.uint8)
            reproject(
                source=valid_src,
                destination=dst,
                src_transform=src.transform,
                src_crs=src.crs,
                dst_transform=spec.transform,
                dst_crs=spec.crs,
                resampling=Resampling.nearest,
                src_nodata=0,
                dst_nodata=0,
            )
            support_mask |= dst.astype(bool)

    support_mask &= eligible_mask
    n_valid = int(np.count_nonzero(support_mask))
    n_eligible = int(np.count_nonzero(eligible_mask))
    coverage_ratio = float(n_valid) / float(max(1, n_eligible))
    return ObservationSupportMask(
        mask=support_mask,
        eligible_mask=eligible_mask,
        n_valid=n_valid,
        n_eligible=n_eligible,
        coverage_ratio=coverage_ratio,
    )


__all__ = ["ObservationSupportMask", "load_observation_support_mask"]
