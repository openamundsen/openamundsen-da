"""DA output-grid summaries and compact retention helpers."""

from __future__ import annotations

import os
import tempfile
from pathlib import Path
from typing import Iterable, Sequence

import numpy as np
import pandas as pd
import xarray as xr
from loguru import logger

from openamundsen_da.core.env import _read_yaml_file
from openamundsen_da.io.paths import (
    default_results_dir,
    find_project_yaml,
    infer_project_dir,
    list_member_dirs,
    list_steps_sorted,
    read_step_config,
)
from openamundsen_da.util.da_events import AssimilationEvent, load_assimilation_events
from openamundsen_da.util.da_observables import weights_csv_name
from openamundsen_da.util.compact_grid_contract import (
    ANALYSIS_SUMMARY_METRICS,
    DEFAULT_SUMMARY_METRICS,
    configured_compact_grid_metrics,
    expected_compact_data_vars,
)
from openamundsen_da.util.storage_policy import (
    da_summary_grid_scale_factor,
    da_summary_netcdf_encoding,
)
from openamundsen_da.util.terrain_weights import member_weight_grids
from openamundsen_da.methods.pf.weights import load_prior_weights
from openamundsen_da.util.atomic import durable_replace

_DEFAULT_SUMMARY_METRICS = DEFAULT_SUMMARY_METRICS
_ANALYSIS_SUMMARY_METRICS = ANALYSIS_SUMMARY_METRICS


def output_retention_mode(project_dir: Path) -> str:
    """Return the explicit or mode-specific output-retention policy."""
    project_yaml = find_project_yaml(project_dir)
    cfg = _read_yaml_file(project_yaml) or {}
    run_mode = str(cfg.get("run_mode", "")).strip().lower()
    default_mode = "full" if run_mode == "subdomain" else "compact"
    da_cfg = cfg.get("data_assimilation") or {}
    if da_cfg.get("method") == "particle_batch_smoother":
        default_mode = "full"
    out_cfg = da_cfg.get("output") or {}
    mode = str(out_cfg.get("retention", default_mode)).strip().lower()
    if mode not in {"compact", "full"}:
        raise ValueError(
            "data_assimilation.output.retention must be 'compact' or 'full' "
            f"in {project_yaml}, got {mode!r}"
        )
    return mode


def _configured_grid_metrics(project_dir: Path | None) -> dict[str, set[str]] | None:
    """Return configured compact output grid variables/metrics, or None for legacy all-output behavior."""
    if project_dir is None:
        return None
    try:
        cfg = _read_yaml_file(find_project_yaml(project_dir)) or {}
    except Exception:
        return None
    return configured_compact_grid_metrics(cfg)


def _validate_compact_grid_sources(
    *,
    open_loop_nc: Path,
    member_ncs: Sequence[Path],
    grid_metrics: dict[str, set[str]],
) -> None:
    """Require every configured compact source in the open loop and members."""

    required = sorted(grid_metrics)
    errors: list[str] = []
    reference_shapes: dict[str, tuple[tuple[str, ...], tuple[int, ...]]] = {}

    if not open_loop_nc.is_file():
        errors.append(f"missing open-loop NetCDF: {open_loop_nc}")
    else:
        with xr.open_dataset(open_loop_nc) as dataset:
            for variable in required:
                if variable not in dataset.data_vars:
                    errors.append(f"{open_loop_nc}: missing configured variable {variable!r}")
                    continue
                data = dataset[variable]
                if "y" not in data.dims or "x" not in data.dims:
                    errors.append(
                        f"{open_loop_nc}: configured variable {variable!r} must have x/y dimensions; "
                        f"got {tuple(data.dims)}"
                    )
                    continue
                reference_shapes[variable] = (
                    tuple(str(dim) for dim in data.dims),
                    tuple(int(size) for size in data.shape),
                )

    for member_nc in member_ncs:
        if not member_nc.is_file():
            errors.append(f"missing member NetCDF: {member_nc}")
            continue
        with xr.open_dataset(member_nc) as dataset:
            for variable in required:
                if variable not in dataset.data_vars:
                    errors.append(f"{member_nc}: missing configured variable {variable!r}")
                    continue
                data = dataset[variable]
                if "y" not in data.dims or "x" not in data.dims:
                    errors.append(
                        f"{member_nc}: configured variable {variable!r} must have x/y dimensions; "
                        f"got {tuple(data.dims)}"
                    )
                    continue
                reference = reference_shapes.get(variable)
                current = (
                    tuple(str(dim) for dim in data.dims),
                    tuple(int(size) for size in data.shape),
                )
                if reference is not None and current != reference:
                    errors.append(
                        f"{member_nc}: configured variable {variable!r} dimensions/shape "
                        f"{current} do not match open loop {reference}"
                    )

    if errors:
        raise ValueError("Compact DA grid source validation failed:\n- " + "\n- ".join(errors))


def _validate_compact_dataset_contract(
    dataset: xr.Dataset,
    *,
    grid_metrics: dict[str, set[str]],
    source: Path | str,
) -> None:
    """Require all configured metric-variable pairs in a compact dataset."""

    missing = sorted(expected_compact_data_vars(grid_metrics) - set(dataset.data_vars))
    if missing:
        raise ValueError(
            f"Compact DA grid output validation failed for {source}: missing configured "
            "metric-variable(s): "
            + ", ".join(missing)
        )


def validate_compact_output_file(*, project_dir: Path, output_nc: Path) -> None:
    """Validate one compact NetCDF against its project's explicit output contract."""

    grid_metrics = _configured_grid_metrics(Path(project_dir))
    if grid_metrics is None:
        return
    output_nc = Path(output_nc)
    if not output_nc.is_file():
        raise FileNotFoundError(f"Configured compact DA grid output is missing: {output_nc}")
    with xr.open_dataset(output_nc) as dataset:
        _validate_compact_dataset_contract(
            dataset,
            grid_metrics=grid_metrics,
            source=output_nc,
        )


def _as_nan_array(da: xr.DataArray) -> np.ndarray:
    arr = np.asarray(da.values, dtype=np.float64)
    fill = da.attrs.get("_FillValue", np.nan)
    if not (isinstance(fill, float) and np.isnan(fill)):
        arr = np.where(arr == fill, np.nan, arr)
    return arr


def _member_id_from_output_nc(path: Path) -> str:
    """Return member directory name for a member results/output_grids.nc path."""
    path = Path(path)
    if path.parent.name == "results":
        return path.parent.parent.name
    stem = path.stem
    marker = "_output_grids"
    if marker in stem:
        return stem.split(marker, maxsplit=1)[0]
    return stem


def _normalize_time_index(values: object) -> tuple[pd.Timestamp, ...]:
    return tuple(pd.Timestamp(value).normalize() for value in pd.to_datetime(values))


def _time_index_by_date(ds: xr.Dataset, da: xr.DataArray) -> tuple[int | None, dict[pd.Timestamp, int]]:
    """Return the single time axis and normalized-date index for a grid variable."""
    time_dims = [dim for dim in da.dims if "time" in str(dim).lower()]
    if len(time_dims) != 1:
        return None, {}
    time_dim = time_dims[0]
    if time_dim not in ds.coords:
        return None, {}
    try:
        dates = _normalize_time_index(ds[time_dim].values)
    except Exception:
        return None, {}
    return da.get_axis_num(time_dim), {date: idx for idx, date in enumerate(dates)}


def _aligned_grid_weight(field, variable: xr.DataArray, dims, shape):
    """Align terrain weights to the model's coordinate order, including layer/time axes."""
    if np.isscalar(field):
        return field
    aligned = field.sel(x=variable.x, y=variable.y)
    spatial_dims = [dim for dim in dims if dim in ("y", "x")]
    aligned = aligned.transpose(*spatial_dims)
    broadcast_shape = [shape[i] if dim in spatial_dims else 1 for i, dim in enumerate(dims)]
    return np.broadcast_to(aligned.values.reshape(broadcast_shape), shape)


def _analysis_mean_for_time(
    *,
    var_name: str,
    member_files: Sequence[Path],
    weights: pd.Series,
    shape: tuple[int, ...],
    time_axis: int,
    time_idx: int,
) -> np.ndarray:
    """Compute weighted member mean for one variable/time slice."""
    slicer = [slice(None)] * len(shape)
    slicer[time_axis] = time_idx
    target = tuple(slicer)
    slice_shape = tuple(size for axis, size in enumerate(shape) if axis != time_axis)
    weighted_sum = np.zeros(slice_shape, dtype=np.float64)
    weight_sum = np.zeros(slice_shape, dtype=np.float64)
    matched = 0

    for nc_path in member_files:
        member_id = _member_id_from_output_nc(nc_path)
        if member_id not in weights:
            continue
        weight = weights[member_id]
        if np.isscalar(weight) and (not np.isfinite(weight) or weight <= 0.0):
            continue
        with xr.open_dataset(nc_path) as ds_m:
            if var_name not in ds_m.data_vars:
                continue
            da_m = ds_m[var_name]
            if tuple(int(s) for s in da_m.shape) != shape:
                continue
            arr = _as_nan_array(da_m)[target]
            weight = _aligned_grid_weight(weight, da_m, [d for i, d in enumerate(da_m.dims) if i != time_axis], arr.shape)
        valid = np.isfinite(arr) & (weight > 0)
        if not np.any(valid):
            continue
        selected = weight if np.isscalar(weight) else weight[valid]
        weighted_sum[valid] += arr[valid] * selected
        weight_sum[valid] += selected
        matched += 1

    if matched == 0:
        logger.warning("Analysis mean skipped for {}: no weighted member grids matched", var_name)
    out = np.full(slice_shape, np.nan, dtype=np.float64)
    np.divide(weighted_sum, weight_sum, out=out, where=weight_sum > 0.0)
    return out


def _analysis_arrays(
    *,
    var_name: str,
    ds_ol: xr.Dataset,
    da_ol: xr.DataArray,
    member_files: Sequence[Path],
    arr_mean: np.ndarray,
    analysis_weights: dict[pd.Timestamp, pd.Series],
    write_analysis_fields: bool,
) -> tuple[np.ndarray, np.ndarray] | None:
    if not write_analysis_fields:
        return None
    shape = tuple(int(s) for s in da_ol.shape)
    time_axis, index_by_date = _time_index_by_date(ds_ol, da_ol)
    if time_axis is None:
        return None

    analysis_mean = np.full(shape, np.nan, dtype=np.float64)
    analysis_increment = np.full(shape, np.nan, dtype=np.float64)
    for date, weights in sorted(analysis_weights.items()):
        idx = index_by_date.get(pd.Timestamp(date).normalize())
        if idx is None:
            continue
        slicer = [slice(None)] * len(shape)
        slicer[time_axis] = idx
        target = tuple(slicer)
        weighted_mean = _analysis_mean_for_time(
            var_name=var_name,
            member_files=member_files,
            weights=weights,
            shape=shape,
            time_axis=time_axis,
            time_idx=idx,
        )
        analysis_mean[target] = weighted_mean
        analysis_increment[target] = weighted_mean - arr_mean[target]

    return analysis_mean, analysis_increment


def _build_da_output_dataset(
    *,
    open_loop_nc: Path,
    member_ncs: Sequence[Path],
    analysis_weights: dict[pd.Timestamp, pd.Series] | None = None,
    propagation_weights: pd.Series | None = None,
    write_analysis_fields: bool = False,
    grid_metrics: dict[str, set[str]] | None = None,
) -> xr.Dataset | None:
    """Build compact DA summary grids for one step from open-loop + members."""
    if not open_loop_nc.is_file():
        if grid_metrics is not None:
            raise ValueError(f"Compact DA grid source validation failed:\n- missing open-loop NetCDF: {open_loop_nc}")
        logger.warning("DA output summary skipped: open_loop NetCDF not found at {}", open_loop_nc)
        return None
    requested_member_files = [Path(path) for path in member_ncs]
    member_files = [path for path in requested_member_files if path.is_file()]
    if grid_metrics is not None:
        _validate_compact_grid_sources(
            open_loop_nc=Path(open_loop_nc),
            member_ncs=requested_member_files,
            grid_metrics=grid_metrics,
        )
    if not member_files:
        logger.warning("DA output summary skipped: no member NetCDF files provided")
        return None

    member_ids = [_member_id_from_output_nc(path) for path in member_files]
    if propagation_weights is None:
        member_weights = pd.Series(
            np.full(len(member_files), 1.0 / len(member_files)),
            index=member_ids,
            dtype=float,
        )
        propagation_weighting = "uniform"
    elif isinstance(propagation_weights, dict):
        member_weights = propagation_weights
        propagation_weighting = "terrain_unit_prior_ledger"
    else:
        member_weights = pd.to_numeric(propagation_weights, errors="raise").reindex(member_ids)
        if member_weights.isna().any() or (member_weights < 0.0).any():
            raise ValueError("Propagation weights must align to every member and be finite non-negative values")
        total_member_weight = float(member_weights.sum())
        if not np.isfinite(total_member_weight) or total_member_weight <= 0.0:
            raise ValueError("Propagation weights must have a positive finite sum")
        member_weights = member_weights.astype(float) / total_member_weight
        propagation_weighting = "pf_prior_ledger"

    active_grid = sum(member_weights.values()) > 0 if isinstance(member_weights, dict) else None
    with xr.open_dataset(open_loop_nc) as ds_ol:
        out_vars: dict[str, xr.DataArray] = {}
        n_members = int(len(member_files))
        grid_var_names = []
        for var_name, da_ol in ds_ol.data_vars.items():
            if "y" not in da_ol.dims or "x" not in da_ol.dims:
                continue
            if grid_metrics is not None and var_name not in grid_metrics:
                continue
            metrics = (
                set(grid_metrics.get(var_name) or ())
                if grid_metrics is not None
                else set(_DEFAULT_SUMMARY_METRICS) | set(_ANALYSIS_SUMMARY_METRICS)
            )
            grid_var_names.append(var_name)
            shape = tuple(int(s) for s in da_ol.shape)
            arr_sum = np.zeros(shape, dtype=np.float64)
            arr_sum_sq = np.zeros(shape, dtype=np.float64)
            arr_weight_sum = np.zeros(shape, dtype=np.float64)
            active = _aligned_grid_weight(active_grid, da_ol, da_ol.dims, shape) if active_grid is not None else None
            arr_min = np.full(shape, np.nan, dtype=np.float64)
            arr_max = np.full(shape, np.nan, dtype=np.float64)

            for nc_path in member_files:
                member_id = _member_id_from_output_nc(nc_path)
                member_weight = member_weights[member_id]
                if np.isscalar(member_weight) and member_weight <= 0.0:
                    continue
                with xr.open_dataset(nc_path) as ds_m:
                    if var_name not in ds_m.data_vars:
                        logger.warning("Variable {} missing in {}", var_name, nc_path)
                        continue
                    da_m = ds_m[var_name]
                    if tuple(int(s) for s in da_m.shape) != shape:
                        logger.warning(
                            "Variable {} shape mismatch for {} (expected {}, got {})",
                            var_name,
                            nc_path,
                            shape,
                            tuple(int(s) for s in da_m.shape),
                        )
                        continue
                    arr = _as_nan_array(da_m)
                    member_weight = _aligned_grid_weight(member_weight, da_m, da_m.dims, arr.shape)
                    extrema = np.where(active, arr, np.nan) if active is not None else arr
                    arr_min = np.fmin(arr_min, extrema)
                    arr_max = np.fmax(arr_max, extrema)
                    valid = np.isfinite(arr) & (member_weight > 0)
                    if not np.any(valid):
                        continue
                    if not np.isscalar(member_weight):
                        member_weight = member_weight[valid]
                    arr_sum[valid] += arr[valid] * member_weight
                    arr_sum_sq[valid] += arr[valid] * arr[valid] * member_weight
                    arr_weight_sum[valid] += member_weight

            with np.errstate(invalid="ignore", divide="ignore"):
                arr_mean = np.full(shape, np.nan, dtype=np.float64)
                np.divide(arr_sum, arr_weight_sum, out=arr_mean, where=arr_weight_sum > 0)
                arr_second_moment = np.full(shape, np.nan, dtype=np.float64)
                np.divide(
                    arr_sum_sq,
                    arr_weight_sum,
                    out=arr_second_moment,
                    where=arr_weight_sum > 0,
                )
                arr_var = arr_second_moment - (arr_mean * arr_mean)
            arr_mean = np.where(arr_weight_sum > 0, arr_mean, np.nan)
            arr_var = np.where(arr_weight_sum > 0, arr_var, np.nan)
            arr_var = np.where(arr_var < 0, 0.0, arr_var)
            arr_std = np.sqrt(arr_var)
            arr_ol = _as_nan_array(da_ol)
            # Propagation departure from the deterministic control.
            arr_inc = arr_mean - arr_ol
            analysis = _analysis_arrays(
                var_name=var_name,
                ds_ol=ds_ol,
                da_ol=da_ol,
                member_files=member_files,
                arr_mean=arr_mean,
                analysis_weights=analysis_weights or {},
                write_analysis_fields=write_analysis_fields,
            )

            dims = da_ol.dims
            coords = {d: ds_ol.coords[d] for d in dims if d in ds_ol.coords}
            base_attrs = dict(da_ol.attrs) if da_ol.attrs is not None else {}
            created_names: list[str] = []
            metric_specs = {
                "open_loop": (arr_ol, "Deterministic control without assimilation"),
                "ens_mean": (arr_mean, "Weighted propagation ensemble mean"),
                "ens_std": (arr_std, "Weighted propagation ensemble standard deviation"),
                "ens_min": (arr_min, "Propagation ensemble minimum"),
                "ens_max": (arr_max, "Propagation ensemble maximum"),
                "increment": (arr_inc, "Propagation ensemble mean minus deterministic control"),
            }
            for metric_name in _DEFAULT_SUMMARY_METRICS:
                if metric_name not in metrics:
                    continue
                values, description = metric_specs[metric_name]
                out_name = f"{metric_name}_{var_name}"
                out_vars[out_name] = xr.DataArray(
                    values.astype(np.float32),
                    dims=dims,
                    coords=coords,
                    attrs={
                        **base_attrs,
                        "summary_metric": metric_name,
                        "description": description,
                    },
                )
                created_names.append(out_name)
            if analysis is not None:
                arr_analysis_mean, arr_analysis_increment = analysis
                analysis_specs = {
                    "analysis_mean": (arr_analysis_mean, "Event-weighted posterior ensemble mean at assimilation date"),
                    "analysis_increment": (
                        arr_analysis_increment,
                        "Event-weighted posterior ensemble mean minus prior ensemble mean",
                    ),
                }
                for metric_name in _ANALYSIS_SUMMARY_METRICS:
                    if metric_name not in metrics:
                        continue
                    values, description = analysis_specs[metric_name]
                    out_name = f"{metric_name}_{var_name}"
                    out_vars[out_name] = xr.DataArray(
                        values.astype(np.float32),
                        dims=dims,
                        coords=coords,
                        attrs={
                            **base_attrs,
                            "summary_metric": metric_name,
                            "description": description,
                        },
                    )
                    created_names.append(out_name)
        if not out_vars:
            logger.warning("DA output summary skipped: no grid variables with x/y dims in {}", open_loop_nc)
            return None

        summary_variables = [
            metric
            for metric in (*_DEFAULT_SUMMARY_METRICS, *_ANALYSIS_SUMMARY_METRICS)
            if any(name.startswith(f"{metric}_") for name in out_vars)
        ]
        has_analysis_fields = any(name.startswith("analysis_mean_") for name in out_vars)
        attrs = {
            **(dict(ds_ol.attrs) if ds_ol.attrs is not None else {}),
            "da_output_version": "2",
            "source_open_loop_nc": str(open_loop_nc),
            "source_member_count": str(n_members),
            "source_member_weighting": propagation_weighting,
            "source_grid_variables": ",".join(grid_var_names),
            "summary_variables": ",".join(summary_variables),
            "increment_definition": "increment_<var> = ens_mean_<var> - open_loop_<var>",
        }
        if has_analysis_fields:
            attrs["analysis_increment_definition"] = "analysis_increment_<var> = analysis_mean_<var> - ens_mean_<var>"

        out_ds = xr.Dataset(
            data_vars=out_vars,
            coords=ds_ol.coords,
            attrs=attrs,
        )
        if grid_metrics is not None:
            _validate_compact_dataset_contract(
                out_ds,
                grid_metrics=grid_metrics,
                source="in-memory compact step dataset",
            )
        return out_ds


def _sort_and_unique_along_dim(da: xr.DataArray, dim: str) -> xr.DataArray:
    """Sort DataArray by dim and drop duplicate coordinate labels along dim."""
    if dim not in da.dims or dim not in da.coords:
        return da
    out = da.sortby(dim)
    coord_vals = out[dim].values
    _, first_idx = np.unique(coord_vals, return_index=True)
    if len(first_idx) == len(coord_vals):
        return out
    keep = np.sort(first_idx)
    return out.isel({dim: keep})


def _combine_step_summaries(step_summaries: Sequence[xr.Dataset]) -> xr.Dataset:
    """Combine per-step DA summaries into one full-project summary dataset."""
    if not step_summaries:
        raise ValueError("No step summaries provided")

    first = step_summaries[0]
    combined_vars: dict[str, xr.DataArray] = {}
    var_names = sorted({name for ds in step_summaries for name in ds.data_vars})

    for var_name in var_names:
        arrays = [ds[var_name] for ds in step_summaries if var_name in ds.data_vars]
        if not arrays:
            continue
        if len(arrays) == 1:
            combined_vars[var_name] = arrays[0]
            continue

        time_dims = [dim for dim in arrays[0].dims if "time" in dim.lower()]
        if not time_dims:
            combined_vars[var_name] = arrays[-1]
            continue

        time_dim = time_dims[0]
        merged = xr.concat(
            arrays,
            dim=time_dim,
            join="outer",
            compat="override",
            coords="minimal",
        )
        combined_vars[var_name] = _sort_and_unique_along_dim(merged, time_dim)

    merged_ds = xr.Dataset(
        data_vars=combined_vars,
        attrs={**(dict(first.attrs) if first.attrs is not None else {})},
    )

    # Re-attach scalar/non-time coordinates (e.g. crs) and concatenate time-dependent
    # auxiliary coordinates (e.g. time bounds) where possible.
    coord_names = sorted({name for ds in step_summaries for name in ds.coords})
    for coord_name in coord_names:
        if coord_name in merged_ds.coords:
            continue
        coord_arrays = [ds.coords[coord_name] for ds in step_summaries if coord_name in ds.coords]
        if not coord_arrays:
            continue
        if len(coord_arrays) == 1:
            merged_ds = merged_ds.assign_coords({coord_name: coord_arrays[0]})
            continue
        time_dims = [dim for dim in coord_arrays[0].dims if "time" in dim.lower()]
        if len(time_dims) == 1:
            time_dim = time_dims[0]
            merged_coord = xr.concat(
                coord_arrays,
                dim=time_dim,
                join="outer",
                compat="override",
                coords="minimal",
            )
            merged_ds = merged_ds.assign_coords({coord_name: _sort_and_unique_along_dim(merged_coord, time_dim)})
        else:
            merged_ds = merged_ds.assign_coords({coord_name: coord_arrays[0]})

    return merged_ds


def _validate_da_dataset_against_expected(path: Path, expected: xr.Dataset) -> None:
    """Require exact schema/coordinates and encoding-tolerant scientific values."""
    with xr.open_dataset(path) as retained:
        if set(retained.data_vars) != set(expected.data_vars):
            raise ValueError(f"Atomic DA grid validation found data-variable mismatch in {path}")
        if set(retained.coords) != set(expected.coords) or dict(retained.sizes) != dict(expected.sizes):
            raise ValueError(f"Atomic DA grid validation found coordinate/dimension mismatch in {path}")
        for name in expected.coords:
            source_coord = expected.coords[name]
            written_coord = retained.coords[name]
            if tuple(written_coord.dims) != tuple(source_coord.dims):
                raise ValueError(f"Atomic DA grid validation found coordinate dimensions changed for {name}")
            source_values = np.asarray(source_coord.values)
            written_values = np.asarray(written_coord.values)
            if not np.array_equal(source_values, written_values, equal_nan=True):
                raise ValueError(f"Atomic DA grid validation found coordinate values changed for {name}")
            if (
                "time" in name.lower()
                and written_coord.ndim == 1
                and tuple(written_coord.dims) == (name,)
            ):
                index = pd.Index(written_values)
                if not index.is_unique or not index.is_monotonic_increasing:
                    raise ValueError(f"Atomic DA grid validation requires unique ordered {name}")
        for name in expected.data_vars:
            source_array = expected[name]
            written_array = retained[name]
            if tuple(written_array.dims) != tuple(source_array.dims):
                raise ValueError(f"Atomic DA grid validation found dimensions changed for {name}")
            if written_array.attrs.get("units") != source_array.attrs.get("units"):
                raise ValueError(f"Atomic DA grid validation found units changed for {name}")
            source = np.asarray(source_array.values, dtype=float)
            written = np.asarray(written_array.values, dtype=float)
            if not np.array_equal(np.isfinite(source), np.isfinite(written)):
                raise ValueError(f"Atomic DA grid validation found invalid values for {name} in {path}")
            scale = da_summary_grid_scale_factor(name)
            tolerance = float(scale) / 2.0 + 1e-7 if scale is not None else 1e-5
            if not np.allclose(source, written, rtol=1e-6, atol=tolerance, equal_nan=True):
                raise ValueError(f"Atomic DA grid validation found changed values for {name} in {path}")


def _write_da_dataset_atomic(dataset: xr.Dataset, output_nc: Path) -> Path:
    """Write and validate a crash-durable same-directory NetCDF."""
    output_nc = Path(output_nc)
    output_nc.parent.mkdir(parents=True, exist_ok=True)
    fd, temp_name = tempfile.mkstemp(
        dir=output_nc.parent,
        prefix=f".{output_nc.name}.",
        suffix=".tmp.nc",
    )
    os.close(fd)
    temp = Path(temp_name)
    try:
        dataset.to_netcdf(temp, mode="w", encoding=da_summary_netcdf_encoding(dataset))
        _validate_da_dataset_against_expected(temp, dataset)
        durable_replace(temp, output_nc)
    finally:
        temp.unlink(missing_ok=True)
    return output_nc


def write_da_output_grids(
    *,
    open_loop_nc: Path,
    member_ncs: Sequence[Path],
    output_nc: Path,
) -> Path | None:
    """Write compact DA summary grids into a single NetCDF file."""
    out_ds = _build_da_output_dataset(
        open_loop_nc=open_loop_nc,
        member_ncs=member_ncs,
    )
    if out_ds is None:
        return None
    _write_da_dataset_atomic(out_ds, output_nc)
    logger.info("Wrote DA output summary NetCDF {}", output_nc)
    return output_nc


def _step_event_weights(step_dir: Path, events: Sequence[AssimilationEvent]) -> dict[pd.Timestamp, pd.Series]:
    """Load normalized member weights for assimilation events inside one step."""
    try:
        cfg = read_step_config(step_dir) or {}
        start = pd.Timestamp(cfg["start_date"]).normalize()
        end = pd.Timestamp(cfg["end_date"]).normalize()
    except Exception as exc:
        logger.warning("Analysis increment skipped for {}: could not read step dates ({})", step_dir, exc)
        return {}

    weights_by_date: dict[pd.Timestamp, pd.Series] = {}
    for event in events:
        event_date = pd.Timestamp(event.date).normalize()
        if not (start <= event_date <= end):
            continue
        weights_path = Path(step_dir) / "assim" / weights_csv_name(event.variable, event_date.to_pydatetime())
        if not weights_path.is_file():
            logger.warning("Analysis increment skipped for {}: weights CSV not found at {}", event_date.date(), weights_path)
            continue
        try:
            df = pd.read_csv(weights_path)
        except Exception as exc:
            logger.warning("Analysis increment skipped for {}: could not read {} ({})", event_date.date(), weights_path, exc)
            continue
        if "member_id" not in df.columns or "weight" not in df.columns:
            logger.warning("Analysis increment skipped for {}: {} must contain member_id and weight columns", event_date.date(), weights_path)
            continue
        working = df[["member_id", "weight"]].copy()
        working["member_id"] = working["member_id"].astype(str).str.strip()
        working["weight"] = pd.to_numeric(working["weight"], errors="coerce")
        working = working.loc[(working["member_id"] != "") & np.isfinite(working["weight"]) & (working["weight"] >= 0.0)]
        if working.empty:
            logger.warning("Analysis increment skipped for {}: no finite non-negative weights in {}", event_date.date(), weights_path)
            continue
        weights = working.groupby("member_id")["weight"].sum()
        total = float(weights.sum())
        if not np.isfinite(total) or total <= 0.0:
            logger.warning("Analysis increment skipped for {}: weights sum is not positive in {}", event_date.date(), weights_path)
            continue
        if event_date in weights_by_date:
            logger.warning(
                "Multiple assimilation events found for {}; using weights from {} for compact analysis fields",
                event_date.date(),
                weights_path,
            )
        weights_by_date[event_date] = weights.astype(float) / total
    return weights_by_date


def _load_project_assimilation_events(project_dir: Path) -> list[AssimilationEvent]:
    try:
        return load_assimilation_events(project_dir)
    except Exception as exc:
        logger.warning("Analysis increment fields skipped: could not load assimilation events for {} ({})", project_dir, exc)
        return []


def _build_project_da_output_dataset(step_dirs: Sequence[Path]) -> xr.Dataset | None:
    """Build the canonical project compact grid dataset from raw member grids."""
    step_summaries: list[xr.Dataset] = []
    used_steps: list[str] = []
    project_dir: Path | None = None
    if step_dirs:
        try:
            project_dir = infer_project_dir(step_dirs[0])
        except Exception as exc:
            logger.warning("Analysis increment fields skipped: could not infer project directory from {} ({})", step_dirs[0], exc)
    events = _load_project_assimilation_events(project_dir) if project_dir is not None else []
    project_cfg = (_read_yaml_file(find_project_yaml(project_dir)) or {}) if project_dir else {}
    da = project_cfg.get("data_assimilation") or {}
    grid_metrics = configured_compact_grid_metrics(project_cfg)

    for step_dir in step_dirs:
        prior_root = Path(step_dir) / "ensembles" / "prior"
        open_loop_nc = default_results_dir(prior_root / "open_loop") / "output_grids.nc"
        member_ncs = [
            default_results_dir(p) / "output_grids.nc"
            for p in sorted(prior_root.glob("member_*"))
            if p.is_dir()
        ]
        if da.get("spatial_mode") == "semi_distributed":
            members = [_member_id_from_output_nc(path) for path in member_ncs]
            propagation_weights = member_weight_grids(step_dir, members, posterior=False)
            analysis_weights = {}
            if step_dir != step_dirs[-1]:
                event = events[len(step_summaries)]
                analysis_weights[pd.Timestamp(event.date)] = member_weight_grids(step_dir, members, posterior=True)
        else:
            analysis_weights = _step_event_weights(Path(step_dir), events) if events else {}
            propagation_ledger = load_prior_weights(
                Path(step_dir),
                [_member_id_from_output_nc(path) for path in member_ncs],
            )
            propagation_weights = propagation_ledger.set_index("member_id")["weight"]
        ds = _build_da_output_dataset(
            open_loop_nc=open_loop_nc,
            member_ncs=member_ncs,
            analysis_weights=analysis_weights,
            propagation_weights=propagation_weights,
            write_analysis_fields=bool(events),
            grid_metrics=grid_metrics,
        )
        if ds is None:
            continue
        step_summaries.append(ds)
        used_steps.append(Path(step_dir).name)

    if not step_summaries:
        logger.warning("DA output summary skipped: no valid step summaries found")
        return None

    combined = _combine_step_summaries(step_summaries)
    if da.get("method") == "ensemble_open_loop":
        combined.attrs["source_member_weighting"] = "uniform_no_assimilation"
    combined.attrs.update(
        {
            "source_step_count": str(len(step_summaries)),
            "source_steps": ",".join(used_steps),
        }
    )
    if grid_metrics is not None:
        _validate_compact_dataset_contract(
            combined,
            grid_metrics=grid_metrics,
            source="in-memory compact project dataset",
        )
    return combined


def write_project_da_output_grids(
    *,
    step_dirs: Sequence[Path],
    output_nc: Path,
) -> Path | None:
    """Write one compact DA summary NetCDF spanning all available project steps."""
    combined = _build_project_da_output_dataset(step_dirs)
    if combined is None:
        return None
    _write_da_dataset_atomic(combined, output_nc)
    project_dir: Path | None = None
    if step_dirs:
        try:
            project_dir = infer_project_dir(step_dirs[0])
        except FileNotFoundError:
            project_dir = None
    if project_dir is not None:
        validate_compact_output_file(project_dir=project_dir, output_nc=output_nc)
    step_count = combined.attrs.get("source_step_count", "0")
    logger.info("Wrote DA output summary NetCDF {} ({} step(s))", output_nc, step_count)
    return output_nc


def validate_project_da_output_grids(
    project_dir: str | Path,
    *,
    output_nc: str | Path | None = None,
) -> Path:
    """Require the canonical compact contract and raw scientific equivalence."""
    project_dir = Path(project_dir).resolve()
    output = (
        Path(output_nc)
        if output_nc is not None
        else project_dir / "results" / "grids" / "da_output_grids.nc"
    )
    validate_compact_output_file(project_dir=project_dir, output_nc=output)
    configured = _configured_grid_metrics(project_dir)
    project_cfg = _read_yaml_file(find_project_yaml(project_dir)) or {}
    try:
        ensemble_size = int(project_cfg["data_assimilation"]["prior_forcing"]["ensemble_size"])
    except (KeyError, TypeError, ValueError) as exc:
        raise ValueError(
            "Cannot validate compact grid completeness without "
            "data_assimilation.prior_forcing.ensemble_size"
        ) from exc
    steps = list_steps_sorted(project_dir)
    if not steps:
        raise ValueError(f"Cannot validate compact grids without prepared steps: {project_dir}")
    for step in steps:
        prior = step / "ensembles" / "prior"
        roots = [
            prior / "open_loop",
            *(prior / f"member_{index:03d}" for index in range(1, ensemble_size + 1)),
        ]
        actual_members = [member.name for member in list_member_dirs(step / "ensembles", "prior")]
        expected_members = [root.name for root in roots[1:]]
        if actual_members != expected_members:
            raise ValueError(
                f"Raw grid member identities differ in {step}: {actual_members} != {expected_members}"
            )
        files = [default_results_dir(root) / "output_grids.nc" for root in roots]
        missing_files = [path for path in files if not path.is_file()]
        if missing_files:
            raise FileNotFoundError(f"Raw member grid required for completeness is missing: {missing_files[0]}")
        with xr.open_dataset(files[0]) as reference:
            variables = configured or {
                name: set(_DEFAULT_SUMMARY_METRICS)
                for name, array in reference.data_vars.items()
                if {"y", "x"}.issubset(array.dims)
            }
            for source_name in variables:
                if source_name not in reference:
                    raise ValueError(f"Configured compact grid source {source_name!r} is missing in {files[0]}")
        for path in files[1:]:
            with xr.open_dataset(path) as member:
                for source_name in variables:
                    if source_name not in member:
                        raise ValueError(f"Grid source {source_name!r} is missing in member output {path}")
    expected = _build_project_da_output_dataset(steps)
    if expected is None:
        raise ValueError(f"Cannot rebuild expected compact grid dataset for {project_dir}")
    _validate_da_dataset_against_expected(output, expected)
    return output


def delete_files(paths: Iterable[Path]) -> tuple[int, int]:
    """Delete files best-effort, returning (count, bytes_freed)."""
    deleted = 0
    bytes_freed = 0
    seen: set[Path] = set()
    for p in paths:
        path = Path(p)
        if path in seen or not path.is_file():
            continue
        seen.add(path)
        try:
            size = path.stat().st_size
        except Exception:
            size = 0
        try:
            path.unlink()
            deleted += 1
            bytes_freed += size
        except Exception as exc:
            logger.warning("Could not delete {}: {}", path, exc)
    return deleted, bytes_freed


def collect_project_grid_artifacts(project_dir: Path) -> list[Path]:
    """Collect step-level grid artifacts for compact retention cleanup."""
    project_dir = Path(project_dir)
    patterns = (
        "steps/step_*/ensembles/prior/member_*/results/output_grids*.nc",
        "steps/step_*/ensembles/prior/open_loop/results/output_grids*.nc",
        "steps/step_*/ensembles/prior/member_*/results/**/*.tif",
        "steps/step_*/ensembles/prior/open_loop/results/**/*.tif",
        "steps/step_*/ensembles/posterior/member_*/results/output_grids*.nc",
        "steps/step_*/ensembles/posterior/member_*/results/**/*.tif",
    )
    files: list[Path] = []
    seen: set[Path] = set()
    for patt in patterns:
        for path in project_dir.glob(patt):
            if path.is_file() and path not in seen:
                files.append(path)
                seen.add(path)
    return files


def collect_subdomain_grid_artifacts(project_dir: Path) -> list[Path]:
    """Collect sub-domain step-level grid artifacts for compact retention."""
    project_dir = Path(project_dir)
    patterns = (
        "subdomains/*/projects/*/steps/step_*/ensembles/prior/member_*/results/output_grids*.nc",
        "subdomains/*/projects/*/steps/step_*/ensembles/prior/open_loop/results/output_grids*.nc",
        "subdomains/*/projects/*/steps/step_*/ensembles/prior/member_*/results/**/*.tif",
        "subdomains/*/projects/*/steps/step_*/ensembles/prior/open_loop/results/**/*.tif",
        "subdomains/*/projects/*/steps/step_*/ensembles/posterior/member_*/results/output_grids*.nc",
        "subdomains/*/projects/*/steps/step_*/ensembles/posterior/member_*/results/**/*.tif",
    )
    files: list[Path] = []
    seen: set[Path] = set()
    for patt in patterns:
        for path in project_dir.glob(patt):
            if path.is_file() and path not in seen:
                files.append(path)
                seen.add(path)
    return files
