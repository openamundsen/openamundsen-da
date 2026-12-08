"""Retain ensemble classification probabilities at requested verification times."""

from __future__ import annotations

import hashlib
import json
import subprocess
from datetime import UTC, datetime, timedelta
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np
import pandas as pd
import rasterio
import xarray as xr
from pyproj import CRS

from openamundsen_da import __version__
from openamundsen_da.benchmark.optical_reference import optical_model_operator
from openamundsen_da.benchmark.wet_probability_operator import wet_member_grid, wet_snow_operator_attrs
from openamundsen_da.core.config import merge_configs
from openamundsen_da.io.model_grids import configured_model_grid_format, configured_snow_layer_count
from openamundsen_da.io.paths import (
    default_results_dir,
    find_project_yaml,
    find_setup_yaml,
    list_member_dirs,
    list_steps_sorted,
    member_dir_for_index,
    member_run_manifest_path,
    project_results_root,
    read_step_config,
)
from openamundsen_da.manifests import load_manifest, sha256_file
from openamundsen_da.methods.daily_aoi_series import step_start_end
from openamundsen_da.methods.h_of_x.model_scf import compute_model_scf_grid
from openamundsen_da.methods.observation_evidence import support_member_index
from openamundsen_da.methods.pbs.grids import grid_coordinates
from openamundsen_da.methods.pbs.windows import window_root
from openamundsen_da.methods.pf.terrain_analysis import load_terrain_prior
from openamundsen_da.methods.pf.weights import load_prior_weights, prior_weight_paths
from openamundsen_da.terrain_units import read_terrain_unit_grid, terrain_unit_paths
from openamundsen_da.util.atomic import durable_replace
from openamundsen_da.util.grid_roi import validate_model_grid
from openamundsen_da.util.landcover_mask import resolve_landcover_mask
from openamundsen_da.util.observation_time import (
    load_model_clock_config,
    model_timezone,
)
from openamundsen_da.util.roi_grid import (
    ensure_setup_roi_vector,
    resolve_setup_grid_spec,
)
from openamundsen_da.util.verification_times import SNOW_PRESENCE, VERIFICATION_FIELDS
from openamundsen_da.util.yaml_utils import read_yaml_mapping


def verification_probability_path(project_dir: Path, model_time: datetime, *, field: str = SNOW_PRESENCE) -> Path:
    """Return one stable path per naive model-clock instant."""
    if field not in VERIFICATION_FIELDS:
        raise ValueError(f"Unknown verification field: {field!r}")
    if model_time.tzinfo is not None:
        raise ValueError("Verification model_time must be a naive model-clock datetime")
    name = model_time.isoformat(timespec="auto").replace("-", "").replace(":", "")
    return project_results_root(project_dir) / "verification" / field / f"{name}.nc"


def _source_commit() -> str:
    root = Path(__file__).resolve().parents[2]
    if (root / ".git").exists():
        try:
            return subprocess.check_output(
                ["git", "-C", str(root), "rev-parse", "HEAD"], text=True, stderr=subprocess.DEVNULL,
            ).strip()
        except (OSError, subprocess.CalledProcessError):
            pass
    try:
        from openamundsen_da._version import __commit_id__
    except ImportError:
        return "unknown"
    return __commit_id__ or "unknown"


def _unassimilated(da):
    # Older standalone verification exports used an explicit empty event list.
    return da.get("method") == "ensemble_open_loop" or (
        da.get("method") != "particle_batch_smoother" and da.get("assimilation_events") == []
    )


def _smoothing_weights(project_dir, step_dir, index):
    directory = window_root(project_dir) / step_dir.name
    manifest_path = directory / "analysis_manifest.json"
    weights_path = directory / "weights.csv"
    manifest = load_manifest(manifest_path)
    if manifest is None:
        raise FileNotFoundError(f"Missing PBS window analysis: {manifest_path}")
    hashes = manifest.get("sha256")
    if (manifest.get("pbs_analysis_version") != 1 or not isinstance(hashes, dict)
            or hashes.get("weights.csv") != sha256_file(weights_path)):
        raise ValueError(f"Invalid PBS weight ledger: {weights_path}")
    weights = pd.read_csv(weights_path).set_index(["unit_id", "member_id"])["weight"]
    if not weights.index.is_unique or len(weights) != len(index) or not index.isin(weights.index).all():
        raise ValueError(f"PBS weights must contain exactly the verification supports and members: {weights_path}")
    return weights.loc[index].to_numpy(dtype=float), sha256_file(manifest_path)


def _verification_weights(project_dir, step_dir, previous, member_ids, spec, da):
    shape = (spec.rows, spec.cols)
    spatial = da.get("spatial_mode") == "semi_distributed"
    if spatial:
        grid = read_terrain_unit_grid(project_dir)
        with rasterio.open(terrain_unit_paths(project_dir)[0]) as src:
            validate_model_grid(src.shape, src.transform, src.crs, spec)
        units = np.unique(grid[grid > 0])
        lookup = np.searchsorted(np.concatenate(([0], units)), grid)
    else:
        units = np.array([1])
        lookup = np.ones(shape, dtype=np.intp)
    if da.get("method") == "particle_batch_smoother":
        index = support_member_index(units if spatial else None, member_ids)
        weights, digest = _smoothing_weights(project_dir, step_dir, index)
        weights = weights.reshape(len(units), len(member_ids))
        basis = "terrain_window_final" if spatial else "domain_window_final"
    elif _unassimilated(da):
        basis = "uniform_no_assimilation"
        weights = np.full((len(units), len(member_ids)), 1.0 / len(member_ids))
        digest = None
    elif spatial:
        index = support_member_index(units, member_ids)
        frame, digest = load_terrain_prior(step_dir, previous, index)
        weights = frame["next_weight"].to_numpy().reshape(len(units), len(member_ids))
        basis = "terrain_window_entry"
    else:
        frame = load_prior_weights(step_dir, member_ids)
        weights = frame["weight"].to_numpy()[None, :]
        digest = sha256_file(prior_weight_paths(step_dir)[1])
        basis = "domain_window_entry"
    if (not np.isfinite(weights).all() or (weights < 0).any()
            or not np.allclose(weights.sum(axis=1), 1.0, atol=1e-12, rtol=0)):
        raise ValueError(f"Invalid verification probability weights in {step_dir}")
    return lookup, np.pad(weights, ((1, 0), (0, 0))), basis, digest


def write_verification_probability(
    setup_dir: Path, project_dir: Path, step_dir: Path, model_time: datetime, observation_times: tuple[datetime, ...],
    *, field: str = SNOW_PRESENCE,
) -> Path:
    """Reduce members on the model grid using PF window-entry or final PBS smoothing weights."""
    path = verification_probability_path(project_dir, model_time, field=field)
    if not observation_times or any(t.utcoffset() != timedelta(0) for t in observation_times):
        raise ValueError("Verification requires at least one timezone-aware UTC observation time")
    requested = sorted({t.astimezone(UTC).isoformat() for t in observation_times})
    project_yaml = find_project_yaml(project_dir)
    project = read_yaml_mapping(project_yaml, error_cls=ValueError)
    da = project["data_assimilation"]
    steps = list_steps_sorted(project_dir)
    position = steps.index(step_dir)
    start, end = step_start_end(step_dir)
    if position == 0 and start != datetime.fromisoformat(str(project["start_date"])):
        raise ValueError(f"First verification window differs from project start in {step_dir}")
    if _unassimilated(da) and (len(steps) != 1 or end != datetime.fromisoformat(str(project["end_date"]))):
        raise ValueError("An unassimilated reference must span the project in one propagation window")
    clock = load_model_clock_config(setup_dir)
    if not start <= model_time <= end or (model_time - start) % clock.timestep:
        raise ValueError(f"Verification model time {model_time} is outside the model grid in {step_dir}")
    model_utc = pd.Timestamp(model_time).tz_localize(model_timezone(clock.timezone)).tz_convert("UTC")
    members = list_member_dirs(step_dir / "ensembles", "prior")
    ids = [m.name for m in members]
    expected_ids = {member_dir_for_index(step_dir, i).name for i in range(1, int(da["prior_forcing"]["ensemble_size"]) + 1)}
    if not members or set(ids) != expected_ids:
        raise ValueError(f"Verification requires every configured ensemble member in {step_dir}")
    spec = resolve_setup_grid_spec(setup_dir)
    previous = steps[position - 1] if position else None
    lookup, weights, basis, ledger_digest = _verification_weights(project_dir, step_dir, previous, ids, spec, da)
    if field == SNOW_PRESENCE:
        method, variable, params = optical_model_operator(project_dir)
        operator = {"model_hs_threshold_m": float(params.h0)}
        long_name = "Ensemble probability of snow depth above threshold"
    else:
        operator = wet_snow_operator_attrs(project_dir)
        fmt = configured_model_grid_format(setup_dir)
        setup = read_yaml_mapping(find_setup_yaml(setup_dir), error_cls=ValueError)
        layer_count = configured_snow_layer_count(merge_configs(setup, project, read_step_config(step_dir)))
        long_name = "Ensemble probability of model-classified wet snow"
    roi = ensure_setup_roi_vector(setup_dir)
    landcover = resolve_landcover_mask(setup_dir, project_dir)
    probability = np.zeros(lookup.shape)
    valid = lookup > 0
    member_inputs = {}
    for j, member in enumerate(members):
        results = default_results_dir(member)
        if field == SNOW_PRESENCE:
            binary = compute_model_scf_grid(
                setup_dir=setup_dir, project_dir=project_dir, results_dir=results,
                aoi_path=roi, landcover_cfg=landcover, date=model_time, method=method, variable=variable,
                params=params, expected_grid=spec,
            )
        else:
            binary = wet_member_grid(results, model_time, roi, landcover, spec, fmt, operator, layer_count)
        valid &= np.isfinite(binary)
        probability += binary * weights[lookup, j]
        run_manifest = member_run_manifest_path(member)
        member_inputs[member.name] = {
            field.removesuffix("_probability") + "_sha256": hashlib.sha256(binary.astype("<f8").tobytes()).hexdigest(),
            "member_run_sha256": sha256_file(run_manifest) if run_manifest.exists() else None,
        }
    probability = np.where(valid, np.clip(probability, 0, 1), np.nan)
    crs = CRS.from_user_input(spec.crs)
    if spec.transform.b or spec.transform.d or len(crs.cs_to_cf()) != 2:
        raise ValueError("Verification NetCDF requires a rectilinear model grid with two spatial axes")
    x, y = grid_coordinates(spec)
    coords = {"time": [model_utc.tz_localize(None).to_datetime64()], "x": x, "y": y}
    dataset = xr.Dataset({field: (("time", "y", "x"), probability[None, :, :])}, coords=coords)
    dataset[field].attrs.update(units="1", grid_mapping="crs", long_name=long_name)
    dataset.time.attrs.update(standard_name="time", timezone="UTC")
    for axis in crs.cs_to_cf():
        dataset[axis["axis"].lower()].attrs.update(axis)
    dataset["crs"] = xr.DataArray(0, attrs=crs.to_cf())
    dataset.crs.attrs.update(spatial_ref=crs.to_wkt(), GeoTransform=" ".join(map(str, spec.transform.to_gdal())))
    terrain_map = terrain_unit_paths(project_dir)[0] if da.get("spatial_mode") == "semi_distributed" else None
    initial_forcing = steps[0] / "assim" / "prior_forcing_manifest.json"
    dataset.attrs.update(
        Conventions="CF-1.8", project=project_dir.name, step=step_dir.name,
        window_start=start.isoformat(), window_end=end.isoformat(),
        terrain_mapping_sha256=sha256_file(terrain_map) if terrain_map else "",
        model_time=model_time.isoformat(), model_time_utc=model_utc.isoformat(),
        observation_times_utc=json.dumps(requested), **operator,
        weight_basis=basis, member_count=len(ids), member_inputs=json.dumps(member_inputs, sort_keys=True),
        weight_manifest_sha256=ledger_digest or "", project_config_sha256=sha256_file(project_yaml),
        setup_config_sha256=sha256_file(find_setup_yaml(setup_dir)),
        initial_forcing_manifest_sha256=sha256_file(initial_forcing) if initial_forcing.exists() else "",
        software_version=__version__, export_commit=_source_commit(), exporter_sha256=sha256_file(Path(__file__)),
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=path.parent, delete=False) as stream:
        temp = Path(stream.name)
    try:
        dataset.to_netcdf(temp, engine="netcdf4", encoding={field: {"zlib": True, "complevel": 2}})
        return durable_replace(temp, path)
    finally:
        temp.unlink(missing_ok=True)
