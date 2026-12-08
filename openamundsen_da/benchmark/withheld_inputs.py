"""Read acquisition-matched references and retained ensemble probabilities."""

from __future__ import annotations

import json
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
import xarray as xr
from pyproj import CRS

from openamundsen_da.benchmark.verification_probability import verification_probability_path
from openamundsen_da.benchmark.wet_probability_operator import wet_snow_operator_attrs
from openamundsen_da.core.forcing_persistence import pf_forcing_mode, validate_forcing_persistence
from openamundsen_da.core.random_walk import WalkConfig
from openamundsen_da.io.paths import find_project_yaml, find_setup_yaml, find_step_yaml, list_steps_sorted, read_step_config
from openamundsen_da.manifests import inventory_digest, load_manifest, project_run_manifest_path, sha256_file
from openamundsen_da.planner.validation import planner_input_paths, reviewed_schedule
from openamundsen_da.terrain_units import terrain_unit_paths
from openamundsen_da.util.da_events import AssimilationEvent, load_assimilation_schedule
from openamundsen_da.util.observation_time import model_timezone, parse_model_timestep, parse_utc_timestamp
from openamundsen_da.util.verification_times import SNOW_PRESENCE, WET_SNOW, matched_verification_times
from openamundsen_da.util.yaml_utils import read_yaml_mapping


PROBABILITY_FIELDS = {"scf": SNOW_PRESENCE, "wet_snow": WET_SNOW}


@dataclass(frozen=True)
class Request:
    """Identify one reserved observation and its model-clock match."""

    source: str
    acquired: datetime
    model_time: datetime
    model_utc: datetime
    threshold: float | None


def read_requests(path: Path, winter: str, variable: str) -> list[Request]:
    """Select the complete dated cohort for one winter in the request table."""
    table = pd.read_csv(path, dtype=str, keep_default_na=False)
    required = {"winter", "source_id", "observation_time_utc", "model_time_local", "model_time_utc"}
    if variable == "scf":
        required.add("snow_depth_gt_m")
    if missing := required - set(table):
        raise ValueError(f"{path} lacks request columns {sorted(missing)}")
    selected = table[table.winter == winter]
    if "variable" in table:
        selected = selected[selected.variable == variable]
    requests = [
        Request(row.source_id.strip(), parse_utc_timestamp(row.observation_time_utc, field="observation_time_utc"),
                datetime.fromisoformat(row.model_time_local), parse_utc_timestamp(row.model_time_utc, field="model_time_utc"),
                float(row.snow_depth_gt_m) if variable == "scf" else None)
        for row in selected.itertuples()
    ]
    if not requests or any(
        not r.source or r.model_time.tzinfo is not None or (r.threshold is not None and not np.isfinite(r.threshold))
        for r in requests
    ):
        raise ValueError(f"Missing or invalid verification request for winter {winter!r}")
    if len({r.source for r in requests}) != len(requests) or len({r.acquired for r in requests}) != len(requests):
        raise ValueError(f"Duplicate acquisition or source in winter {winter!r}")
    return sorted(requests, key=lambda r: r.acquired)


@dataclass(frozen=True)
class Run:
    """Provenance and propagation windows needed for a paired comparison."""

    project: Path
    basis: str
    method: str
    attrs: dict
    pairing: dict
    events: list[AssimilationEvent]
    windows: dict
    inputs: dict
    outputs: dict


def _overlaps(event: AssimilationEvent, request: Request, related_variables: set[str]) -> bool:
    if event.variable not in related_variables:
        return False
    if event.source_id == request.source or event.observation_time == request.acquired:
        return True
    # A legacy, date-only update cannot distinguish two acquisitions that day.
    return not event.source_id and event.observation_time is None and event.date == request.acquired.date()


def _run_inventories(project: Path) -> tuple[dict, dict]:
    manifest = load_manifest(project_run_manifest_path(project))
    if not manifest or manifest.get("status") != "success":
        raise ValueError(f"Expected a completed project run in {project}")
    outputs = manifest.get("outputs", [])
    if not outputs or inventory_digest(outputs) != manifest.get("output_digest"):
        raise ValueError(f"Invalid completed output inventory in {project}")
    inputs = manifest.get("inputs")
    if not isinstance(inputs, list):
        raise ValueError(f"Missing completed input inventory in {project}")
    return ({row["path"]: row["sha256"] for row in inputs}, {row["path"]: row["sha256"] for row in outputs})


def read_run(project: Path, requests: list[Request], *, variable: str, reference: bool) -> Run:
    """Bind the configured run, schedule and initial forcing to the retained exports."""
    yaml_path = find_project_yaml(project)
    setup_path = find_setup_yaml(project.parent.parent)
    config = read_yaml_mapping(yaml_path, error_cls=ValueError)
    setup = read_yaml_mapping(setup_path, error_cls=ValueError)
    da = config["data_assimilation"]
    method = da.get("method", "particle_filter")
    expected = {"ensemble_open_loop"} if reference else {"particle_filter", "particle_batch_smoother"}
    if method not in expected:
        raise ValueError(f"Expected {sorted(expected)} for {project}, found {method!r}")
    space = "terrain" if da.get("spatial_mode") == "semi_distributed" else "domain"
    basis = {"particle_filter": f"{space}_window_entry", "particle_batch_smoother": f"{space}_window_final",
             "ensemble_open_loop": "uniform_no_assimilation"}[method]
    if method == "particle_filter" and pf_forcing_mode(da) is None:
        raise ValueError("A matched season-long comparison requires PF forcing evolution independent of update boundaries "
                         "(random_walk or forcing_persistence); legacy PF redraws at updates")
    matches = matched_verification_times(config, setup, field=PROBABILITY_FIELDS[variable])
    related_variables = {"wet_snow", "wet_snow_line"} if variable == "wet_snow" else {"scf"}
    events, reserved = load_assimilation_schedule(project)
    for r in requests:
        if r.acquired not in matches.get(r.model_time, ()) or pd.Timestamp(r.model_time, tz=model_timezone(setup["timezone"])) != r.model_utc:
            raise ValueError(f"Request disagrees with configured model time for {r.source} in {project}")
        if any(_overlaps(e, r, related_variables) for e in events):
            raise ValueError(f"{variable} scene {r.source} overlaps an assimilated acquisition in {project}")
        if reserved and not any(
            h.get("variable") in related_variables and h.get("source_id") == r.source
            and parse_utc_timestamp(h["observation_time"], field="reserved observation_time") == r.acquired
            for h in reserved
        ):
            raise ValueError(f"{variable} scene {r.source} is missing from the project's resolved reservations")

    steps = list_steps_sorted(project)
    if not steps or (reference and len(steps) != 1):
        raise ValueError(f"Missing or inconsistent propagation windows in {project}")
    initial = steps[0] / "assim" / "prior_forcing_manifest.json"
    manifest = load_manifest(initial)
    if not manifest or manifest.get("status") != "complete":
        raise ValueError(f"Missing completed initial forcing manifest in {project}")
    inventory = manifest.get("input_inventory", [])
    meteo = {item["path"]: item["sha256"] for item in inventory if item["path"].startswith("meteo/")}
    if not meteo or inventory_digest(inventory) != manifest.get("input_inventory_sha256"):
        raise ValueError(f"Missing or invalid station forcing inventory in {initial}")
    inputs, outputs = _run_inventories(project)
    setup_dir = setup_path.parent
    planner_files = planner_input_paths(project, da) if reviewed_schedule(da) else ()
    windows = {}
    for step in steps:
        cfg = read_step_config(step)
        windows[step.name] = (pd.Timestamp(cfg["start_date"]), pd.Timestamp(cfg["end_date"]))
    for path in (yaml_path, setup_path, *planner_files, *(find_step_yaml(step) for step in steps)):
        relative = path.resolve().relative_to(setup_dir.resolve()).as_posix()
        if sha256_file(path) != inputs.get(relative):
            raise ValueError(f"Configuration or schedule differs from the completed run: {path}")
    first_start, first_end = windows[steps[0].name]
    if method == "particle_batch_smoother" and any(not first_start <= r.model_time <= first_end for r in requests):
        raise ValueError("A later PBS window draws new forcing corrections and may reset snow. "
                         "The continuous ensemble open loop only matches the initial smoothing window.")
    if not steps[0].name.startswith("step_00") or first_start != pd.Timestamp(config["start_date"]):
        raise ValueError(f"Expected the cold-start window at project initialization in {project}")
    first = read_step_config(steps[0])
    init = {key: value for key, value in first.items() if key not in {"start_date", "end_date", "results_dir", "output_data"}}
    grids_dir = setup.get("input_data", {}).get("grids", {}).get("dir")
    if not grids_dir:
        raise ValueError(f"Missing static input grid directory in {setup_path}")
    prefix = (setup_dir / grids_dir).resolve().relative_to(setup_dir.resolve()).as_posix() + "/"
    static_grids = {path: digest for path, digest in inputs.items() if path.startswith(prefix)}
    if not static_grids:
        raise ValueError(f"No static input grids in the completed run inventory for {project}")
    terrain_digest = sha256_file(terrain_unit_paths(project)[0]) if space == "terrain" else ""
    if "random_walk" in da:
        forcing = WalkConfig.parse(da["random_walk"], parse_model_timestep(setup["timestep"]))
    else:
        forcing = validate_forcing_persistence(da)
    attrs = dict(project=project.name, setup_config_sha256=sha256_file(setup_path),
                 project_config_sha256=sha256_file(yaml_path), initial_forcing_manifest_sha256=sha256_file(initial),
                 member_count=da["prior_forcing"]["ensemble_size"], terrain_mapping_sha256=terrain_digest)
    pairing = dict(start=pd.Timestamp(config["start_date"]), end=pd.Timestamp(config["end_date"]),
                   setup=attrs["setup_config_sha256"], station_inputs=meteo, prior_forcing=da["prior_forcing"],
                   forcing_law=forcing, forcing_region_id=da.get("forcing_region_id"), spatial_mode=space,
                   terrain_mapping=terrain_digest, initial_step_settings=init, static_grids=static_grids,
                   initial_event_seed=manifest["event_seed"])
    if variable == "wet_snow":
        operator = wet_snow_operator_attrs(project)
        attrs.update(operator)
        pairing["wet_snow_operator"] = operator
    return Run(project, basis, method, attrs, pairing, events, windows, inputs, outputs)


def _require_variables(ds: xr.Dataset, dims: dict[str, tuple], path: Path) -> None:
    for name, expected in dims.items():
        if name not in ds or ds[name].dims != expected:
            raise ValueError(f"Expected {name}{expected} in {path}")


def _grid_crs(ds: xr.Dataset, field: str, path: Path) -> CRS:
    mapping = ds[field].attrs.get("grid_mapping")
    if mapping not in ds:
        raise ValueError(f"Missing grid mapping for {field} in {path}")
    return CRS.from_cf(ds[mapping].attrs)


def reference_scenes(path: Path, requests: list[Request]) -> xr.Dataset:
    """Load only requested scenes and check their source IDs, UTC times, units and mask."""
    spatial = ("y", "x")
    with xr.open_dataset(path) as ds:
        _require_variables(ds, {"mean_fsc": ("time", *spatial), "valid_area": ("time", *spatial), "eligible": spatial,
                                "source_id": ("time",), "time": ("time",), "x": ("x",), "y": ("y",)}, path)
        indices = ds.indexes["time"]
        if any(not ds.indexes[axis].is_unique or not np.isfinite(ds[axis]).all() for axis in ("x", "y")):
            raise ValueError(f"Invalid spatial coordinates in {path}")
        if not indices.is_unique:
            raise ValueError(f"Duplicate reference time in {path}")
        selected = indices.get_indexer([pd.Timestamp(r.acquired).tz_localize(None) for r in requests])
        if (selected < 0).any():
            raise ValueError(f"Missing reference acquisition in {path}")
        ref = ds.isel(time=selected).load()
    if ref.source_id.values.tolist() != [r.source for r in requests]:
        raise ValueError(f"Reference source IDs differ from requested acquisitions in {path}")
    if not np.isin(ref.eligible.values, [0, 1]).all():
        raise ValueError(f"Invalid eligible-cell mask in {path}")
    crs = _grid_crs(ref, "mean_fsc", path)
    for name in ("mean_fsc", "valid_area"):
        if ref[name].attrs.get("units") != "%" or bool(((ref[name] < 0) | (ref[name] > 100)).any()):
            raise ValueError(f"Invalid optical percentage values or units for {name} in {path}")
    if any(_grid_crs(ref, name, path) != crs for name in ("valid_area", "eligible")):
        raise ValueError(f"Inconsistent reference grid mappings in {path}")
    return ref


def read_probability(run: Run, request: Request, ref: xr.Dataset, variable: str) -> tuple[np.ndarray, dict]:
    """Check time, grid, run identity and weighting phase before exposing a forecast field."""
    name = PROBABILITY_FIELDS[variable]
    path = verification_probability_path(run.project, request.model_time, field=name)
    digest = sha256_file(path)
    with xr.open_dataset(path) as ds:
        _require_variables(ds, {name: ("time", "y", "x"), "time": ("time",), "x": ("x",), "y": ("y",)}, path)
        required = {**run.attrs, "weight_basis": run.basis}
        if variable == "scf":
            required["model_hs_threshold_m"] = request.threshold
        for key, value in required.items():
            if ds.attrs.get(key) != value:
                raise ValueError(f"{key} mismatch in {path}, expected {value!r}")
        attrs = ds.attrs
        timestamps = json.loads(attrs.get("observation_times_utc", "[]"))
        if not isinstance(timestamps, list):
            raise ValueError(f"Expected a list of verification acquisition timestamps in {path}")
        if (ds.sizes["time"] != 1 or ds.time.attrs.get("timezone") != "UTC"
                or pd.Timestamp(ds.time.values[0], tz="UTC") != request.model_utc
                or parse_utc_timestamp(attrs.get("model_time_utc"), field="model_time_utc") != request.model_utc
                or pd.Timestamp(attrs.get("model_time")) != request.model_time
                or request.acquired not in [parse_utc_timestamp(t, field="observation_times_utc") for t in timestamps]):
            raise ValueError(f"Verification time mismatch in {path}")
        start, end = pd.Timestamp(attrs.get("window_start")), pd.Timestamp(attrs.get("window_end"))
        if not start <= request.model_time <= end or run.windows.get(attrs.get("step")) != (start, end):
            raise ValueError(f"Invalid propagation window in {path}")
        if run.method == "ensemble_open_loop":
            if (start, end) != (run.pairing["start"], run.pairing["end"]):
                raise ValueError(f"Open-loop window must span the project in {path}")
        # The first terrain PF window initializes uniform weights without a preceding ledger.
        weight_digest = attrs.get("weight_manifest_sha256")
        initial_terrain = run.basis == "terrain_window_entry" and attrs["step"] == next(iter(run.windows))
        if initial_terrain or run.method == "ensemble_open_loop":
            if weight_digest != "":
                raise ValueError(f"Unexpected weight ledger for uniform initial weights in {path}")
        elif not isinstance(weight_digest, str) or len(weight_digest) != 64 or any(c not in "0123456789abcdef" for c in weight_digest):
            raise ValueError(f"Missing or invalid DA weight provenance in {path}")
        if _grid_crs(ds, name, path) != _grid_crs(ref, "wet_snow" if variable == "wet_snow" else "mean_fsc", path) or any(
            not np.array_equal(ds[axis], ref[axis]) for axis in ("x", "y")
        ):
            raise ValueError(f"Forecast and reference grids do not align in {path}")
        field = ds[name].values[0]
        if ds[name].attrs.get("units") != "1" or ((field < 0) | (field > 1)).any():
            raise ValueError(f"Invalid probabilities or units in {path}")
        relative = path.relative_to(run.project.parent.parent).as_posix()
        if digest != run.outputs.get(relative):
            raise ValueError(f"Retained probability differs from the completed run inventory: {path}")
        return field, {"step": attrs["step"], "probability_sha256": digest}
