"""Validation helpers for DA runs."""

from __future__ import annotations

from collections import defaultdict
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
import rasterio
from rasterio.warp import transform as transform_coordinates

from openamundsen_da.util.station_transfer_config import validate_protected_station_count
from openamundsen_da.observer.fraction_obs import build_obs_candidate_paths, resolve_obs_product_tag
from openamundsen_da.util.station_da import (
    StationAssimilationConfig,
    is_station_variable,
    load_station_assimilation_config,
    read_station_metadata,
    station_observation_csvs,
    station_variable_spec,
)
from openamundsen_da.util.da_events import AssimilationEvent
from openamundsen_da.core.env import _read_yaml_file
from openamundsen_da.io.paths import find_project_yaml, find_setup_yaml, read_step_config
from openamundsen_da.observer.summary_paths import resolve_fraction_summary_path
from openamundsen_da.util.roi_grid import load_setup_roi_mask
from openamundsen_da.util.observation_time import (
    SeriesTimeUnavailableError,
    load_model_clock_config,
    match_series_value_to_model_time,
    parse_model_timestep,
)
from openamundsen_da.util.ts import read_timeseries_csv


def _configured_model_point_ids(setup_dir: Path, setup_cfg: dict) -> dict[str, str]:
    """Return case-normalized point IDs that openAMUNDSEN will produce."""

    timeseries_cfg = ((setup_cfg.get("output_data") or {}).get("timeseries") or {})
    point_ids: dict[str, str] = {}
    for point in timeseries_cfg.get("points") or []:
        if not isinstance(point, dict) or point.get("name") is None:
            continue
        original = str(point["name"]).strip()
        if original:
            point_ids[original.lower()] = original

    if not bool(timeseries_cfg.get("add_default_points", True)):
        return point_ids

    stations_path = Path(setup_dir) / "meteo" / "stations.csv"
    if not stations_path.is_file():
        raise FileNotFoundError(
            "Cannot resolve output_data.timeseries.add_default_points: "
            f"missing meteo station metadata {stations_path}"
        )
    stations = pd.read_csv(stations_path, dtype={"id": "string"})
    required_columns = {"id", "x", "y"}
    missing_columns = sorted(required_columns - set(stations.columns))
    if missing_columns:
        raise ValueError(
            f"Cannot resolve default output points from {stations_path}: "
            f"missing columns {', '.join(missing_columns)}"
        )

    roi_mask, grid_spec, _ = load_setup_roi_mask(setup_dir, ensure_grid=True)
    try:
        meteo = (setup_cfg.get("input_data") or {}).get("meteo") or {}
        x = pd.to_numeric(stations["x"], errors="raise").tolist()
        y = pd.to_numeric(stations["y"], errors="raise").tolist()
        if meteo.get("crs"):
            x, y = transform_coordinates(meteo["crs"], grid_spec.crs, x, y)
        rows, cols = rasterio.transform.rowcol(grid_spec.transform, x, y)
    except Exception as exc:
        raise ValueError(f"Invalid meteo station coordinates in {stations_path}") from exc

    for station_id, row, col in zip(stations["id"], rows, cols, strict=True):
        if pd.isna(station_id):
            continue
        row_idx = int(row)
        col_idx = int(col)
        if not (0 <= row_idx < grid_spec.rows and 0 <= col_idx < grid_spec.cols):
            continue
        if not bool(roi_mask[row_idx, col_idx]):
            continue
        original = str(station_id).strip()
        if original:
            point_ids[original.lower()] = original
    return point_ids


def _validate_station_identity_contract(
    *,
    setup_dir: Path,
    setup_cfg: dict,
    obs_dir: Path,
    metadata_path: Path,
    include_da_stations: bool = True,
) -> list[str]:
    """Return errors for active station IDs lacking observations or model points."""

    if not metadata_path.is_file():
        return [f"Station assimilation requires metadata file {metadata_path}, but it does not exist."]

    raw_metadata = pd.read_csv(metadata_path, dtype={"station_id": "string"})
    metadata = read_station_metadata(metadata_path)
    original_ids: dict[str, str] = {}
    if "station_id" in raw_metadata.columns:
        for raw_station_id in raw_metadata["station_id"]:
            if pd.isna(raw_station_id):
                continue
            original = str(raw_station_id).strip()
            if original:
                original_ids[original.lower()] = original

    active_ids = {
        str(station_id)
        for station_id, row in metadata.iterrows()
        if bool(row.get("use_for_benchmark", True)) or (include_da_stations and bool(row.get("use_for_da", True)))
    }
    if not active_ids:
        return []

    observation_ids = {
        path.stem.strip().lower(): path.stem
        for path in station_observation_csvs(obs_dir)
        if path.stem.strip()
    }
    point_ids = _configured_model_point_ids(setup_dir, setup_cfg)
    errors: list[str] = []
    missing_observations = sorted(
        original_ids.get(station_id, station_id)
        for station_id in active_ids - set(observation_ids)
    )
    if missing_observations:
        errors.append(
            "Active station IDs missing same-ID observation CSVs in "
            f"{obs_dir}: {', '.join(missing_observations)}"
        )
    missing_points = sorted(
        original_ids.get(station_id, station_id)
        for station_id in active_ids - set(point_ids)
    )
    if missing_points:
        errors.append(
            "Active station IDs missing same-ID model output points: "
            + ", ".join(missing_points)
        )
    return errors


def _read_station_value_series(csv_path: Path, value_column: str) -> pd.Series:
    last_error: Exception | None = None
    for time_column in ("time", "date"):
        try:
            frame = read_timeseries_csv(csv_path, time_column, [value_column])
            values = pd.to_numeric(frame[value_column], errors="coerce")
            return values[values.notna() & np.isfinite(values) & (values >= 0.0)]
        except Exception as exc:  # noqa: BLE001
            last_error = exc
    raise ValueError(
        f"Could not read station variable {value_column!r} from {csv_path}: {last_error}"
    )


def validate_depth_output_time(
    setup_cfg: dict, step_cfg: dict, step_start: datetime, event_time: datetime, *, purpose: str = "Station transfer",
) -> None:
    """Check that instantaneous snow depth is written at the requested time."""
    validate_instantaneous_output_time(setup_cfg, step_cfg, step_start, event_time, purpose=purpose)


def validate_instantaneous_output_time(
    setup_cfg: dict, step_cfg: dict, step_start: datetime, event_time: datetime, *, purpose: str,
    name: str = "snowdepth_instantaneous", variable: str = "snow.depth",
) -> None:
    """Check that the configured grid is written on this step's exact model timestamp."""
    from openamundsen_da.util.station_transfer_config import instantaneous_grid_output
    from openamundsen.conf import _parse_end_date
    from openamundsen_da.core.config import merge_configs

    model_cfg = merge_configs(setup_cfg, {}, step_cfg)
    grids = (model_cfg.get("output_data") or {}).get("grids") or {}
    field = instantaneous_grid_output(grids, name=name, variable=variable, purpose=purpose)
    if grids.get("format") == "geotiff" and (event_time.second or event_time.microsecond):
        raise ValueError(f"GeoTIFF model grids cannot resolve a subminute event at {event_time} ({purpose})")
    timestep = parse_model_timestep(model_cfg["timestep"])
    end_date = _parse_end_date(model_cfg["end_date"], model_cfg["timestep"])
    dates = pd.date_range(step_start, end_date, freq=timestep)
    if event_time not in dates:
        raise ValueError(f"{purpose} time {event_time} is outside the step's model timestamps")
    if "dates" in field:
        outputs = pd.DatetimeIndex(pd.to_datetime(field["dates"]))
    elif "freq" in field:
        # Use the same calendar offsets and step origin that schedule the actual model output.
        from openamundsen.fileio.griddedoutput import _freq_write_dates

        outputs = _freq_write_dates(dates, field["freq"], agg=False)
    else:
        return
    if event_time not in outputs:
        raise ValueError(f"{purpose} requires {name} at {event_time}, outside its output schedule")


def _validate_station_event_time_support(
    *,
    setup_dir: Path,
    project_dir: Path,
    setup_cfg: dict,
    station_cfg: StationAssimilationConfig,
    events: list[AssimilationEvent],
    event_steps: list[Path],
    batch: bool,
) -> list[str]:
    """Return errors when a final station event has no timely active station."""
    metadata = read_station_metadata(station_cfg.metadata_path)
    active_ids = {
        str(station_id).strip().lower()
        for station_id, row in metadata.iterrows()
        if bool(row.get("use_for_da", True))
    }
    model_clock = load_model_clock_config(setup_dir)
    observations = {
        path.stem.strip().lower(): path
        for path in station_observation_csvs(station_cfg.obs_dir)
        if path.stem.strip()
    }
    cache: dict[tuple[Path, str], pd.Series] = {}
    errors: list[str] = []

    station_units: dict[str, int] | None = None
    if batch:
        project_cfg = _read_yaml_file(find_project_yaml(project_dir)) or {}
        project_clock_time = pd.Timestamp(project_cfg["start_date"]).time()
    for step, event in zip(event_steps, events):
        if not is_station_variable(event.variable):
            continue
        try:
            step_cfg = read_step_config(step) or {}
        except Exception as exc:
            errors.append(
                f"{step.name}: cannot read step configuration required for station event timing: {exc}"
            )
            continue
        raw_start = step_cfg.get("start_date")
        try:
            step_start = pd.Timestamp(raw_start).to_pydatetime()
        except Exception as exc:
            errors.append(
                f"{step.name}: invalid start_date required for station event timing: {raw_start!r} ({exc})"
            )
            continue
        event_time = datetime.combine(event.date, project_clock_time if batch else step_start.time())
        transfer = station_cfg.transfer if event.variable == "station_hs" else None
        if transfer is not None:
            try:
                validate_depth_output_time(setup_cfg, step_cfg, step_start, event_time)
            except (KeyError, ValueError, TypeError) as exc:
                errors.append(f"{step.name}: {exc}")
                continue
            if station_units is None:
                from openamundsen_da.methods.pf.assimilate_station import station_terrain_units
                from openamundsen_da.terrain_units import read_terrain_unit_grid

                station_units = station_terrain_units(setup_dir, project_dir, read_terrain_unit_grid(project_dir))
        spec = station_variable_spec(event.variable)
        timely_ids: list[str] = []
        restrict_stations = (batch or transfer is not None) and bool(event.station_ids)
        event_ids = active_ids & set(event.station_ids) if restrict_stations else active_ids
        for station_id in sorted(event_ids):
            csv_path = observations.get(station_id)
            if csv_path is None:
                continue
            cache_key = (csv_path, spec.obs_column)
            if cache_key not in cache:
                cache[cache_key] = _read_station_value_series(csv_path, spec.obs_column)
            try:
                match_series_value_to_model_time(
                    cache[cache_key],
                    model_time=event_time,
                    timestep=model_clock.timestep,
                    timezone_config=model_clock.timezone,
                )
            except SeriesTimeUnavailableError:
                continue
            except ValueError as exc:
                errors.append(
                    f"{step.name}: ambiguous/invalid {event.variable} time support for "
                    f"station {station_id} at {event_time}: {exc}"
                )
                continue
            timely_ids.append(station_id)
        if restrict_stations:
            missing = sorted(set(event.station_ids) - set(timely_ids))
            if missing:
                errors.append(f"Reviewed station IDs unavailable for {event.variable} at {event_time}: {missing}")
        if transfer is not None and station_units is not None:
            grouped: dict[int, list[str]] = defaultdict(list)
            for station_id in timely_ids:
                if station_id not in station_units:
                    errors.append(f"Active station {station_id} at {event_time} has no model output point in a terrain unit")
                else:
                    grouped[station_units[station_id]].append(station_id)
            for unit_id, local_ids in grouped.items():
                try:
                    validate_protected_station_count(transfer, unit_id=unit_id, event_time=event_time, station_ids=local_ids)
                except ValueError as exc:
                    errors.append(str(exc))
        if not timely_ids and (not batch or event.station_ids):
            errors.append(
                f"{step.name}: final assimilation event {event.variable} at "
                f"{event_time} has no active station observation within half the "
                f"{model_clock.timestep} model timestep"
            )
    return errors


def validate_assimilation_requirements(
    setup_dir: Path,
    project_dir: Path,
    steps: list[Path],
    events: list[AssimilationEvent],
) -> None:
    """Validate required config outputs and obs files before running a project."""
    proj_cfg = _read_yaml_file(find_setup_yaml(setup_dir)) or {}
    grid_vars = ((proj_cfg.get("output_data") or {}).get("grids") or {}).get("variables") or []
    instantaneous_names: set[str] = set()
    for entry in grid_vars:
        if not isinstance(entry, dict):
            continue
        if entry.get("name"):
            name = str(entry["name"])
            if entry.get("agg") is None:
                instantaneous_names.add(name)

    errors: list[str] = []

    needs_scf = any(ev.variable == "scf" for ev in events)
    if needs_scf and "snowdepth_instantaneous" not in instantaneous_names:
        errors.append(
            "Configure instantaneous snow depth output (var: snow.depth, "
            "name: snowdepth_instantaneous, without agg) in output_data.grids for SCF assimilation."
        )

    needs_wet = any(ev.variable in {"wet_snow", "wet_snow_line"} for ev in events)
    if needs_wet:
        for name, variable in (
            ("snowdepth_instantaneous", "snow.depth"),
            ("liquid_water_content_instantaneous", "snow.liquid_water_content"),
        ):
            if name not in instantaneous_names:
                errors.append(
                    f"Configure instantaneous output (var: {variable}, name: {name}, without agg) "
                    "in output_data.grids for wet-snow assimilation."
                )

    project_cfg = _read_yaml_file(find_project_yaml(project_dir)) or {}
    da_cfg = project_cfg.get("data_assimilation") or {}
    from openamundsen_da.methods.pbs.windows import window_steps_for_events

    batch = da_cfg.get("method") == "particle_batch_smoother"
    event_steps = window_steps_for_events(steps, events) if batch else steps[:-1]
    bench_cfg = da_cfg.get("benchmark") or {}
    check_optical = needs_scf and not batch and isinstance(bench_cfg, dict) and "optical_reference" in bench_cfg
    if check_optical:
        from openamundsen_da.benchmark.optical_reference import optical_model_operator, optical_scene_identity

        try:
            optical_model_operator(project_dir)
        except (TypeError, ValueError) as exc:
            errors.append(str(exc))
        for event in events[len(event_steps):]:
            if event.variable == "scf":
                errors.append(f"Optical update on {event.date} requires a prepared assimilation step")
    benchmark_variables = set()
    if isinstance(bench_cfg, dict):
        for raw in bench_cfg.get("independent_variables") or []:
            key = str(raw).strip().lower()
            benchmark_variables.add("wet_snow" if key == "wet_snow_fraction" else key)
    event_variables = {("wet_snow" if ev.variable == "wet_snow_fraction" else ev.variable) for ev in events}
    for variable, filename in (
        ("scf", "scf_summary.csv"),
        ("wet_snow", "wet_snow_summary.csv"),
        ("wet_snow_line", "wet_snow_summary.csv" if batch else "wet_snow_line_diagnostics.csv"),
    ):
        if variable not in event_variables and (batch or variable not in benchmark_variables):
            continue
        summary_path = resolve_fraction_summary_path(setup_dir, project_dir, filename)
        if not summary_path.is_file():
            owner = "snowcover" if variable == "scf" else "wetsnow"
            errors.append(
                f"Missing {variable} summary CSV required by post-processing/benchmark: {summary_path}. "
                f"Set obs.{owner}.summary_csv / obs.{owner}.wet_snow_line_diagnostics_csv or run the corresponding obs prep command."
            )

    needs_station = any(is_station_variable(ev.variable) for ev in events) or any(
        is_station_variable(variable) for variable in benchmark_variables
    )
    if needs_station:
        try:
            station_cfg = load_station_assimilation_config(setup_dir=setup_dir, project_dir=project_dir)
            if not station_cfg.obs_dir.is_dir():
                errors.append(
                    f"Station assimilation requires observation directory {station_cfg.obs_dir}, "
                    "but it does not exist."
                )
            else:
                station_obs_csvs = station_observation_csvs(station_cfg.obs_dir)
                if not station_obs_csvs:
                    errors.append(
                        f"Station assimilation requires at least one station observation CSV in {station_cfg.obs_dir}"
                    )
                else:
                    errors.extend(
                        _validate_station_identity_contract(
                            setup_dir=setup_dir,
                            setup_cfg=proj_cfg,
                            obs_dir=station_cfg.obs_dir,
                            metadata_path=station_cfg.metadata_path,
                            include_da_stations=da_cfg.get("method") != "ensemble_open_loop",
                        )
                    )
                    errors.extend(
                        _validate_station_event_time_support(
                            setup_dir=setup_dir,
                            project_dir=project_dir,
                            setup_cfg=proj_cfg,
                            station_cfg=station_cfg,
                            events=events,
                            event_steps=event_steps,
                            batch=batch,
                        )
                    )
        except Exception as exc:
            errors.append(str(exc))

    for step_dir, ev in zip(event_steps, events):

        if is_station_variable(ev.variable):
            continue

        prod_tag = ev.product or resolve_obs_product_tag(ev.variable, setup_dir=setup_dir, project_dir=project_dir)
        candidates = build_obs_candidate_paths(
            step_dir=step_dir, variable=ev.variable, date=datetime.combine(ev.date, datetime.min.time()), product=prod_tag,
        )
        verify_scene = check_optical and ev.variable == "scf"
        if verify_scene and ((da_cfg.get("uncertainty") or {}).get("scf") or {}).get("enabled", False):
            # The SCF likelihood uses only the product-tagged CSV when uncertainty is enabled.
            candidates = candidates[1:]
        observation = next((path for path in candidates if path.is_file()), None)
        if observation is None:
            expect = " or ".join(p.name for p in candidates)
            errors.append(f"{step_dir.name}: missing obs CSV for {ev.variable} ({ev.product}) on {ev.date} -> expected {expect}")

        elif verify_scene:
            try:
                optical_scene_identity(pd.read_csv(observation), event_date=ev.date)
            except ValueError as exc:
                errors.append(f"{observation}: {exc}")

    if errors:
        raise ValueError("Config/obs/output validation failed:\n- " + "\n- ".join(errors))
