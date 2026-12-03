"""ROI-based station snow assimilation for point HS and SWE observations."""

from __future__ import annotations

from dataclasses import dataclass, replace
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
import rasterio
from pyproj import Transformer
from loguru import logger

from openamundsen_da.core.env import _read_yaml_file
from openamundsen_da.io.paths import default_results_dir, find_setup_yaml, infer_project_dir, list_member_dirs
from openamundsen_da.methods.pf.station_transfer import select_unit_evidence
from openamundsen_da.util.roi_grid import SetupGridSpec, resolve_setup_grid_spec
from openamundsen_da.util.observation_time import (
    ModelClockConfig,
    SeriesTimeMatch,
    SeriesTimeUnavailableError,
    load_model_clock_config,
    match_series_value_to_model_time,
)
from openamundsen_da.util.station_da import (
    StationAssimilationConfig,
    load_station_assimilation_config,
    read_station_metadata,
    resolve_station_sigma_base,
    station_ids_disabled_for_role,
    station_observation_csvs,
    station_variable_spec,
)
from openamundsen_da.util.stats import gaussian_logpdf, normalize_log_weights
from openamundsen_da.util.ts import read_timeseries_csv


@dataclass(frozen=True)
class ActiveStation:
    """One active station used in the likelihood for a given DA date."""

    station_id: str
    obs_csv: Path
    obs_time: pd.Timestamp
    obs_time_offset_seconds: float
    obs_source_times: tuple[pd.Timestamp, ...]
    obs_value: float
    station_uncertainty_pct: float
    uncertainty_source: str
    sigma_abs_floor: float
    sigma_base: float
    sigma: float
    single_station_inflated: bool


@dataclass(frozen=True)
class StationAssimilationResult:
    """Weights and detailed station diagnostics for one DA date."""

    weights: pd.DataFrame
    diagnostics: pd.DataFrame
    transfer_diagnostics: pd.DataFrame | None = None


def _read_station_metadata(metadata_path: Path) -> pd.DataFrame:
    return read_station_metadata(metadata_path)


def _read_timeseries_with_fallback(csv_path: Path, value_col: str) -> pd.DataFrame:
    """Read one station or model time series, accepting either 'time' or 'date'."""
    last_error: Exception | None = None
    for time_col in ("time", "date"):
        try:
            return read_timeseries_csv(csv_path, time_col, [value_col])
        except Exception as exc:  # noqa: BLE001
            last_error = exc
    raise ValueError(f"Could not read '{value_col}' with time/date column from {csv_path}: {last_error}")


def _matched_value(
    csv_path: Path,
    value_col: str,
    target_dt: datetime,
    *,
    model_clock: ModelClockConfig,
    require_exact: bool,
    require_nonnegative: bool,
) -> SeriesTimeMatch:
    """Return one time-bounded timestamp/value pair for one CSV."""
    df = _read_timeseries_with_fallback(csv_path, value_col)
    series = pd.to_numeric(df[value_col], errors="coerce")
    series = series[np.isfinite(series)]
    if require_nonnegative:
        series = series[series >= 0.0]
    if series.empty:
        raise SeriesTimeUnavailableError(f"No non-empty '{value_col}' data found in {csv_path}")
    try:
        matched = match_series_value_to_model_time(
            series,
            model_time=target_dt,
            timestep=model_clock.timestep,
            timezone_config=model_clock.timezone,
            require_exact=require_exact,
        )
    except SeriesTimeUnavailableError as exc:
        raise SeriesTimeUnavailableError(f"{csv_path}: {exc}") from exc
    except ValueError as exc:
        raise ValueError(f"{csv_path}: {exc}") from exc
    return matched


def _output_point_ids(members: list[Path]) -> set[str]:
    for member_dir in members:
        results_dir = default_results_dir(member_dir)
        if not results_dir.is_dir():
            continue
        point_ids = {
            p.stem[len("point_") :].strip().lower()
            for p in sorted(results_dir.glob("point_*.csv"))
            if p.is_file()
        }
        if point_ids:
            return point_ids
    raise FileNotFoundError(
        f"No point_*.csv model outputs found under member results in {members[0].parent}"
    )


def _candidate_station_ids(obs_dir: Path, members: list[Path], configured_points: set[str] | None) -> list[str]:
    """Return observation station IDs with a corresponding model point."""
    obs_ids = {
        csv_path.stem.strip().lower()
        for csv_path in station_observation_csvs(obs_dir)
    }
    if not obs_ids:
        raise FileNotFoundError(f"No station observation CSVs found in {obs_dir}")

    point_ids = _output_point_ids(members) if configured_points is None else configured_points
    station_ids = sorted(obs_ids & point_ids)
    if not station_ids:
        raise FileNotFoundError(
            f"No overlapping station IDs between observation CSVs in {obs_dir} and model point outputs"
        )
    return station_ids


def _build_active_stations(
    *,
    obs_dir: Path,
    members: list[Path],
    date: datetime,
    config: StationAssimilationConfig,
    model_clock: ModelClockConfig,
    variable: str,
    station_ids: tuple[str, ...] = (),
    domain_wide: bool = True,
    configured_points: set[str] | None = None,
    allow_empty: bool = False,
) -> list[ActiveStation]:
    """Resolve active stations with observation values and effective sigmas."""
    spec = station_variable_spec(variable)
    metadata_df = _read_station_metadata(config.metadata_path)
    disabled_station_ids = station_ids_disabled_for_role(metadata_df, "da")

    active: list[ActiveStation] = []
    for station_id in _candidate_station_ids(obs_dir, members, configured_points):
        if station_ids and station_id not in station_ids:
            continue
        if station_id in disabled_station_ids:
            logger.debug("Skipping station {} for {}: use_for_da=false", station_id, variable)
            continue
        obs_csv = obs_dir / f"{station_id}.csv"
        try:
            obs_match = _matched_value(
                obs_csv,
                spec.obs_column,
                date,
                model_clock=model_clock,
                require_exact=False,
                require_nonnegative=True,
            )
        except SeriesTimeUnavailableError as exc:
            logger.warning("Skipping station {} for {} on {}: {}", station_id, variable, date.date(), exc)
            continue
        if obs_match.interpolated:
            logger.info(
                "Interpolated station {} {} at model time {} from {} ({:.6f}) and {} ({:.6f}); mean={:.6f}",
                station_id,
                variable,
                pd.Timestamp(date),
                obs_match.source_times[0],
                obs_match.source_values[0],
                obs_match.source_times[1],
                obs_match.source_values[1],
                obs_match.value,
            )
        obs_time = obs_match.matched_time
        obs_value = obs_match.value
        obs_time_offset_seconds = obs_match.offset_seconds
        if not np.isfinite(obs_value):
            logger.warning("Skipping station {} for {} on {}: observation is not finite", station_id, variable, date.date())
            continue
        if obs_value < 0.0:
            logger.warning(
                "Skipping station {} for {} on {}: observation is negative ({:.6f})",
                station_id,
                variable,
                date.date(),
                obs_value,
            )
            continue
        sigma_terms = resolve_station_sigma_base(
            station_id=station_id,
            obs_value=float(obs_value),
            variable=variable,
            config=config,
            metadata_df=metadata_df,
        )
        active.append(
            ActiveStation(
                station_id=station_id,
                obs_csv=obs_csv,
                obs_time=obs_time,
                obs_time_offset_seconds=obs_time_offset_seconds,
                obs_source_times=obs_match.source_times,
                obs_value=float(obs_value),
                station_uncertainty_pct=float(sigma_terms.station_uncertainty_pct),
                uncertainty_source=sigma_terms.uncertainty_source,
                sigma_abs_floor=float(sigma_terms.sigma_abs_floor),
                sigma_base=float(sigma_terms.sigma_base),
                sigma=float(sigma_terms.sigma_base),
                single_station_inflated=False,
            )
        )

    missing = set(station_ids) - {station.station_id for station in active}
    if missing:
        raise ValueError(f"Reviewed station IDs unavailable for {variable} on {date.date()}: {sorted(missing)}")

    if not active and domain_wide and not allow_empty:
        raise ValueError(f"No active station observations found for {variable} on {date.date()} in {obs_dir}")

    if domain_wide and len(active) == 1:
        st = active[0]
        inflated_sigma = float(st.sigma_base) * float(config.single_station_factor)
        logger.warning(
            "Only one active station ({}) found for {} on {}. Inflating sigma by factor {:.3f} -> {:.6f}.",
            st.station_id,
            variable,
            date.date(),
            config.single_station_factor,
            inflated_sigma,
        )
        active[0] = replace(st, sigma=inflated_sigma, single_station_inflated=True)

    return active


def station_coordinates(setup_dir: Path, spec: SetupGridSpec) -> dict[str, tuple[float, float]]:
    """Read named model output point coordinates in the setup CRS."""
    cfg = _read_yaml_file(find_setup_yaml(setup_dir)) or {}
    timeseries = (cfg.get("output_data") or {}).get("timeseries") or {}
    coordinates = {}
    if timeseries.get("add_default_points", True):
        # The framework materializes the forcing roster from setup/meteo/stations.csv.
        meteo = (cfg.get("input_data") or {}).get("meteo") or {}
        stations = pd.read_csv(setup_dir / "meteo" / "stations.csv", dtype={"id": str})
        transformer = Transformer.from_crs(meteo.get("crs") or spec.crs, spec.crs, always_xy=True)
        for station in stations.itertuples():
            coordinates[str(station.id).strip().lower()] = transformer.transform(station.x, station.y)
    for index, point in enumerate(timeseries.get("points") or [], start=1):
        key = str(point.get("name", f"point{index}")).strip().lower()
        if key in coordinates:
            raise ValueError(f"Duplicate station output point: {key}")
        coordinates[key] = (point["x"], point["y"])
    return coordinates


def _station_units(
    spec: SetupGridSpec, coordinates: dict[str, tuple[float, float]], unit_grid: np.ndarray,
) -> dict[str, int]:
    if unit_grid.shape != (spec.rows, spec.cols):
        raise ValueError("Station terrain-unit grid must match the setup grid")
    mapping = {}
    for station_id, (x, y) in coordinates.items():
        row, col = rasterio.transform.rowcol(spec.transform, x, y)
        if 0 <= row < spec.rows and 0 <= col < spec.cols and unit_grid[row, col] > 0:
            mapping[station_id] = int(unit_grid[row, col])
    return mapping


def station_terrain_units(setup_dir: Path, project_dir: Path, unit_grid: np.ndarray) -> dict[str, int]:
    """Map named model output points to their containing active terrain units."""
    spec = resolve_setup_grid_spec(setup_dir)
    return _station_units(spec, station_coordinates(setup_dir, spec), unit_grid)


def assimilate_station_for_date(
    *,
    setup_dir: Path,
    step_dir: Path,
    ensemble: str,
    date: datetime,
    variable: str,
    station_ids: tuple[str, ...] = (),
    unit_grid: np.ndarray | None = None,
    evidence_only: bool = False,
    terrain_prior: pd.DataFrame | None = None,
) -> StationAssimilationResult:
    """Assimilate one station variable for one ROI/date using point outputs."""
    project_dir = infer_project_dir(step_dir)
    config = load_station_assimilation_config(setup_dir, project_dir)
    model_clock = load_model_clock_config(setup_dir)
    spec = station_variable_spec(variable)
    transfer = config.transfer if variable == "station_hs" else None
    if transfer is not None and (unit_grid is None or terrain_prior is None):
        raise ValueError("Station transfer requires the terrain-unit grid and its incoming prior")

    members = list_member_dirs(step_dir / "ensembles", ensemble)
    if not members:
        raise RuntimeError(f"No members found under {step_dir}/ensembles/{ensemble}")

    if unit_grid is not None:
        grid_spec = resolve_setup_grid_spec(setup_dir)
        coordinates = station_coordinates(setup_dir, grid_spec)

    active_stations = _build_active_stations(
        obs_dir=config.obs_dir,
        members=members,
        date=date,
        config=config,
        model_clock=model_clock,
        variable=variable,
        station_ids=station_ids, domain_wide=unit_grid is None, allow_empty=evidence_only,
        configured_points=set(coordinates) if transfer is not None else None,
    )

    if unit_grid is None:
        station_units = {st.station_id: 1 for st in active_stations}
        units = [1]
    else:
        station_units = _station_units(grid_spec, coordinates, unit_grid)
        missing = {st.station_id for st in active_stations} - station_units.keys()
        if missing:
            raise ValueError(f"Active stations have no model output point in a terrain unit: {sorted(missing)}")
        units = np.unique(unit_grid[unit_grid > 0])

    diagnostics_rows: list[dict] = []
    for member_dir in members:
        results_dir = default_results_dir(member_dir)
        for station in active_stations:
            model_csv = results_dir / f"point_{station.station_id}.csv"
            if not model_csv.is_file():
                raise FileNotFoundError(
                    f"Missing model point output for station {station.station_id} in {results_dir}"
                )
            model_match = _matched_value(
                model_csv,
                spec.model_column,
                date,
                model_clock=model_clock,
                require_exact=True,
                require_nonnegative=False,
            )
            model_time = model_match.matched_time
            model_value = model_match.value
            model_time_offset_seconds = model_match.offset_seconds
            if not np.isfinite(model_value):
                raise ValueError(
                    f"Model value for station {station.station_id} is not finite in {model_csv}"
                )
            if model_value < 0.0:
                raise ValueError(
                    f"Model value for station {station.station_id} is negative in {model_csv}: "
                    f"{model_value:.6f}"
                )

            residual = float(station.obs_value) - float(model_value)
            sigma = float(station.sigma)
            log_likelihood = float(gaussian_logpdf(np.asarray([residual]), np.asarray([sigma]))[0])
            diagnostics_rows.append(
                {
                    "date": pd.Timestamp(date).strftime("%Y-%m-%d %H:%M:%S"),
                    "variable": variable,
                    "unit_id": station_units[station.station_id],
                    "station_id": station.station_id,
                    "member_id": member_dir.name,
                    "obs_value": station.obs_value,
                    "model_value": float(model_value),
                    "residual": residual,
                    "sigma_abs_floor": station.sigma_abs_floor,
                    "sigma_base": station.sigma_base,
                    "sigma": sigma,
                    "station_uncertainty_pct": station.station_uncertainty_pct,
                    "uncertainty_source": station.uncertainty_source,
                    "single_station_inflated": bool(station.single_station_inflated),
                    "matched_obs_time": (
                        station.obs_time.isoformat(sep=" ") if evidence_only
                        else station.obs_time.strftime("%Y-%m-%d %H:%M:%S")
                    ),
                    "obs_time_offset_seconds": station.obs_time_offset_seconds,
                    "matched_model_time": pd.Timestamp(model_time).strftime("%Y-%m-%d %H:%M:%S"),
                    "model_time_offset_seconds": model_time_offset_seconds,
                    "obs_csv": str(station.obs_csv),
                    "model_csv": str(model_csv),
                    "log_likelihood": log_likelihood,
                }
            )

    diagnostics_df = pd.DataFrame(diagnostics_rows)
    if evidence_only and not diagnostics_df.empty:
        sources = {st.station_id: "|".join(t.isoformat() for t in st.obs_source_times) for st in active_stations}
        diagnostics_df["obs_source_times"] = diagnostics_df["station_id"].map(sources)
    if diagnostics_df.empty:
        diagnostics_df = pd.DataFrame(columns=["unit_id", "station_id", "member_id", "log_likelihood"])
    transfer_diagnostics = None
    selections = {}
    point_evidence = diagnostics_df
    if transfer is not None:
        point_evidence, transfer_diagnostics, selections = select_unit_evidence(
            setup_dir=setup_dir, members=members, date=date, spec=grid_spec, unit_grid=unit_grid,
            station_units=station_units, coordinates=coordinates, points=diagnostics_df,
            terrain_prior=terrain_prior, config=transfer,
        )
    rows = []
    groups = dict(tuple(point_evidence.groupby(["unit_id", "member_id"])))
    for unit_id in units:
        selected = selections.get(unit_id)
        for member_index, member in enumerate(members):
            group = groups.get((unit_id, member.name))
            accepted = group is not None
            reason = selected.reason if selected is not None else ("accepted" if accepted else "no_active_station")
            row = {
                "unit_id": unit_id, "member_id": member.name, "n_stations": 0, "source": "",
                "accepted": accepted, "reason": reason, "support_gate_triggered": not accepted,
                "support_gate_reason": "" if accepted else reason, "log_weight": 0.0, "log_likelihood": np.nan,
                "value_obs": np.nan, "value_model": np.nan, "residual": np.nan, "sigma": np.nan,
                "residual_abs_mean": np.nan, "residual_rms": np.nan, "normalized_residual_rms": np.nan,
            }
            if group is not None:
                ll = (group["log_likelihood"].sum() if selected is None
                      else selected.log_likelihood[member_index])
                residuals = group["residual"]
                row.update(
                    n_stations=len(group), source=";".join(group["station_id"]),
                    value_obs=group["obs_value"].mean(), value_model=group["model_value"].mean(),
                    residual=residuals.mean(), residual_abs_mean=residuals.abs().mean(),
                    residual_rms=np.sqrt((residuals ** 2).mean()),
                    normalized_residual_rms=np.sqrt(((residuals / group["sigma"]) ** 2).mean()),
                    sigma=group["sigma"].mean(), log_weight=ll, log_likelihood=ll,
                )
            rows.append(row)
    weights_df = pd.DataFrame(rows)
    if evidence_only:
        weights_df = weights_df.drop(columns="log_weight")
    else:
        weights_df["weight"] = weights_df.groupby("unit_id")["log_weight"].transform(lambda w: normalize_log_weights(w.to_numpy()))
    if not evidence_only and not diagnostics_df.empty:
        diagnostics_df = diagnostics_df.merge(
            weights_df[["unit_id", "member_id", "weight", "log_weight"]], on=["unit_id", "member_id"], validate="many_to_one",
        ).rename(columns={"weight": "final_weight", "log_weight": "final_log_weight"})
    diagnostics_df = diagnostics_df.sort_values(["station_id", "member_id"]).reset_index(drop=True)
    if unit_grid is None:
        weights_df = weights_df.drop(columns="unit_id")
        diagnostics_df = diagnostics_df.drop(columns="unit_id")
    return StationAssimilationResult(weights=weights_df, diagnostics=diagnostics_df, transfer_diagnostics=transfer_diagnostics)


def assimilate_station_hs_for_date(
    *,
    setup_dir: Path,
    step_dir: Path,
    ensemble: str,
    date: datetime,
    station_ids: tuple[str, ...] = (),
    unit_grid: np.ndarray | None = None,
    evidence_only: bool = False,
    terrain_prior: pd.DataFrame | None = None,
) -> StationAssimilationResult:
    """Assimilate station snow depth (HS) observations for one DA date."""
    return assimilate_station_for_date(
        setup_dir=setup_dir,
        step_dir=step_dir,
        ensemble=ensemble,
        date=date,
        station_ids=station_ids, unit_grid=unit_grid, terrain_prior=terrain_prior, evidence_only=evidence_only,
        variable="station_hs",
    )


def assimilate_station_swe_for_date(
    *,
    setup_dir: Path,
    step_dir: Path,
    ensemble: str,
    date: datetime,
    station_ids: tuple[str, ...] = (),
    unit_grid: np.ndarray | None = None,
    evidence_only: bool = False,
) -> StationAssimilationResult:
    """Assimilate station SWE observations for one DA date."""
    return assimilate_station_for_date(
        setup_dir=setup_dir,
        step_dir=step_dir,
        ensemble=ensemble,
        date=date,
        station_ids=station_ids, unit_grid=unit_grid, evidence_only=evidence_only,
        variable="station_swe",
    )
