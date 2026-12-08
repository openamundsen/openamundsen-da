"""Benchmark case extraction for supported observation families."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date, datetime
from pathlib import Path
from typing import Iterable

import numpy as np
import pandas as pd
from loguru import logger

from openamundsen_da.benchmark.extract.station_roles import StationRoles
from openamundsen_da.core.env import _read_yaml_file
from openamundsen_da.io.paths import find_project_yaml, list_member_dirs, list_steps_sorted, read_step_config
from openamundsen_da.util.terrain_weights import uses_terrain_weights, unit_weight_table
from openamundsen_da.methods.pf.weights import load_prior_weights
from openamundsen_da.methods.viz.fraction_series import (
    load_named_member_series,
    load_open_loop_fraction_series,
)
from openamundsen_da.observer.fraction_obs import resolve_obs_product_tag
from openamundsen_da.observer.summary_paths import resolve_fraction_summary_path
from openamundsen_da.util.da_events import AssimilationEvent, load_assimilation_events, load_assimilation_schedule
from openamundsen_da.util.da_observables import weights_csv_name
from openamundsen_da.util.observation_time import (
    ModelClockConfig,
    SeriesTimeMatch,
    SeriesTimeUnavailableError,
    load_model_clock_config,
    match_series_value_to_model_time,
    model_timezone,
)
from openamundsen_da.util.station_da import (
    is_station_variable,
    load_station_assimilation_config,
    read_station_metadata,
    resolve_station_sigma_base,
    station_ids_disabled_for_role,
    station_observation_csvs,
    station_variable_spec,
)
from openamundsen_da.util.ts import parse_datetime_opt, read_timeseries_csv
SUPPORTED_BENCHMARK_VARIABLES = ("scf", "wet_snow", "wet_snow_line", "station_hs", "station_swe")


@dataclass(frozen=True)
class BenchmarkVariableSpec:
    variable: str
    kind: str
    obs_value_col: str
    model_value_col: str
    summary_filename: str | None = None
    member_filename: str | None = None


@dataclass(frozen=True)
class RawBenchmarkCase:
    score_set: str
    variable: str
    stream: str
    timestamp: pd.Timestamp
    obs_id: str
    step_name: str | None
    obs_value: float
    open_loop_value: float
    da_informed_values: tuple[float, ...] | None
    prior_values: tuple[float, ...] | None
    posterior_values: tuple[float, ...] | None
    posterior_weights: tuple[float, ...] | None
    sigma_base: float | None = None
    da_informed_weights: tuple[float, ...] | None = None
    prior_weights: tuple[float, ...] | None = None

    def __post_init__(self) -> None:
        """Make manually constructed raw cases explicitly uniform by default."""
        for values_name, weights_name in (
            ("da_informed_values", "da_informed_weights"),
            ("prior_values", "prior_weights"),
        ):
            values = getattr(self, values_name)
            weights = getattr(self, weights_name)
            if values is not None and weights is None:
                if not values:
                    raise ValueError(f"{values_name} must not be empty")
                uniform = tuple(float(1.0 / len(values)) for _ in values)
                object.__setattr__(self, weights_name, uniform)


@dataclass(frozen=True)
class AnalysisEventContext:
    variable: str
    event_date: date
    step_dir: Path
    step_name: str
    assimilation_dt: datetime
    product: str


@dataclass(frozen=True)
class StepWindow:
    step_name: str
    start: pd.Timestamp
    end: pd.Timestamp


_SPECS = {
    "scf": BenchmarkVariableSpec(
        variable="scf",
        kind="fraction",
        obs_value_col="scf",
        model_value_col="scf",
        summary_filename="scf_summary.csv",
        member_filename="point_scf_roi.csv",
    ),
    "wet_snow": BenchmarkVariableSpec(
        variable="wet_snow",
        kind="fraction",
        obs_value_col="wet_snow_fraction",
        model_value_col="wet_snow_fraction",
        summary_filename="wet_snow_summary.csv",
        member_filename="point_wet_snow_roi.csv",
    ),
    "wet_snow_line": BenchmarkVariableSpec(
        variable="wet_snow_line",
        kind="fraction",
        obs_value_col="wet_snow_line",
        model_value_col="wet_snow_line",
        summary_filename="wet_snow_line_diagnostics.csv",
        member_filename="point_wet_snow_line_roi.csv",
    ),
    "station_hs": BenchmarkVariableSpec(
        variable="station_hs",
        kind="station",
        obs_value_col="snow_depth",
        model_value_col="snow_depth",
    ),
    "station_swe": BenchmarkVariableSpec(
        variable="station_swe",
        kind="station",
        obs_value_col="swe",
        model_value_col="swe",
    ),
}


def normalize_benchmark_variable(variable: str) -> str:
    key = str(variable).strip().lower()
    if key == "wet_snow_fraction":
        return "wet_snow"
    return key


def benchmark_variable_spec(variable: str) -> BenchmarkVariableSpec:
    key = normalize_benchmark_variable(variable)
    if key not in _SPECS:
        raise ValueError(f"Unsupported benchmark variable: {variable!r}")
    return _SPECS[key]


def benchmark_supported_variables() -> tuple[str, ...]:
    return SUPPORTED_BENCHMARK_VARIABLES


def project_window(project_dir: Path) -> tuple[date, date]:
    cfg = _read_yaml_file(find_project_yaml(project_dir)) or {}
    start_dt = parse_datetime_opt(str(cfg.get("start_date")))
    end_dt = parse_datetime_opt(str(cfg.get("end_date")))
    if start_dt is None or end_dt is None:
        raise ValueError(f"Project YAML missing valid start_date/end_date under {project_dir}")
    return start_dt.date(), end_dt.date()


def step_windows(project_dir: Path) -> list[StepWindow]:
    windows: list[StepWindow] = []
    for step_dir in list_steps_sorted(project_dir):
        cfg = read_step_config(step_dir) or {}
        start_dt = parse_datetime_opt(str(cfg.get("start_date")))
        end_dt = parse_datetime_opt(str(cfg.get("end_date")))
        if start_dt is None or end_dt is None:
            raise ValueError(f"Step {step_dir.name} is missing valid start_date/end_date")
        windows.append(
            StepWindow(
                step_name=step_dir.name,
                start=pd.Timestamp(start_dt),
                end=pd.Timestamp(end_dt),
            )
        )
    return windows


def event_dates_by_variable(project_dir: Path) -> dict[str, set[date]]:
    return _event_dates(load_assimilation_events(project_dir))


def _event_dates(events: Iterable[AssimilationEvent]) -> dict[str, set[date]]:
    out: dict[str, set[date]] = {}
    for ev in events:
        out.setdefault(normalize_benchmark_variable(ev.variable), set()).add(ev.date)
    return out


def analysis_event_contexts(project_dir: Path, *, variables: Iterable[str] | None = None) -> list[AnalysisEventContext]:
    return _event_contexts(project_dir, load_assimilation_events(project_dir), variables=variables)


def _event_contexts(
    project_dir: Path, events: list[AssimilationEvent], *, variables: Iterable[str] | None = None,
) -> list[AnalysisEventContext]:
    selected = None
    if variables is not None:
        selected = {normalize_benchmark_variable(v) for v in variables}

    steps = list_steps_sorted(project_dir)
    contexts: list[AnalysisEventContext] = []
    for idx, ev in enumerate(events[: min(len(events), len(steps))]):
        if selected is not None and normalize_benchmark_variable(ev.variable) not in selected:
            continue
        step_dir = steps[idx]
        cfg = read_step_config(step_dir) or {}
        start_dt = parse_datetime_opt(str(cfg.get("start_date")))
        if start_dt is None:
            raise ValueError(f"Step {step_dir.name} is missing a valid start_date")
        contexts.append(
            AnalysisEventContext(
                variable=ev.variable,
                event_date=ev.date,
                step_dir=step_dir,
                step_name=step_dir.name,
                assimilation_dt=datetime.combine(ev.date, pd.Timestamp(start_dt).time()),
                product=ev.product,
            )
        )
    return contexts


def _station_roles(
    contexts: list[AnalysisEventContext], reservations: list[dict], selected: set[str],
    model_clock: ModelClockConfig, spatial: bool,
) -> StationRoles:
    roles = StationRoles(model_timezone(model_clock.timezone))
    roles.add_reservations(reservations)
    for context in contexts:
        if context.variable in selected and is_station_variable(context.variable):
            roles.add_event(context, spatial=spatial)
    return roles


def _has_active_station_link(variable: str, *, obs_date: date, first_event_dates: dict[str, date]) -> bool:
    if not is_station_variable(variable):
        return False
    return any(
        is_station_variable(other_variable) and other_variable != variable and first_date <= obs_date
        for other_variable, first_date in first_event_dates.items()
    )


def _obs_stream(
    variable: str,
    timestamp: pd.Timestamp,
    event_dates: dict[str, set[date]],
    *,
    first_event_dates: dict[str, date],
) -> str:
    obs_date = timestamp.date()
    variable_dates = event_dates.get(variable, set())
    if obs_date in variable_dates:
        return "assimilation_fit"
    first_variable_date = first_event_dates.get(variable)
    if first_variable_date is not None and first_variable_date < obs_date:
        return "semi_independent"
    if _has_active_station_link(variable, obs_date=obs_date, first_event_dates=first_event_dates):
        return "semi_independent"
    return "independent"


def _match_step_name(timestamp: pd.Timestamp, windows: list[StepWindow]) -> str | None:
    for window in windows:
        if window.start <= timestamp <= window.end:
            return window.step_name
        if window.start.date() <= timestamp.date() <= window.end.date():
            return window.step_name
    return None


def _series_from_open_loop_df(df: pd.DataFrame | None, value_col: str) -> pd.Series | None:
    if df is None or df.empty or value_col not in df.columns:
        return None
    series = df.set_index("date")[value_col].dropna().sort_index()
    return None if series.empty else series


def _series_exact_value(series: pd.Series | None, timestamp: pd.Timestamp, *, zone=None) -> float | None:
    if series is None:
        return None
    if zone is not None and (timestamp.tz is not None or series.index.tz is not None):
        stamp = timestamp.tz_localize(zone) if timestamp.tz is None else timestamp
        timestamp = (stamp.tz_convert(zone).tz_localize(None) if series.index.tz is None
                     else stamp.tz_convert(series.index.tz))
    try:
        value = series.loc[timestamp]
    except KeyError:
        return None
    if isinstance(value, pd.Series):
        value = value.iloc[-1]
    try:
        f = float(value)
    except Exception:
        return None
    if not pd.notna(f):
        return None
    return f


def _matched_series_value(
    series: pd.Series | None,
    timestamp: pd.Timestamp,
    *,
    model_clock: ModelClockConfig,
    require_exact: bool,
) -> SeriesTimeMatch | None:
    if series is None or series.empty:
        return None
    try:
        matched = match_series_value_to_model_time(
            series,
            model_time=timestamp,
            timestep=model_clock.timestep,
            timezone_config=model_clock.timezone,
            require_exact=require_exact,
        )
    except SeriesTimeUnavailableError:
        return None
    return matched


def _fraction_summary_rows(
    *,
    setup_dir: Path,
    project_dir: Path,
    variable: str,
    start_date: date,
    end_date: date,
) -> pd.DataFrame:
    spec = benchmark_variable_spec(variable)
    assert spec.summary_filename is not None
    if variable == "scf":
        resolve_obs_product_tag("scf", setup_dir=setup_dir, project_dir=project_dir)
    elif variable in {"wet_snow", "wet_snow_line"}:
        resolve_obs_product_tag("wet_snow", setup_dir=setup_dir, project_dir=project_dir)
    summary_path = resolve_fraction_summary_path(setup_dir, project_dir, spec.summary_filename)
    if not summary_path.is_file():
        raise FileNotFoundError(f"Benchmark summary CSV not found for {variable}: {summary_path}")
    df = pd.read_csv(summary_path, parse_dates=["date"])
    if spec.obs_value_col not in df.columns:
        raise ValueError(f"{summary_path} missing required column {spec.obs_value_col!r}")
    df = df.dropna(subset=[spec.obs_value_col]).copy()
    df["date"] = pd.to_datetime(df["date"])
    mask = (df["date"].dt.date >= start_date) & (df["date"].dt.date <= end_date)
    return df.loc[mask].sort_values("date").reset_index(drop=True)


def _station_observation_series(
    *,
    setup_dir: Path,
    project_dir: Path,
    variable: str,
    start_date: date,
    end_date: date,
    zone,
) -> dict[str, pd.Series]:
    spec = station_variable_spec(variable)
    station_cfg = load_station_assimilation_config(setup_dir, project_dir)
    metadata_df = read_station_metadata(station_cfg.metadata_path)
    disabled_station_ids = station_ids_disabled_for_role(metadata_df, "benchmark")
    out: dict[str, pd.Series] = {}
    for csv_path in station_observation_csvs(station_cfg.obs_dir):
        station_id = csv_path.stem.strip().lower()
        if station_id in disabled_station_ids:
            continue
        try:
            df = read_timeseries_csv(csv_path, "time", [spec.obs_column])
        except Exception:
            df = read_timeseries_csv(csv_path, "date", [spec.obs_column])
        series = df[spec.obs_column]
        dates = series.index.date if series.index.tz is None else series.index.tz_convert(zone).date
        series = series[np.isfinite(series) & (series >= 0) & (dates >= start_date) & (dates <= end_date)]
        if not series.empty:
            out[station_id] = series
    return out


def _open_loop_series_for_variable(project_dir: Path, variable: str, *, station_id: str | None = None) -> pd.Series | None:
    spec = benchmark_variable_spec(variable)
    if spec.kind == "fraction":
        assert spec.member_filename is not None
        df = load_open_loop_fraction_series(project_dir, spec.member_filename, spec.model_value_col)
        return _series_from_open_loop_df(df, spec.model_value_col)
    if station_id is None:
        raise ValueError(f"station_id is required for station benchmark variable {variable!r}")
    df = load_open_loop_fraction_series(project_dir, f"point_{station_id}.csv", spec.model_value_col)
    return _series_from_open_loop_df(df, spec.model_value_col)


def _named_member_series_for_variable(
    project_dir: Path,
    variable: str,
    *,
    station_id: str | None = None,
) -> dict[str, pd.Series]:
    spec = benchmark_variable_spec(variable)
    if spec.kind == "fraction":
        assert spec.member_filename is not None
        return load_named_member_series(project_dir, spec.member_filename, spec.model_value_col)
    if station_id is None:
        raise ValueError(f"station_id is required for station benchmark variable {variable!r}")
    return load_named_member_series(project_dir, f"point_{station_id}.csv", spec.model_value_col)


def _member_values_exact(named_series: dict[str, pd.Series], timestamp: pd.Timestamp, *, zone=None) -> dict[str, float]:
    values: dict[str, float] = {}
    for member_id, series in named_series.items():
        value = _series_exact_value(series, timestamp, zone=zone)
        if value is not None:
            values[member_id] = value
    return values


def _member_values_at_model_time(
    named_series: dict[str, pd.Series],
    timestamp: pd.Timestamp,
    *,
    model_clock: ModelClockConfig,
) -> tuple[pd.Timestamp, dict[str, float]] | None:
    values: dict[str, float] = {}
    for member_id, series in named_series.items():
        matched = _matched_series_value(
            series,
            timestamp,
            model_clock=model_clock,
            require_exact=True,
        )
        if matched is None:
            return None
        values[member_id] = matched.value
    if not values:
        return None
    # Exact matching above already proves that every series represents this
    # model-clock instant. Return the requested clock value so equivalent naive
    # and timezone-aware CSV timestamps cannot compare unequal downstream.
    return pd.Timestamp(timestamp), values


def _station_sigma_context(
    *,
    setup_dir: Path,
    project_dir: Path,
) -> tuple:
    config = load_station_assimilation_config(setup_dir, project_dir)
    metadata_df = read_station_metadata(config.metadata_path)
    return config, metadata_df


def _station_case_sigma_base(
    *,
    setup_dir: Path,
    project_dir: Path,
    variable: str,
    station_id: str,
    obs_value: float,
    sigma_context: tuple | None,
) -> float:
    config, metadata_df = sigma_context or _station_sigma_context(
        setup_dir=setup_dir,
        project_dir=project_dir,
    )
    sigma_terms = resolve_station_sigma_base(
        station_id=station_id,
        obs_value=float(obs_value),
        variable=variable,
        config=config,
        metadata_df=metadata_df,
    )
    return float(sigma_terms.sigma_base)


def _weights_for_event(step_dir: Path, variable: str, assimilation_dt: datetime) -> pd.DataFrame:
    weights_path = step_dir / "assim" / weights_csv_name(variable, assimilation_dt)
    if not weights_path.is_file():
        raise FileNotFoundError(f"Benchmark weights CSV not found: {weights_path}")
    df = pd.read_csv(weights_path)
    if "member_id" not in df.columns or "weight" not in df.columns:
        raise ValueError(f"{weights_path} must contain member_id and weight columns")
    out = df.copy()
    out["member_id"] = out["member_id"].astype(str)
    out["weight"] = pd.to_numeric(out["weight"], errors="coerce")
    out = out.dropna(subset=["member_id", "weight"]).sort_values("member_id").reset_index(drop=True)
    if out.empty:
        raise ValueError(f"{weights_path} contains no usable member weights")
    return out


def _prior_weights_for_members(step_dir: Path, member_ids: list[str]) -> tuple[float, ...]:
    ledger = load_prior_weights(step_dir).set_index("member_id")
    missing = sorted(set(member_ids) - set(ledger.index.astype(str)))
    if missing:
        raise ValueError(f"PF prior weights are missing benchmark members: {', '.join(missing)}")
    selected = pd.to_numeric(ledger.loc[member_ids, "weight"], errors="raise").astype(float)
    total = float(selected.sum())
    if not total > 0.0:
        raise ValueError("Available benchmark members have zero total PF weight")
    return tuple(float(value / total) for value in selected)


def _weights_column_for_members(
    weights_df: pd.DataFrame,
    member_ids: list[str],
    *,
    column: str,
) -> tuple[float, ...]:
    if column not in weights_df.columns:
        raise ValueError(f"Event weights are missing required {column!r} column")
    indexed = weights_df.set_index("member_id")
    missing = sorted(set(member_ids) - set(indexed.index.astype(str)))
    if missing:
        raise ValueError(f"Event weights are missing members for {column}: {', '.join(missing)}")
    return tuple(float(indexed.loc[member_id, column]) for member_id in member_ids)


def _assimilated_fraction_values_from_weights(
    weights_df: pd.DataFrame,
) -> tuple[pd.Timestamp | None, float, float, dict[str, float]] | None:
    """Return exact observation, open-loop and member H(x) values from event weights."""
    if "value_model" not in weights_df.columns or "value_obs" not in weights_df.columns:
        return None
    required = ["member_id", "value_model", "value_obs", "open_loop_value"]
    if not set(required).issubset(weights_df.columns):
        return None
    working = weights_df[required].copy()
    working["value_model"] = pd.to_numeric(working["value_model"], errors="coerce")
    working["value_obs"] = pd.to_numeric(working["value_obs"], errors="coerce")
    working["open_loop_value"] = pd.to_numeric(working["open_loop_value"], errors="coerce")
    working = working.dropna(subset=required)
    if working.empty:
        return None
    obs_values = working["value_obs"].dropna().unique()
    if len(obs_values) != 1:
        raise ValueError("Fraction weights must contain exactly one finite value_obs")
    open_loop_values = working["open_loop_value"].dropna().unique()
    if len(open_loop_values) != 1:
        raise ValueError("Fraction weights must contain exactly one finite open_loop_value")
    timestamp = None
    if "matched_model_time" in weights_df.columns:
        stamps = pd.to_datetime(weights_df["matched_model_time"], errors="coerce").dropna().unique()
        if len(stamps) > 1:
            raise ValueError("Fraction weights contain inconsistent matched_model_time values")
        if len(stamps) == 1:
            timestamp = pd.Timestamp(stamps[0])
    member_values = {str(row.member_id): float(row.value_model) for row in working.itertuples(index=False)}
    return timestamp, float(obs_values[0]), float(open_loop_values[0]), member_values


def _aligned_posterior(
    member_values: dict[str, float],
    weights_df: pd.DataFrame,
    *,
    variable: str,
    timestamp: pd.Timestamp,
) -> tuple[tuple[float, ...], tuple[float, ...]]:
    values: list[float] = []
    weights: list[float] = []
    missing: list[str] = []
    for row in weights_df.itertuples(index=False):
        member_id = str(row.member_id)
        if member_id not in member_values:
            missing.append(member_id)
            continue
        values.append(float(member_values[member_id]))
        weights.append(float(row.weight))
    if missing:
        raise ValueError(
            f"Missing member values for weighted posterior {variable} at {timestamp.date()}: {', '.join(sorted(missing))}"
        )
    if not values:
        raise ValueError(f"No aligned member values found for weighted posterior {variable} at {timestamp.date()}")
    return tuple(values), tuple(weights)


def _station_units(setup_dir, project_dir):
    from openamundsen_da.methods.pf.assimilate_station import station_terrain_units
    from openamundsen_da.terrain_units import read_terrain_unit_grid

    return station_terrain_units(setup_dir, project_dir, read_terrain_unit_grid(project_dir))


def _unit_fraction_cases(ctx, events_by_var, first_dates, local):
    """Score only accepted terrain fractions on the footprint used by the filter."""
    from openamundsen_da.methods.pf.terrain_analysis import terrain_analysis_paths

    evidence = pd.read_csv(terrain_analysis_paths(ctx.step_dir)[1])
    rows = local.merge(
        evidence[["unit_id", "member_id", "value_obs", "value_model", "open_loop_value", "matched_model_time"]],
        on=["unit_id", "member_id"], validate="one_to_one",
    )
    out = []
    for unit, group in rows.loc[rows["accepted"]].groupby("unit_id"):
        model = tuple(group["value_model"])
        time = pd.Timestamp(group["matched_model_time"].iloc[0])
        out.append(RawBenchmarkCase(
            score_set="analysis", variable=ctx.variable,
            stream=_obs_stream(ctx.variable, time, events_by_var, first_event_dates=first_dates),
            timestamp=time, obs_id=f"terrain_unit_{unit}", step_name=ctx.step_name,
            obs_value=float(group["value_obs"].iloc[0]), open_loop_value=float(group["open_loop_value"].iloc[0]),
            da_informed_values=None, prior_values=model, posterior_values=model,
            posterior_weights=tuple(group["weight"]), prior_weights=tuple(group["prior_weight"]),
        ))
    return out


def extract_continuous_cases(
    *,
    project_dir: Path,
    setup_dir: Path,
    variables: Iterable[str],
) -> list[RawBenchmarkCase]:
    start_date, end_date = project_window(project_dir)
    windows = step_windows(project_dir)
    events, reservations = load_assimilation_schedule(project_dir)
    events_by_var = _event_dates(events)
    first_event_dates = {var: min(dates) for var, dates in events_by_var.items()}
    out: list[RawBenchmarkCase] = []
    station_sigma_context = None
    spatial = uses_terrain_weights(project_dir)
    station_units = None
    terrain_priors = {}

    selected = {benchmark_variable_spec(v).variable for v in variables}
    roles = None
    if any(is_station_variable(var) for var in selected):
        roles = _station_roles(
            _event_contexts(project_dir, events, variables=selected), reservations, selected,
            load_model_clock_config(setup_dir), spatial,
        )
    for variable in sorted(selected):
        spec = benchmark_variable_spec(variable)
        if spec.kind == "fraction":
            if spatial:
                # Local fraction analyses are scored on the observed footprint for each unit.
                continue
            obs_df = _fraction_summary_rows(
                setup_dir=setup_dir,
                project_dir=project_dir,
                variable=variable,
                start_date=start_date,
                end_date=end_date,
            )
            open_loop_series = _open_loop_series_for_variable(project_dir, variable)
            named_series = _named_member_series_for_variable(project_dir, variable)
            if open_loop_series is None or not named_series:
                logger.warning("Skipping continuous benchmark for {}: missing model-side series", variable)
                continue
            for row in obs_df.itertuples(index=False):
                timestamp = pd.Timestamp(row.date)
                obs_value = float(getattr(row, spec.obs_value_col))
                open_loop_value = _series_exact_value(open_loop_series, timestamp)
                member_values = _member_values_exact(named_series, timestamp)
                if open_loop_value is None or not member_values:
                    logger.warning("Skipping {} benchmark case at {}: missing model values", variable, timestamp.date())
                    continue
                ordered_member_ids = sorted(member_values)
                step_name = _match_step_name(timestamp, windows)
                if step_name is None:
                    raise ValueError(f"Could not match benchmark timestamp {timestamp} to a PF step")
                out.append(
                    RawBenchmarkCase(
                        score_set="continuous",
                        variable=variable,
                        stream=_obs_stream(
                            variable,
                            timestamp,
                            events_by_var,
                            first_event_dates=first_event_dates,
                        ),
                        timestamp=timestamp,
                        obs_id="roi",
                        step_name=step_name,
                        obs_value=obs_value,
                        open_loop_value=open_loop_value,
                        da_informed_values=tuple(member_values[mid] for mid in ordered_member_ids),
                        prior_values=None,
                        posterior_values=None,
                        posterior_weights=None,
                        da_informed_weights=_prior_weights_for_members(
                            project_dir / "steps" / step_name,
                            ordered_member_ids,
                        ),
                    )
                )
            continue

        if station_sigma_context is None:
            station_sigma_context = _station_sigma_context(setup_dir=setup_dir, project_dir=project_dir)
        obs_series_by_station = _station_observation_series(
            setup_dir=setup_dir,
            project_dir=project_dir,
            variable=variable,
            start_date=start_date,
            end_date=end_date,
            zone=roles.zone,
        )
        if not obs_series_by_station:
            logger.warning("Skipping continuous benchmark for {}: no station observations found", variable)
            continue
        for station_id, obs_series in sorted(obs_series_by_station.items()):
            if spatial and station_units is None:
                station_units = _station_units(setup_dir, project_dir)
            if spatial and station_id not in station_units:
                continue
            open_loop_series = _open_loop_series_for_variable(project_dir, variable, station_id=station_id)
            named_series = _named_member_series_for_variable(project_dir, variable, station_id=station_id)
            if open_loop_series is None or not named_series:
                logger.warning("Skipping {} benchmark for station {}: missing model-side series", variable, station_id)
                continue
            for timestamp, obs_value in obs_series.items():
                timestamp = pd.Timestamp(timestamp)
                model_time = timestamp if timestamp.tz is None else timestamp.tz_convert(roles.zone).tz_localize(None)
                open_loop_value = _series_exact_value(open_loop_series, timestamp, zone=roles.zone)
                member_values = _member_values_exact(named_series, timestamp, zone=roles.zone)
                if open_loop_value is None or not member_values:
                    continue
                ordered_member_ids = sorted(member_values)
                step_name = _match_step_name(model_time, windows)
                if step_name is None:
                    raise ValueError(f"Could not match benchmark timestamp {timestamp} to a PF step")
                if spatial:
                    step = project_dir / "steps" / step_name
                    if step_name not in terrain_priors:
                        member_ids = [p.name for p in list_member_dirs(step, "prior")]
                        terrain_priors[step_name] = unit_weight_table(step, member_ids, posterior=False)
                    table = terrain_priors[step_name]
                    weights = (None if table is None else tuple(table.loc[station_units[station_id], ordered_member_ids]))
                else:
                    weights = _prior_weights_for_members(project_dir / "steps" / step_name, ordered_member_ids)
                out.append(
                    RawBenchmarkCase(
                        score_set="continuous",
                        variable=variable,
                        stream=roles.stream(
                            variable, station_id, timestamp, (timestamp,), (float(obs_value),),
                            float(obs_value), model_time.date(),
                            _obs_stream(variable, model_time, events_by_var, first_event_dates=first_event_dates),
                        ),
                        timestamp=model_time,
                        obs_id=station_id,
                        step_name=step_name,
                        obs_value=float(obs_value),
                        open_loop_value=open_loop_value,
                        da_informed_values=tuple(member_values[mid] for mid in ordered_member_ids),
                        prior_values=None,
                        posterior_values=None,
                        posterior_weights=None,
                        sigma_base=_station_case_sigma_base(
                            setup_dir=setup_dir,
                            project_dir=project_dir,
                            variable=variable,
                            station_id=station_id,
                            obs_value=float(obs_value),
                            sigma_context=station_sigma_context,
                        ),
                        da_informed_weights=weights,
                    )
                )
    return out


def extract_analysis_cases(
    *,
    project_dir: Path,
    setup_dir: Path,
    variables: Iterable[str],
) -> list[RawBenchmarkCase]:
    selected = {benchmark_variable_spec(v).variable for v in variables}
    start_date, end_date = project_window(project_dir)
    windows = step_windows(project_dir)
    model_clock = load_model_clock_config(setup_dir)
    out: list[RawBenchmarkCase] = []

    spatial = uses_terrain_weights(project_dir)
    station_units = None
    fraction_obs_cache: dict[str, pd.DataFrame] = {}
    station_obs_cache: dict[str, dict[str, pd.Series]] = {}
    open_loop_cache: dict[tuple[str, str | None], pd.Series | None] = {}
    members_cache: dict[tuple[str, str | None], dict[str, pd.Series]] = {}
    station_sigma_context = None

    events, reservations = load_assimilation_schedule(project_dir)
    events_by_var = _event_dates(events)
    first_event_dates = {var: min(dates) for var, dates in events_by_var.items()}

    contexts = _event_contexts(project_dir, events)
    roles = _station_roles(contexts, reservations, selected, model_clock, spatial)
    for ctx in contexts:
        if not (start_date <= ctx.event_date <= end_date):
            continue
        if spatial:
            from openamundsen_da.methods.pf.terrain_analysis import load_terrain_analysis
            local = load_terrain_analysis(ctx.step_dir)
        else:
            weights_df = _weights_for_event(ctx.step_dir, ctx.variable, ctx.assimilation_dt)

        for benchmark_variable in sorted(selected):
            spec = benchmark_variable_spec(benchmark_variable)
            stream: str | None = None

            if spec.kind == "fraction":
                if spatial:
                    if benchmark_variable == ctx.variable:
                        out.extend(_unit_fraction_cases(ctx, events_by_var, first_event_dates, local))
                    continue
                if benchmark_variable == ctx.variable:
                    assimilated_values = _assimilated_fraction_values_from_weights(weights_df)
                    if assimilated_values is None:
                        logger.warning(
                            "Skipping analysis benchmark for {} on {}: no finite exact event H(x) scalars",
                            benchmark_variable,
                            ctx.event_date,
                        )
                        continue
                    matched_time, obs_value, open_loop_value, member_values = assimilated_values
                    timestamp = matched_time or pd.Timestamp(ctx.event_date)
                    finite_member_ids = set(member_values)
                    filtered_weights = weights_df[weights_df["member_id"].astype(str).isin(finite_member_ids)].copy()
                    weight_sum = pd.to_numeric(filtered_weights["weight"], errors="coerce").sum()
                    if not pd.notna(weight_sum) or float(weight_sum) <= 0.0:
                        logger.warning(
                            "Skipping analysis benchmark for {} on {}: no positive posterior weight on finite members",
                            benchmark_variable,
                            ctx.event_date,
                        )
                        continue
                    filtered_weights["weight"] = pd.to_numeric(filtered_weights["weight"], errors="coerce") / float(weight_sum)
                    ordered_member_ids = sorted(member_values)
                    prior_values = tuple(member_values[mid] for mid in ordered_member_ids)
                    prior_weights = _weights_column_for_members(
                        weights_df,
                        ordered_member_ids,
                        column="prior_weight",
                    )
                    posterior_values, posterior_weights = _aligned_posterior(
                        member_values,
                        filtered_weights,
                        variable=benchmark_variable,
                        timestamp=timestamp,
                    )
                    stream = _obs_stream(
                        benchmark_variable,
                        timestamp,
                        events_by_var,
                        first_event_dates=first_event_dates,
                    )
                    out.append(
                        RawBenchmarkCase(
                            score_set="analysis",
                            variable=benchmark_variable,
                            stream=stream,
                            timestamp=timestamp,
                            obs_id="roi",
                            step_name=_match_step_name(timestamp, windows) or ctx.step_name,
                            obs_value=obs_value,
                            open_loop_value=open_loop_value,
                            da_informed_values=None,
                            prior_values=prior_values,
                            posterior_values=posterior_values,
                            posterior_weights=posterior_weights,
                            prior_weights=prior_weights,
                        )
                    )
                    continue
                if benchmark_variable not in fraction_obs_cache:
                    fraction_obs_cache[benchmark_variable] = _fraction_summary_rows(
                        setup_dir=setup_dir,
                        project_dir=project_dir,
                        variable=benchmark_variable,
                        start_date=start_date,
                        end_date=end_date,
                    )
                obs_df = fraction_obs_cache[benchmark_variable]
                match = obs_df.loc[obs_df["date"].dt.date == ctx.event_date]
                if match.empty:
                    logger.warning(
                        "Skipping analysis benchmark for {} on {}: missing observation row",
                        benchmark_variable,
                        ctx.event_date,
                    )
                    continue
                obs_row = match.iloc[-1]
                obs_value = float(obs_row[spec.obs_value_col])
                timestamp = pd.Timestamp(obs_row["date"])
                key = (benchmark_variable, None)
                if key not in open_loop_cache:
                    open_loop_cache[key] = _open_loop_series_for_variable(project_dir, benchmark_variable)
                if key not in members_cache:
                    members_cache[key] = _named_member_series_for_variable(project_dir, benchmark_variable)
                open_loop_value = _series_exact_value(open_loop_cache[key], timestamp)
                member_values = _member_values_exact(members_cache[key], timestamp)
                if open_loop_value is None or not member_values:
                    raise ValueError(f"Missing model values for analysis benchmark {benchmark_variable} on {ctx.event_date}")
                if benchmark_variable == "wet_snow_line":
                    missing_member_ids = sorted(
                        {
                            str(row.member_id)
                            for row in weights_df.itertuples(index=False)
                            if str(row.member_id) not in member_values
                        }
                    )
                    if missing_member_ids:
                        logger.warning(
                            "Skipping analysis benchmark for wet_snow_line on {}: missing model values for weighted posterior member(s): {}",
                            ctx.event_date,
                            ", ".join(missing_member_ids),
                        )
                        continue
                ordered_member_ids = sorted(member_values)
                prior_values = tuple(member_values[mid] for mid in ordered_member_ids)
                prior_weights = _weights_column_for_members(
                    weights_df,
                    ordered_member_ids,
                    column="prior_weight",
                )
                posterior_values, posterior_weights = _aligned_posterior(
                    member_values,
                    weights_df,
                    variable=benchmark_variable,
                    timestamp=timestamp,
                )
                stream = _obs_stream(
                    benchmark_variable,
                    timestamp,
                    events_by_var,
                    first_event_dates=first_event_dates,
                )
                out.append(
                    RawBenchmarkCase(
                        score_set="analysis",
                        variable=benchmark_variable,
                        stream=stream,
                        timestamp=timestamp,
                        obs_id="roi",
                        step_name=_match_step_name(timestamp, windows) or ctx.step_name,
                        obs_value=obs_value,
                        open_loop_value=open_loop_value,
                        da_informed_values=None,
                        prior_values=prior_values,
                        posterior_values=posterior_values,
                        posterior_weights=posterior_weights,
                        prior_weights=prior_weights,
                    )
                )
                continue

            if benchmark_variable not in station_obs_cache:
                # The likelihood can use bracketing readings outside the project dates.
                margin = (model_clock.timestep / 2).ceil("D").to_pytimedelta()
                station_obs_cache[benchmark_variable] = _station_observation_series(
                    setup_dir=setup_dir,
                    project_dir=project_dir,
                    variable=benchmark_variable,
                    start_date=start_date - margin,
                    end_date=end_date + margin,
                    zone=roles.zone,
                )
            for station_id, obs_series in sorted(station_obs_cache[benchmark_variable].items()):
                if spatial:
                    if station_units is None:
                        station_units = _station_units(setup_dir, project_dir)
                    if station_id not in station_units:
                        continue
                    weights_df = local.loc[local["unit_id"] == station_units[station_id]]
                key = (benchmark_variable, station_id)
                if key not in open_loop_cache:
                    open_loop_cache[key] = _open_loop_series_for_variable(
                        project_dir,
                        benchmark_variable,
                        station_id=station_id,
                    )
                if key not in members_cache:
                    members_cache[key] = _named_member_series_for_variable(
                        project_dir,
                        benchmark_variable,
                        station_id=station_id,
                    )
                open_loop_series = open_loop_cache[key]
                named_series = members_cache[key]
                if open_loop_series is None or not named_series:
                    continue
                event_time = pd.Timestamp(ctx.assimilation_dt)
                obs_match = _matched_series_value(
                    obs_series,
                    event_time,
                    model_clock=model_clock,
                    require_exact=False,
                )
                open_loop_match = _matched_series_value(
                    open_loop_series,
                    event_time,
                    model_clock=model_clock,
                    require_exact=True,
                )
                members_match = _member_values_at_model_time(
                    named_series,
                    event_time,
                    model_clock=model_clock,
                )
                if obs_match is None or open_loop_match is None or members_match is None:
                    continue
                if obs_match.interpolated:
                    logger.info(
                        "Interpolated benchmark station {} {} at model time {} from {} ({:.6f}) and "
                        "{} ({:.6f}); mean={:.6f}",
                        station_id,
                        benchmark_variable,
                        event_time,
                        obs_match.source_times[0],
                        obs_match.source_values[0],
                        obs_match.source_times[1],
                        obs_match.source_values[1],
                        obs_match.value,
                    )
                obs_time = obs_match.matched_time
                obs_value = obs_match.value
                open_loop_value = open_loop_match.value
                member_time, member_values = members_match
                if member_time != event_time:
                    continue
                if station_sigma_context is None:
                    station_sigma_context = _station_sigma_context(setup_dir=setup_dir, project_dir=project_dir)
                ordered_member_ids = sorted(member_values)
                prior_values = tuple(member_values[mid] for mid in ordered_member_ids)
                prior_weights = _weights_column_for_members(
                    weights_df,
                    ordered_member_ids,
                    column="prior_weight",
                )
                posterior_values, posterior_weights = _aligned_posterior(
                    member_values,
                    weights_df,
                    variable=benchmark_variable,
                    timestamp=obs_time,
                )
                local_time = obs_time if obs_time.tz is None else obs_time.tz_convert(roles.zone).tz_localize(None)
                stream_time = event_time if ctx.variable == benchmark_variable else local_time
                fallback = _obs_stream(
                    benchmark_variable, stream_time, events_by_var, first_event_dates=first_event_dates,
                )
                stream = roles.stream(
                    benchmark_variable, station_id, obs_time, obs_match.source_times, obs_match.source_values,
                    obs_value, stream_time.date(), fallback,
                )
                out.append(
                    RawBenchmarkCase(
                        score_set="analysis",
                        variable=benchmark_variable,
                        stream=stream,
                        timestamp=local_time,
                        obs_id=station_id,
                        step_name=ctx.step_name,
                        obs_value=float(obs_value),
                        open_loop_value=float(open_loop_value),
                        da_informed_values=None,
                        prior_values=prior_values,
                        posterior_values=posterior_values,
                        posterior_weights=posterior_weights,
                        prior_weights=prior_weights,
                        sigma_base=_station_case_sigma_base(
                            setup_dir=setup_dir,
                            project_dir=project_dir,
                            variable=benchmark_variable,
                            station_id=station_id,
                            obs_value=float(obs_value),
                            sigma_context=station_sigma_context,
                        ),
                    )
                )
    return out


__all__ = [
    "AnalysisEventContext",
    "BenchmarkVariableSpec",
    "RawBenchmarkCase",
    "StepWindow",
    "analysis_event_contexts",
    "benchmark_supported_variables",
    "normalize_benchmark_variable",
    "benchmark_variable_spec",
    "event_dates_by_variable",
    "extract_analysis_cases",
    "extract_continuous_cases",
    "project_window",
    "step_windows",
]
