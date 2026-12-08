"""Shared helpers for meteo CSV perturbation and filtering."""

from __future__ import annotations

from pathlib import Path
from typing import Iterable

import pandas as pd
from openamundsen.util import offset_to_timedelta

from openamundsen_da.core.config import merge_configs
from openamundsen_da.core.constants import (
    DEFAULT_PRECIP_COL,
    DEFAULT_REL_HUM_COL,
    DEFAULT_SW_IN_COL,
    DEFAULT_TEMP_COL,
    DEFAULT_TIME_COL,
    STATIONS_CSV,
)
from openamundsen_da.io.paths import find_project_yaml, find_setup_yaml, find_step_yaml, infer_project_dir
from openamundsen_da.manifests import load_manifest
from openamundsen_da.util.humidity import perturb_relative_humidity_via_dew_point
from openamundsen_da.util.storage_policy import apply_meteo_csv_precision
from openamundsen_da.util.yaml_utils import read_yaml_mapping


def station_model_timestep(setup_dir: Path, step: Path) -> pd.Timedelta:
    """Read the native model timestep, which defaults to hourly in openAMUNDSEN."""
    paths = (find_setup_yaml(setup_dir), find_project_yaml(infer_project_dir(step)), find_step_yaml(step))
    config = merge_configs(*(read_yaml_mapping(path, error_cls=ValueError) for path in paths))
    return offset_to_timedelta(config.get("timestep", "h"))


def station_aggregation_clock(step: Path) -> tuple[pd.Timestamp, pd.Timedelta] | None:
    """Return the input clock for newly staged forcing, preserving legacy output semantics."""
    for name in ("rejuvenate_manifest.json", "prior_forcing_manifest.json"):
        manifest = load_manifest(step / "assim" / name)
        if manifest and "station_input_timestep" in manifest:
            return pd.Timestamp(manifest["window_start"]), pd.Timedelta(manifest["station_input_timestep"])
    return None


def consumed_station_values(frame: pd.DataFrame, clock: tuple[pd.Timestamp, pd.Timedelta] | None) -> pd.DataFrame:
    """Drop a leading cadence/clock anchor which contributes to no native aggregate."""
    if clock is None or len(frame) < 2:
        return frame
    start, timestep = clock
    if frame.index[1] - frame.index[0] >= timestep:
        return frame
    left = start if timestep == pd.Timedelta(days=1) else start - timestep
    return frame.loc[frame.index > left]


def filter_and_write_meteo(
    src_dir: Path,
    dst_dir: Path,
    start,
    end,
    *,
    model_timestep: pd.Timedelta | None = None,
    delta_t: float = 0.0,
    f_p: float = 1.0,
    delta_rh: float = 0.0,
    f_sw: float = 1.0,
) -> None:
    """Stage station CSVs for the model window, including native aggregation support.

    - Uses the first column as datetime index (name flexible).
    - Applies additive delta_t to temp (if present).
    - Applies humidity perturbation as an additive dew-point temperature offset.
    - Applies multiplicative f_p to positive precip values (if present).
    - Applies multiplicative f_sw to positive sw_in values only (if present).
    - Copies stations.csv unchanged.
    """
    src_dir = Path(src_dir)
    dst_dir = Path(dst_dir)
    dst_dir.mkdir(parents=True, exist_ok=True)

    stations_csv = src_dir / STATIONS_CSV
    if stations_csv.exists():
        (dst_dir / STATIONS_CSV).write_bytes(stations_csv.read_bytes())

    for src in sorted(p for p in src_dir.glob("*.csv") if p.name != STATIONS_CSV):
        df = pd.read_csv(src, parse_dates=True, index_col=0)
        time_col = df.index.name or DEFAULT_TIME_COL
        df = _inclusive_filter(df, start, end, model_timestep)
        df.index = _normalize_datetime_index(df.index)
        has_temp = DEFAULT_TEMP_COL in df.columns
        has_rel_hum = DEFAULT_REL_HUM_COL in df.columns
        temp = _numeric_perturbation_series(df[DEFAULT_TEMP_COL]) if has_temp else None
        if has_rel_hum:
            rh = _numeric_perturbation_series(df[DEFAULT_REL_HUM_COL])
            if (delta_t != 0.0 or delta_rh != 0.0) and temp is None:
                raise ValueError(
                    f"{src} contains '{DEFAULT_REL_HUM_COL}' but no '{DEFAULT_TEMP_COL}'; "
                    "dew-point humidity perturbation requires air temperature"
                )
            if delta_t != 0.0 or delta_rh != 0.0:
                df[DEFAULT_REL_HUM_COL] = perturb_relative_humidity_via_dew_point(
                    temp.to_numpy(),
                    rh.to_numpy(),
                    delta_rh,
                    delta_t=delta_t,
                )
        if (delta_t != 0.0) and has_temp:
            df[DEFAULT_TEMP_COL] = temp + delta_t
        if (f_p != 1.0) and (DEFAULT_PRECIP_COL in df.columns):
            precip = _numeric_perturbation_series(df[DEFAULT_PRECIP_COL])
            mask = precip > 0.0
            precip = precip.where(~mask, precip * f_p)
            df[DEFAULT_PRECIP_COL] = precip
        if (f_sw != 1.0) and (DEFAULT_SW_IN_COL in df.columns):
            sw_in = _numeric_perturbation_series(df[DEFAULT_SW_IN_COL])
            mask = sw_in > 0.0
            sw_in = sw_in.where(~mask, sw_in * f_sw)
            df[DEFAULT_SW_IN_COL] = sw_in.clip(lower=0.0)
        idx_col_name = df.index.name or "index"
        df_out = df.reset_index().rename(columns={idx_col_name: time_col})
        df_out = apply_meteo_csv_precision(df_out)
        dst_dir.mkdir(parents=True, exist_ok=True)
        df_out.to_csv(dst_dir / src.name, index=False)


def _inclusive_filter(
    df: pd.DataFrame, start: pd.Timestamp, end: pd.Timestamp, model_timestep: pd.Timedelta | None,
) -> pd.DataFrame:
    start = _strip_timezone(start)
    end = _strip_timezone(end)
    dt_idx = _normalize_datetime_index(df.index)
    mask = (dt_idx >= start) & (dt_idx <= end)
    if model_timestep is not None and len(dt_idx) >= 2 and dt_idx[1] - dt_idx[0] < model_timestep:
        # openAMUNDSEN sums precipitation on right-closed intervals even when
        # other variables are sampled instantaneously. Subdaily bins have
        # right labels, daily bins have left labels and extend to next midnight.
        if model_timestep == pd.Timedelta(days=1):
            mask = (dt_idx >= start) & (dt_idx <= (end + model_timestep).normalize())
        else:
            mask = (dt_idx > start - model_timestep) & (dt_idx <= end)
            # The native reader needs three samples to infer cadence before resampling.
            if mask.sum() < 3:
                mask |= dt_idx == start - model_timestep
    out = df.loc[mask].copy()
    out.index = dt_idx[mask]
    return out


def _numeric_perturbation_series(series: pd.Series) -> pd.Series:
    return pd.to_numeric(series, errors="coerce").astype("float64")


def _normalize_datetime_index(idx: Iterable) -> pd.DatetimeIndex:
    dt_idx = pd.to_datetime(idx, errors="coerce")
    if getattr(dt_idx, "tz", None) is not None:
        dt_idx = dt_idx.tz_convert("UTC").tz_localize(None)
    return dt_idx


def _strip_timezone(ts: pd.Timestamp) -> pd.Timestamp:
    if getattr(ts, "tzinfo", None) is not None:
        ts = ts.tz_convert("UTC")
    try:
        return ts.tz_localize(None)
    except Exception:
        return ts
