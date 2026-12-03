"""Station observations used or explicitly reserved within a smoothing window."""

from pathlib import Path

import pandas as pd

from openamundsen_da.benchmark.pipeline.core import load_benchmark_config
from openamundsen_da.methods.daily_aoi_series import step_start_end
from openamundsen_da.util.da_observables import station_diagnostics_csv_name
from openamundsen_da.util.observation_time import load_model_clock_config, model_timezone
from openamundsen_da.util.station_da import (
    load_station_assimilation_config, read_station_metadata, station_ids_disabled_for_role,
    station_observation_csvs, station_variable_spec,
)
from openamundsen_da.util.ts import read_timeseries_csv


def window_station_observations(
    setup_dir: Path, project_dir: Path, step_dir: Path, evidence_path: Path,
) -> pd.DataFrame:
    """Match assimilated station records to the accepted dated likelihoods of this window."""
    evidence = pd.read_csv(evidence_path, dtype={"source": str})
    accepted = evidence.loc[evidence["accepted"].astype(bool)]

    def local_time(value):
        stamp = pd.Timestamp(value)
        if stamp.tz is None:
            return stamp
        tz = model_timezone(load_model_clock_config(setup_dir).timezone)
        return stamp.tz_convert(tz).tz_localize(None)
    first, last = step_start_end(step_dir)
    observations = []
    independent = set(load_benchmark_config(project_dir).independent_variables)
    for variable in ("station_hs", "station_swe"):
        records = []
        consumed = {}
        for date, rows in accepted[accepted.variable == variable].groupby("date"):
            station_ids = set(rows.source.str.split(";").explode())
            name = station_diagnostics_csv_name(variable, pd.Timestamp(date))
            frame = pd.read_csv(step_dir / "assim" / name, dtype={"station_id": str})
            data = frame.loc[frame.station_id.isin(station_ids)].drop_duplicates("station_id")
            if set(data.station_id) != station_ids:
                raise ValueError(f"Accepted PBS station IDs missing from {name}")
            records.append(data[["station_id", "matched_obs_time", "obs_value"]]
                           .rename(columns={"matched_obs_time": "time", "obs_value": "value"}))
            for record in data.itertuples():
                stamps = record.obs_source_times.split("|")
                consumed.setdefault(record.station_id, set()).update(local_time(stamp) for stamp in stamps)
        if records:
            used = pd.concat(records, ignore_index=True).drop_duplicates()
            used["time"] = used["time"].map(local_time)
            observations.append(used.assign(role="Assimilated", variable=variable))
        if variable not in independent:
            continue
        config = load_station_assimilation_config(setup_dir, project_dir)
        disabled = station_ids_disabled_for_role(read_station_metadata(config.metadata_path), "benchmark")
        col = station_variable_spec(variable).obs_column
        for path in station_observation_csvs(config.obs_dir):
            station_id = path.stem.strip().lower()
            if station_id in disabled:
                continue
            columns = pd.read_csv(path, nrows=0).columns
            if col not in columns:
                continue
            field = read_timeseries_csv(path, "time" if "time" in columns else "date", [col])[col].dropna()
            if field.index.tz is not None:
                tz = model_timezone(load_model_clock_config(setup_dir).timezone)
                field.index = field.index.tz_convert(tz).tz_localize(None)
            field = field.loc[(field.index >= first) & (field.index <= last)]
            field = field[~field.index.isin(consumed.get(station_id, set()))]
            if not field.empty:
                observations.append(pd.DataFrame({"station_id": station_id, "time": field.index,
                                                  "value": field.values, "role": "Withheld",
                                                  "variable": variable}))
    if not observations:
        return pd.DataFrame(columns=["station_id", "time", "value", "role", "variable"])
    return pd.concat(observations, ignore_index=True)
