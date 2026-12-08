"""Inherited terrain-unit forcing corrections on the interpolated model grid."""

from __future__ import annotations

from pathlib import Path
from typing import Protocol

import numpy as np
import pandas as pd
from openamundsen import modules
from openamundsen.model import OpenAmundsen

from openamundsen_da.core.env import _read_yaml_file
from openamundsen_da.core.forcing_persistence import uses_evolving_forcing
from openamundsen_da.io.paths import find_project_yaml, list_steps_sorted, member_dir_for_index
from openamundsen_da.manifests import load_manifest, write_manifest_atomic
from openamundsen_da.util.humidity import perturb_relative_humidity_via_dew_point


class ForcingTrajectory(Protocol):
    """Corrections for each unit in the persisted parameter order."""

    def at(self, timestamp: pd.Timestamp) -> np.ndarray: ...


FORCING_FILENAME = "terrain_forcing.json"
TERMINAL_FORCING_FILENAME = "terminal_forcing.json"
PARAMETERS = ("delta_T", "f_p", "delta_dew_point", "f_sw")


def active_unit_ids(grid: np.ndarray) -> list[int]:
    """List the occupied units in ID order."""
    return np.unique(grid[grid > 0]).tolist()


def walk_forcing_files(project_dir: Path) -> list[Path]:
    """List the durable initial and terminal corrections of each evolving trajectory."""
    da = _read_yaml_file(find_project_yaml(project_dir)).get("data_assimilation", {})
    if not uses_evolving_forcing(da):
        return []
    size = int(da["prior_forcing"]["ensemble_size"])
    return [
        member_dir_for_index(step, i) / name
        for step in list_steps_sorted(project_dir)
        for i in range(1, size + 1)
        for name in (FORCING_FILENAME, TERMINAL_FORCING_FILENAME)
    ]


def _unit_records(values):
    return {str(unit): dict(zip(PARAMETERS, row, strict=True)) for unit, row in values.items()}


def write_terminal_forcing(member: Path, units: list[int], time: pd.Timestamp, walk: ForcingTrajectory) -> None:
    """Publish the corrections that this member used at the final model timestamp."""
    rows = dict(zip(units, walk.at(time), strict=True))
    write_manifest_atomic(member / TERMINAL_FORCING_FILENAME, {
        "member": member.name, "time": time.isoformat(), "units": _unit_records(rows),
    })


def write_unit_forcing(member: Path, values: dict[int, tuple[float, ...]]) -> None:
    """Persist one four-parameter correction per unit at full precision."""
    write_manifest_atomic(member / FORCING_FILENAME, {
        "member": member.name,
        "units": _unit_records(values),
    })


def read_unit_forcing(member: Path, units: list[int]) -> dict[int, tuple[float, ...]]:
    """Require a complete set of finite corrections for this member and grid."""
    return _read_forcing(member, units, FORCING_FILENAME)


def read_terminal_forcing(member: Path, units: list[int], expected_time: pd.Timestamp) -> dict[int, tuple[float, ...]]:
    """Read the forcing checkpoint for one completed member window."""
    return _read_forcing(member, units, TERMINAL_FORCING_FILENAME, expected_time=expected_time)


def _read_forcing(member, units, filename, *, expected_time=None):
    path = member / filename
    payload = load_manifest(path)
    if not payload or payload.get("member") != member.name:
        raise ValueError(f"Missing terrain forcing or member identity mismatch: {path}")
    if expected_time is not None:
        time = payload.get("time")
        if not isinstance(time, str) or pd.Timestamp(time) != expected_time:
            raise ValueError(f"Forcing checkpoint time differs from {expected_time}: {path}")
    rows = payload.get("units")
    if not isinstance(rows, dict) or set(rows) != {str(u) for u in units}:
        raise ValueError(f"Terrain forcing units do not match the prepared raster: {path}")
    result = {}
    for unit in units:
        row = rows[str(unit)]
        if not isinstance(row, dict) or set(row) != set(PARAMETERS):
            raise ValueError(f"Missing or unexpected forcing parameters for unit {unit}: {path}")
        values = tuple(float(row[key]) for key in PARAMETERS)
        if not np.all(np.isfinite(values)) or min(values[1], values[3]) <= 0:
            raise ValueError(f"Invalid forcing correction for unit {unit}: {path}")
        result[unit] = values
    return result


class StationWalkModel(OpenAmundsen):
    """Apply a member trajectory to station forcing on the model time grid."""

    def __init__(self, config, walk: ForcingTrajectory):
        super().__init__(config)
        self._walk = walk

    def _read_meteo_data(self):
        # OA has filtered and resampled each station here. Station precipitation
        # correction, spatial interpolation and the radiation model follow.
        stations = super()._read_meteo_data()
        dates = stations.time.to_index()
        if not dates.equals(self.dates):
            raise ValueError("Member trajectory requires station forcing at every model timestep")
        corrections = np.stack([self._walk.at(date)[0] for date in dates])
        delta_t, precip_factor, delta_td, sw_factor = corrections.T
        temperature = stations.temp.transpose("station", "time").values
        humidity = stations.rel_hum.transpose("station", "time").values
        changed = (delta_t != 0) | (delta_td != 0)
        humidity[:, changed] = perturb_relative_humidity_via_dew_point(
            temperature[:, changed], humidity[:, changed], delta_td[changed], delta_t=delta_t[changed],
        )
        temperature += delta_t
        for name, factor in (("precip", precip_factor), ("sw_in", sw_factor)):
            values = stations[name].transpose("station", "time").values
            np.multiply(values, factor, where=values > 0, out=values)
        return stations


class TerrainForcingModel(OpenAmundsen):
    """Apply each particle's local parameters at the openAMUNDSEN 1.2.1 grid hooks."""

    def set_unit_forcing(self, grid: np.ndarray, member_dir: Path, walk: ForcingTrajectory | None = None) -> None:
        """Connect each ROI cell to its static or evolving unit parameters."""
        roi = self.grid.roi
        if not np.array_equal(grid > 0, roi):
            raise ValueError("Terrain units must cover exactly the initialized model ROI")
        if not self._require_interpolation:
            raise ValueError("Terrain-unit forcing requires interpolation from station inputs")
        units, inverse = np.unique(grid[roi], return_inverse=True)
        self._walk = walk
        self._unit_index = inverse
        if walk is None:
            rows = read_unit_forcing(member_dir, units.tolist())
            self._terrain_corrections = np.array([rows[u] for u in units])[inverse].T

    def _process_meteo_data(self):
        # run_single interpolates T, RH and P immediately before this hook.
        if self._walk is not None:
            self._terrain_corrections = self._walk.at(self.date)[self._unit_index].T
        roi = self.grid.roi
        meteo = self.state.meteo
        delta_t, precip_factor, delta_td, _ = self._terrain_corrections
        temperature = meteo.temp[roi]
        rh = meteo.rel_hum[roi]
        changed = (delta_t != 0) | (delta_td != 0)
        rh[changed] = perturb_relative_humidity_via_dew_point(
            temperature[changed], rh[changed], delta_td[changed], delta_t=delta_t[changed],
        )
        meteo.rel_hum[roi] = rh
        meteo.temp[roi] = temperature + delta_t
        meteo.precip[roi] *= precip_factor
        super()._process_meteo_data()

    def _irradiance(self):
        # In OA 1.2.1 SW is produced later than the other gridded fields.
        # Longwave irradiance already consumes SW for emission from nearby slopes.
        radiation = modules.radiation
        self.sun_params = radiation.sun_parameters(
            self.date + self._simulation_timezone_shift,
            self.grid.center_lon,
            self.grid.center_lat,
            self.config.timezone,
        )
        radiation.clear_sky_shortwave_irradiance(self)
        radiation.shortwave_irradiance(self)
        self.state.meteo.sw_in[self.grid.roi] *= self._terrain_corrections[3]
        radiation.longwave_irradiance(self)
