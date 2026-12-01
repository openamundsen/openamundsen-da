"""Inherited terrain-unit forcing corrections on the interpolated model grid."""

from __future__ import annotations

from pathlib import Path

import numpy as np
from openamundsen import modules
from openamundsen.model import OpenAmundsen

from openamundsen_da.manifests import load_manifest, write_manifest_atomic
from openamundsen_da.util.humidity import perturb_relative_humidity_via_dew_point

FORCING_FILENAME = "terrain_forcing.json"
PARAMETERS = ("delta_T", "f_p", "delta_dew_point", "f_sw")


def active_unit_ids(grid: np.ndarray) -> list[int]:
    """List the occupied units in ID order."""
    return np.unique(grid[grid > 0]).tolist()


def write_unit_forcing(member: Path, values: dict[int, tuple[float, ...]]) -> None:
    """Persist one four-parameter correction per unit at full precision."""
    write_manifest_atomic(member / FORCING_FILENAME, {
        "member": member.name,
        "units": {str(unit): dict(zip(PARAMETERS, row, strict=True)) for unit, row in values.items()},
    })


def read_unit_forcing(member: Path, units: list[int]) -> dict[int, tuple[float, ...]]:
    """Require a complete set of finite corrections for this member and grid."""
    path = member / FORCING_FILENAME
    payload = load_manifest(path)
    if not payload or payload.get("member") != member.name:
        raise ValueError(f"Missing terrain forcing or member identity mismatch: {path}")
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


class TerrainForcingModel(OpenAmundsen):
    """Apply each particle's local parameters at the openAMUNDSEN 1.2.1 grid hooks."""

    def set_unit_forcing(self, grid: np.ndarray, member_dir: Path) -> None:
        """Expand the prepared unit parameters once for the model ROI."""
        roi = self.grid.roi
        if not np.array_equal(grid > 0, roi):
            raise ValueError("Terrain units must cover exactly the initialized model ROI")
        if not self._require_interpolation:
            raise ValueError("Terrain-unit forcing requires interpolation from station inputs")
        units, inverse = np.unique(grid[roi], return_inverse=True)
        rows = read_unit_forcing(member_dir, units.tolist())
        self._terrain_corrections = np.array([rows[u] for u in units])[inverse].T

    def _process_meteo_data(self):
        # run_single interpolates T, RH and P immediately before this hook.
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
