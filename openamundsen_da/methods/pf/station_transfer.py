"""Read exact-time terrain forecasts and apply the station selection to each unit."""

from __future__ import annotations

from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
from loguru import logger

from openamundsen_da.io.model_grids import configured_model_grid_format
from openamundsen_da.methods.pf.station_selection import StationCandidate, StationSelection, select_stations
from openamundsen_da.methods.pf.terrain_state_means import terrain_unit_forecasts
from openamundsen_da.util.roi_grid import SetupGridSpec
from openamundsen_da.util.station_da import StationTransferConfig


def _maximum_distances(
    spec: SetupGridSpec,
    unit_grid: np.ndarray,
    coordinates: dict[str, tuple[float, float]],
) -> pd.DataFrame:
    """Return the distance in km to the farthest active cell center of each unit."""
    # Prepared terrain units use a north-up square grid in projected metres.
    rows, cols = np.nonzero(unit_grid > 0)
    x, y = spec.transform * (cols + 0.5, rows + 0.5)
    units, inverse = np.unique(unit_grid[rows, cols], return_inverse=True)
    maxima = {}
    for station, (sx, sy) in coordinates.items():
        distance = np.hypot(x - sx, y - sy)
        maximum = np.zeros(len(units))
        np.maximum.at(maximum, inverse, distance / 1000)
        maxima[station] = maximum
    return pd.DataFrame(maxima, index=units)


def select_unit_evidence(
    *,
    setup_dir: Path,
    members: list[Path],
    date: datetime,
    spec: SetupGridSpec,
    unit_grid: np.ndarray,
    station_units: dict[str, int],
    coordinates: dict[str, tuple[float, float]],
    points: pd.DataFrame,
    terrain_prior: pd.DataFrame,
    config: StationTransferConfig,
) -> tuple[pd.DataFrame, pd.DataFrame, dict[int, StationSelection]]:
    """Return effective per-point evidence, selection diagnostics and each unit's outcome."""
    member_ids = [member.name for member in members]
    forecasts = terrain_unit_forecasts(
        members, date, spec, unit_grid, configured_model_grid_format(setup_dir), "hs_instantaneous",
    )
    expected = pd.MultiIndex.from_product([forecasts.index, member_ids], names=["unit_id", "member_id"])
    if (
        terrain_prior.index.names != expected.names
        or not terrain_prior.index.is_unique
        or len(terrain_prior) != len(expected)
        or not expected.isin(terrain_prior.index).all()
    ):
        raise ValueError(
            "Station transfer prior must contain exactly the receiving units and forecast members"
        )
    prior = terrain_prior["next_log_weight"].reindex(expected)
    stations = {
        station: group.set_index("member_id").loc[member_ids]
        for station, group in points.groupby("station_id", sort=True)
    }
    distances = None
    if config.localization_radius_km is not None:
        distances = _maximum_distances(spec, unit_grid, {key: coordinates[key] for key in stations})

    selection_rows = []
    selections = {}
    for unit, depths in forecasts.iterrows():
        candidates = [
            StationCandidate(
                station_id=station,
                is_local=station_units[station] == unit,
                forecasts=group["model_value"].to_numpy(),
                log_likelihood=group["log_likelihood"].to_numpy(),
                distance_km=None if distances is None else float(distances.at[unit, station]),
            )
            for station, group in stations.items()
        ]
        unit_prior = prior.loc[unit].to_numpy()
        selected = select_stations(
            candidates, depths.to_numpy(), unit_prior, config, unit_id=unit, event_time=date
        )
        selections[unit] = selected
        invalid = depths.index[depths.isna()].tolist()
        if invalid:
            logger.warning(
                "Invalid snow-depth forecast on the footprint of terrain unit {} at {} for members {}",
                unit,
                date,
                ", ".join(invalid),
            )
        for row in selected.diagnostics:
            selection_rows.append(
                {
                    "date": date,
                    "unit_id": unit,
                    "station_unit_id": station_units.get(row["station_id"]),
                    "selection": config.selection,
                    "unit_reason": selected.reason,
                    "invalid_unit_members": ";".join(invalid),
                    **row,
                }
            )
    diagnostics = pd.DataFrame(selection_rows)
    # The particle filter consumes only the selected evidence. Its prior is applied downstream once.
    used = diagnostics.loc[diagnostics["used"], ["unit_id", "station_id", "likelihood_strength"]]
    effective = used.merge(points.drop(columns="unit_id"), on="station_id")
    if not effective.empty:
        effective["sigma"] = effective["sigma"] / np.sqrt(effective["likelihood_strength"])
    return effective, diagnostics, selections
