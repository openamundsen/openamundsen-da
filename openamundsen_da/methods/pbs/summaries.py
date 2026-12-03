"""Reconstruct complete snow trajectories with the final weights of one PBS window."""

from __future__ import annotations

from contextlib import ExitStack
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd
import rasterio

from openamundsen_da.io.model_grids import configured_model_grid_format
from openamundsen_da.io.paths import default_results_dir, list_member_dirs
from openamundsen_da.methods.daily_aoi_series import step_start_end
from openamundsen_da.methods.pbs.grids import (
    FIELDS, STATISTICS, member_daily_reader, summary_grid_file, validate_summary_grids as validate_summary_grids,
    window_support,
)
from openamundsen_da.methods.pf.assimilate_station import station_coordinates


def _summarize(values: np.ndarray, weights: np.ndarray) -> dict[str, np.ndarray]:
    """Summarize columns using the same inverse empirical CDF for both ensembles."""
    order = np.argsort(values, axis=0)
    ordered = np.take_along_axis(values, order, axis=0)
    posterior_cdf = np.cumsum(np.take_along_axis(weights, order, axis=0), axis=0)
    result = {"prior_mean": values.mean(axis=0, dtype=np.float64), "posterior_mean": (weights * values).sum(axis=0)}
    uniform = np.ptp(weights, axis=0) == 0
    result["posterior_mean"][uniform] = result["prior_mean"][uniform]
    for q, suffix in ((0.05, "q05"), (0.95, "q95")):
        prior_index = int(np.ceil(q * len(values))) - 1
        result[f"prior_{suffix}"] = ordered[prior_index]
        index = (posterior_cdf < q).sum(axis=0)
        index[uniform] = prior_index
        result[f"posterior_{suffix}"] = np.take_along_axis(ordered, index[None, :], axis=0)[0]
    return result


def write_window_summaries(
    *, setup_dir: Path, project_dir: Path, step_dir: Path, weights: pd.DataFrame,
    output_dir: Path, plots: bool = True,
) -> None:
    """Write daily cell, station, spatial support and catchment statistics from named prior members."""
    members = list_member_dirs(step_dir / "ensembles", "prior")
    names = [m.name for m in members]
    table = weights.pivot(index="unit_id", columns="member_id", values="weight").sort_index()
    if not names or set(names) != set(table.columns):
        raise ValueError("Terminal PBS weight member IDs differ from the prior model trajectories")
    support_weights = table.loc[:, names].to_numpy(dtype=float).T
    if (not np.isfinite(support_weights).all() or (support_weights < 0).any()
            or not np.allclose(support_weights.sum(axis=0), 1, atol=1e-10, rtol=0)):
        raise ValueError("PBS weights must be finite, non-negative and normalized per support")
    active, grid, spec = window_support(setup_dir, project_dir, table.index)
    slot = table.index.get_indexer(grid[active])
    cell_counts = np.bincount(slot)
    cell_weights = support_weights[:, slot]
    spatial = list(table.index) != [0]
    active_index = np.full(active.shape, -1, dtype=int)
    active_index[active] = np.arange(active.sum())
    stations = {}
    for station, (x, y) in station_coordinates(setup_dir, spec).items():
        row, col = rasterio.transform.rowcol(spec.transform, x, y)
        if 0 <= row < spec.rows and 0 <= col < spec.cols and active[row, col]:
            stations[station] = active_index[row, col]
    station_cells = np.array(list(stations.values()), dtype=int)
    locations = pd.DataFrame({
        "support": ["terrain_unit" if spatial else "domain"] * len(table) + ["station"] * len(stations),
        "id": list(map(str, table.index)) + list(stations),
        "unit_id": [*table.index, *grid[active][station_cells]],
        "cell_count": [*cell_counts, *np.ones(len(stations), dtype=int)],
    })
    local_weights = np.column_stack((support_weights, cell_weights[:, station_cells]))
    area_m2 = float(active.sum() * abs(spec.transform.determinant))
    fmt = configured_model_grid_format(setup_dir)
    start, end = step_start_end(step_dir)
    dates = pd.date_range(start, end, freq="D")
    if dates.empty:
        raise ValueError(f"Empty PBS summary window in {step_dir}")

    output_dir.mkdir(parents=True, exist_ok=True)
    daily, catchment = [], []
    with TemporaryDirectory(dir=output_dir) as tmp:
        staged = Path(tmp)
        with ExitStack() as stack:
            readers = [stack.enter_context(member_daily_reader(default_results_dir(m), fmt, spec, dates))
                       for m in members]
            output = stack.enter_context(summary_grid_file(staged / "daily_grids.nc", spec, dates))
            for day, date in enumerate(dates):
                for variable in FIELDS:
                    values = np.stack([reader(variable, day)[active] for reader in readers])
                    if not np.isfinite(values).all():
                        raise ValueError(f"Missing member {variable} on the fixed catchment mask at {date}")
                    cell_stats = _summarize(values, cell_weights)
                    for stat in STATISTICS:
                        raster = np.full(active.shape, np.nan, dtype="float32")
                        raster[active] = cell_stats[stat]
                        output[f"{variable}_{stat}"][day] = raster

                    # A unit percentile is a quantile of member averages on its fixed footprint.
                    means = np.stack([np.bincount(slot, weights=v) / cell_counts for v in values])
                    local = np.column_stack((means, values[:, station_cells]))
                    daily.append(locations.assign(time=date, variable=variable, units=FIELDS[variable][2],
                                                  **_summarize(local, local_weights)))
                    if variable == "swe":
                        prior = float(cell_stats["prior_mean"].mean())
                        posterior = float(cell_stats["posterior_mean"].mean())
                        storage = {"time": date, "cell_count": int(active.sum()), "area_m2": area_m2,
                                   "prior_mean_mm": prior, "posterior_mean_mm": posterior,
                                   "prior_storage_m3": prior * area_m2 / 1000,
                                   "posterior_storage_m3": posterior * area_m2 / 1000}
                        if not spatial:
                            for q in ("q05", "q95"):
                                storage[f"posterior_{q}_mm"] = daily[-1][f"posterior_{q}"].iloc[0]
                        catchment.append(storage)

        series = pd.concat(daily, ignore_index=True)
        totals = pd.DataFrame(catchment)
        series.to_csv(staged / "daily_summaries.csv", index=False)
        totals.to_csv(staged / "catchment_swe.csv", index=False)
        from openamundsen_da.methods.pbs.station_observations import window_station_observations

        obs = window_station_observations(setup_dir, project_dir, step_dir, output_dir / "evidence.csv")
        obs.to_csv(staged / "station_observations.csv", index=False)
        if plots:
            from openamundsen_da.methods.pbs.plots import render_window_plots

            render_window_plots(setup_dir=setup_dir, project_dir=project_dir, step_dir=step_dir,
                                weights=weights, output_dir=staged)
        for file in sorted(staged.rglob("*")):
            if file.is_file():
                dest = output_dir / file.relative_to(staged)
                dest.parent.mkdir(parents=True, exist_ok=True)
                file.replace(dest)
