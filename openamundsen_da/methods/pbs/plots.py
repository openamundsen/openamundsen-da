"""Per-window PBS snow-storage, station, terrain-unit and weight-concentration figures."""

from __future__ import annotations

from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.dates import AutoDateLocator, ConciseDateFormatter
from matplotlib.ticker import MaxNLocator
from matplotlib.figure import Figure
from rasterio.transform import array_bounds

from openamundsen_da.methods.daily_aoi_series import step_start_end
from openamundsen_da.methods.pbs.grids import window_support


def _date_axis(axis):
    locator = AutoDateLocator(minticks=3, maxticks=7, interval_multiples=True)
    axis.xaxis.set_major_locator(locator)
    axis.xaxis.set_major_formatter(ConciseDateFormatter(locator))


def _plot_catchment(catchment, period):
    fig = Figure(figsize=(8, 4.5), layout="constrained")
    ax = fig.subplots()
    ax.plot(catchment.time, catchment.posterior_mean_mm, color="#286384", label="Posterior mean",
            marker="." if len(catchment) == 1 else None)
    if "posterior_q05_mm" in catchment:
        ax.fill_between(catchment.time, catchment.posterior_q05_mm, catchment.posterior_q95_mm,
                        color="#286384", alpha=0.16, label="Posterior 5th–95th percentiles")
    ax.set(title=f"Catchment snow water storage · {period}", ylabel="Catchment-mean SWE (mm)")
    ax.legend(frameon=False)
    ax.grid(axis="y", alpha=0.2)
    _date_axis(ax)
    area = catchment.area_m2.iloc[0]
    fig.supxlabel(f"Catchment area {area / 1e6:g} km². Each 100 mm corresponds to {area / 1e7:g} million m³.",
                  fontsize=10)
    return fig


def _plot_ess(weights, grid, active, spec, period):
    fig = Figure(figsize=(7, 5), layout="constrained")
    ax = fig.subplots()
    ratio = weights.groupby("unit_id").ess_ratio.first()
    image = np.full(active.shape, np.nan)
    image[active] = ratio.loc[grid[active]].to_numpy()
    left, bottom, right, top = array_bounds(spec.rows, spec.cols, spec.transform)
    map_ = ax.imshow(image, extent=(left, right, bottom, top), interpolation="nearest", vmin=0, vmax=1,
                     cmap="viridis")
    members = weights.member_id.nunique()
    ax.set(title=f"End-of-window effective sample size · {period}", xlabel="Easting (m)", ylabel="Northing (m)")
    ax.ticklabel_format(style="plain", useOffset=False)
    ax.xaxis.set_major_locator(MaxNLocator(5))
    fig.colorbar(map_, ax=ax, label=f"Effective sample size / {members} members")
    return fig


def _plot_series(support, identifier, data, obs, period, terminal):
    fig = Figure(figsize=(8, 6), layout="constrained")
    axes = fig.subplots(2, 1, sharex=True)
    label = {"domain": "Domain mean", "terrain_unit": f"Terrain unit {identifier}", "station": identifier}[support]
    dates = int(terminal.accepted_dates)
    evidence = f"{dates} accepted observation date" + ("" if dates == 1 else "s") if dates else "No accepted observations"
    fig.suptitle(f"{label} · {period}\n{evidence} · ESS {terminal.ess:.2f}", fontsize=13)
    for ax, var, ylabel in zip(axes, ("swe", "hs"), ("SWE (mm)", "Snow depth (m)")):
        frame = data[data.variable == var]
        for kind, color in (("prior", "#89734f"), ("posterior", "#246181")):
            ax.fill_between(frame.time, frame[f"{kind}_q05"], frame[f"{kind}_q95"], alpha=0.18, color=color)
            ax.plot(frame.time, frame[f"{kind}_mean"], label=kind.title(), color=color,
                    marker="." if len(frame) == 1 else None)
        if support == "station":
            measured = obs[(obs.station_id == identifier) & (obs.variable == f"station_{var}")]
            for role, points in measured.groupby("role"):
                ax.scatter(points.time, points.value, marker="x" if role == "Assimilated" else ".",
                           s=18, label=role, color="#202020", zorder=4)
        ax.set_ylabel(ylabel)
        ax.legend(frameon=False, loc="best", ncols=2)
        ax.grid(axis="y", alpha=0.2)
    _date_axis(axes[-1])
    fig.supxlabel("Lines show ensemble means. Shading spans the weighted 5th–95th percentiles.", fontsize=10)
    return fig


def render_window_plots(
    *, setup_dir: Path, project_dir: Path, step_dir: Path, weights: pd.DataFrame, output_dir: Path,
) -> Path:
    """Render a window PDF and catchment/ESS PNGs from its saved numerical results."""
    daily = pd.read_csv(output_dir / "daily_summaries.csv", parse_dates=["time"], dtype={"id": str})
    totals = pd.read_csv(output_dir / "catchment_swe.csv", parse_dates=["time"])
    active, grid, spec = window_support(setup_dir, project_dir, sorted(weights.unit_id.unique()))
    obs = pd.read_csv(output_dir / "station_observations.csv", parse_dates=["time"], dtype={"station_id": str})
    first, last = step_start_end(step_dir)
    period = f"{first:%Y-%m-%d} to {last:%Y-%m-%d}"
    folder = output_dir / "plots"
    folder.mkdir(exist_ok=True)
    with TemporaryDirectory(dir=folder) as temp:
        dest = Path(temp)
        with PdfPages(dest / "summary.pdf", metadata={"CreationDate": None, "ModDate": None}) as pdf:
            for name, fig in (("catchment_swe", _plot_catchment(totals, period)),
                              ("ess_ratio", _plot_ess(weights, grid, active, spec, period))):
                fig.savefig(dest / f"{name}.png", dpi=150)
                pdf.savefig(fig)
            terminal = weights.drop_duplicates("unit_id").set_index("unit_id")
            for support in ("station", "domain", "terrain_unit"):
                for identifier, frame in daily.loc[daily.support == support].groupby("id", sort=False):
                    unit = terminal.loc[frame.unit_id.iloc[0]]
                    pdf.savefig(_plot_series(support, identifier, frame, obs, period, unit))
        for file in dest.iterdir():
            file.replace(folder / file.name)
    return folder / "summary.pdf"
