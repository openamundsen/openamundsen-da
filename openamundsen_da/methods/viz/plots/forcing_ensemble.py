"""openamundsen_da.methods.viz.plots.forcing_ensemble

Per-station ensemble plots for forcing time series (temperature and cumulative
precipitation) across all members. Designed to visualize prior/posterior
forcing after projects/rejuvenation.

Behavior
- Reads station CSVs from `<step>/ensembles/<ensemble>/{open_loop,member_XXX}/meteo`.
- Requires explicit column names (no autodetection):
  date column (default 'date'), temperature 'temp', precipitation 'precip'.
- Produces two-panel figures per station:
  A) Temperature time series (members and open-loop when available)
  B) Cumulative precipitation by hydrological year (members and open-loop when available)

Notes
- If open_loop is unavailable (e.g., posterior ensemble), the plot omits it.
"""

from __future__ import annotations

import argparse
from datetime import datetime
from pathlib import Path
from typing import Iterable, List, Optional, Tuple

import pandas as pd
from loguru import logger

from openamundsen_da.io.paths import (
    forcing_plot_dir, find_project_yaml,
    list_member_dirs,
    list_station_files_forcing,
    meteo_dir_for_member,
    read_step_config,
)
from openamundsen_da.util.loguru_utils import configure_cli_logger
from openamundsen_da.core.env import _read_yaml_file
from openamundsen_da.core.forcing_persistence import uses_evolving_forcing
from openamundsen_da.util.ts import (
    apply_window,
    resample_and_smooth,
    cumulative_hydro,
    parse_time_column,
    collapse_duplicates,
)
from openamundsen_da.methods.viz.plots.theme import (
    COLOR_OPEN_LOOP,
    LW_MEMBER,
    LW_OPEN,
)
from openamundsen_da.methods.viz.plots.common import (
    force_figure_text_black,
    format_station_label,
    save_figure_png,
    set_matplotlib_text_black,
)
from openamundsen_da.util.meteo import consumed_station_values, station_aggregation_clock
from openamundsen_da.methods.viz.plots.ensemble_meta import load_stations_table

_FORCING_FIGSIZE_FULL = (11.5, 7.2)
_FORCING_FIGSIZE_TEMP_ONLY = (11.5, 4.2)
_FORCING_TITLE_Y = 0.965
_FORCING_TOP_RECT_FULL = 0.90
_FORCING_TOP_RECT_TEMP_ONLY = 0.88
_FORCING_TOP_RECT_NO_HEADER = 0.94
_FORCING_SUBTITLE_Y_FULL = 0.910
_FORCING_SUBTITLE_Y_TEMP_ONLY = 0.920
# These stay local because the forcing plot uses a unique stacked layout.


def _list_station_files(step_dir: Path, ensemble: str) -> Tuple[Optional[Path], List[str]]:
    """Delegate to io.paths.list_station_files_forcing for discovery."""
    return list_station_files_forcing(step_dir, ensemble)


def _read_station_series(csv_path: Path, time_col: str, temp_col: str, precip_col: str) -> pd.DataFrame:
    """Read available temp/precip columns; tolerate missing precip."""
    df_raw = pd.read_csv(csv_path)
    if time_col not in df_raw.columns:
        raise ValueError(f"Missing time column '{time_col}' in {Path(csv_path).name}")
    cols = [c for c in (temp_col, precip_col) if c and c in df_raw.columns]
    if not cols:
        raise ValueError(f"No requested columns present in {Path(csv_path).name}")
    idx = parse_time_column(df_raw[time_col])
    df = pd.DataFrame({c: pd.to_numeric(df_raw[c], errors="coerce") for c in cols})
    df.index = idx
    df = df[~df.index.isna()]
    return collapse_duplicates(df)


def _plot_station(
    *,
    ol_df: Optional[pd.DataFrame],
    mem_dfs: List[pd.DataFrame],
    temp_col: str,
    precip_col: str,
    hydro_m: int,
    hydro_d: int,
    title: str,
    subtitle: Optional[str],
    backend: str,
    out_path: Path,
) -> None:
    import matplotlib
    matplotlib.use(backend or "Agg")
    set_matplotlib_text_black(matplotlib)
    import matplotlib.pyplot as plt

    has_precip = bool(
        (ol_df is not None and precip_col in ol_df.columns)
        or any(precip_col in d.columns for d in mem_dfs)
    )
    if has_precip:
        fig, (ax0, ax1) = plt.subplots(2, 1, figsize=_FORCING_FIGSIZE_FULL, sharex=True)
    else:
        fig, ax0 = plt.subplots(1, 1, figsize=_FORCING_FIGSIZE_TEMP_ONLY)

    # Temperature panel
    temp_series = [d[temp_col].copy() for d in mem_dfs if temp_col in d.columns]
    for s in temp_series:
        ax0.plot(s.index, s.values, lw=LW_MEMBER, alpha=0.85, label="_nolegend_")
    if ol_df is not None and temp_col in ol_df.columns:
        ax0.plot(ol_df.index, ol_df[temp_col], color=COLOR_OPEN_LOOP, lw=LW_OPEN, label="_nolegend_")
    ax0.set_ylabel("Temperature (K)")
    ax0.grid(True, ls=":", lw=0.6, alpha=0.7)

    # Precip cumulative panel
    if has_precip:
        for d in mem_dfs:
            if precip_col in d.columns:
                s = cumulative_hydro(d[precip_col], hydro_m, hydro_d)
                ax1.plot(s.index, s.values, lw=LW_MEMBER, alpha=0.85, label="_nolegend_")
        if ol_df is not None and precip_col in ol_df.columns:
            s = cumulative_hydro(ol_df[precip_col], hydro_m, hydro_d)
            ax1.plot(s.index, s.values, color=COLOR_OPEN_LOOP, lw=LW_OPEN, label="_nolegend_")
        ax1.set_xlabel("")
        ax1.set_ylabel("Precipitation (mm, cumulative)")
        ax1.grid(True, ls=":", lw=0.6, alpha=0.7)

    # Layout and legend below
    # Provide headroom above axes; temp-only plots keep extra space at top
    if title or subtitle:
        top_rect = _FORCING_TOP_RECT_FULL if has_precip else _FORCING_TOP_RECT_TEMP_ONLY
    else:
        top_rect = _FORCING_TOP_RECT_NO_HEADER
    fig.tight_layout(rect=[0.02, 0.08, 0.98, top_rect])
    if title:
        fig.text(0.5, _FORCING_TITLE_Y, title, ha="center", va="top", fontsize=12)
    if subtitle:
        sub_y = _FORCING_SUBTITLE_Y_FULL if has_precip else _FORCING_SUBTITLE_Y_TEMP_ONLY
        fig.text(0.5, sub_y, subtitle, ha="center", va="top", fontsize=10)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    force_figure_text_black(fig, [ax0] if not has_precip else [ax0, ax1])
    save_figure_png(fig, out_path, bbox_inches="tight", pad_inches=0.1)
    plt.close(fig)


def cli_main(argv: Iterable[str] | None = None, *, configure_logger: bool = True) -> int:
    p = argparse.ArgumentParser(prog="oa-da-plot-forcing", description="Per-station ensemble forcing plots (temp + cumulative precip)")
    p.add_argument("--step-dir", required=True, type=Path)
    p.add_argument("--ensemble", required=True, choices=("prior", "posterior"))
    p.add_argument("--time-col", default="date")
    p.add_argument("--temp-col", default="temp")
    p.add_argument("--precip-col", default="precip")
    p.add_argument("--station", action="append", help="Specific station CSV basename (e.g., station_001.csv); repeat for multiple")
    p.add_argument("--max-stations", type=int)
    p.add_argument("--start-date", type=str, help="YYYY-MM-DD")
    p.add_argument("--end-date", type=str, help="YYYY-MM-DD")
    p.add_argument("--resample", type=str, help="Pandas resample rule (e.g., D)")
    p.add_argument("--rolling", type=int, help="Rolling window length (samples)")
    p.add_argument("--hydro-month", type=int, default=10)
    p.add_argument("--hydro-day", type=int, default=1)
    p.add_argument("--title", default="Forcing Ensemble")
    p.add_argument("--subtitle", default="")
    p.add_argument("--output-dir", type=Path, help="Output directory (default: <step>/plots/forcing)")
    p.add_argument("--backend", default="Agg")
    p.add_argument("--log-level", default="INFO")
    args = p.parse_args(list(argv) if argv is not None else None)

    if configure_logger:
        configure_cli_logger(args.log_level, enqueue=False)

    try:
        project_yaml = find_project_yaml(args.step_dir.parent.parent)
    except FileNotFoundError:
        da = {}
    else:
        da = _read_yaml_file(project_yaml).get("data_assimilation", {})
    terrain = da.get("spatial_mode") == "semi_distributed"
    evolving = uses_evolving_forcing(da)
    if terrain or evolving:
        from openamundsen_da.methods.viz.plots.terrain_diagnostics import plot_terrain_forcing

        plot_terrain_forcing(args.step_dir, args.output_dir or forcing_plot_dir(args.step_dir),
                            ensemble=args.ensemble, backend=args.backend, walk=evolving, terrain=terrain)
        return 0
    start = datetime.strptime(args.start_date, "%Y-%m-%d") if args.start_date else None
    end = datetime.strptime(args.end_date, "%Y-%m-%d") if args.end_date else None

    # If no explicit dates are provided, try to read the step YAML for defaults
    if start is None or end is None:
        try:
            cfg = read_step_config(Path(args.step_dir))
        except Exception:
            cfg = {}
        def _parse_dt(val):
            try:
                return pd.to_datetime(val).to_pydatetime()
            except Exception:
                return None
        if start is None and cfg.get("start_date") is not None:
            start = _parse_dt(cfg.get("start_date"))
        if end is None and cfg.get("end_date") is not None:
            end = _parse_dt(cfg.get("end_date"))
        if (args.start_date is None and args.end_date is None) and (start is not None or end is not None):
            logger.info("Using step YAML window: start_date={} end_date={}",
                        (start.strftime("%Y-%m-%d") if start else "None"),
                        (end.strftime("%Y-%m-%d") if end else "None"))

    ol_dir, station_files = _list_station_files(Path(args.step_dir), args.ensemble)
    if not station_files:
        logger.error("No station CSVs found under {}/ensembles/{}/.../meteo", args.step_dir, args.ensemble)
        return 2
    if args.station:
        keep = set(args.station)
        station_files = [f for f in station_files if f in keep]
    if args.max_stations is not None:
        station_files = station_files[: max(0, int(args.max_stations))]

    member_dirs = list_member_dirs(Path(args.step_dir) / "ensembles", args.ensemble)
    if not member_dirs:
        logger.error("No member directories found for ensemble={}", args.ensemble)
        return 3

    out_root = args.output_dir if args.output_dir else forcing_plot_dir(args.step_dir)
    stations_df = load_stations_table(Path(args.step_dir), args.ensemble)
    step_name = Path(args.step_dir).name
    effective_title = f"{args.title} | {step_name}" if args.title else step_name

    clock = station_aggregation_clock(Path(args.step_dir))
    for fname in station_files:
        # Read open_loop (if present)
        ol_df: Optional[pd.DataFrame] = None
        if ol_dir is not None:
            try:
                ol_df = _read_station_series(ol_dir / fname, args.time_col, args.temp_col, args.precip_col)
                ol_df = consumed_station_values(ol_df, clock)
                agg_map = {}
                if args.temp_col in ol_df.columns:
                    agg_map[args.temp_col] = "mean"
                if args.precip_col in ol_df.columns:
                    agg_map[args.precip_col] = "sum"
                ol_df = resample_and_smooth(ol_df, args.resample, agg_map if agg_map else None, args.rolling)
                ol_df = apply_window(ol_df, start, end)
            except Exception as e:
                logger.warning("open_loop read failed for {}: {}", fname, e)
                ol_df = None

        # Read members
        mem_dfs: List[pd.DataFrame] = []
        for m in member_dirs:
            p = meteo_dir_for_member(m) / fname
            if not p.is_file():
                continue
            try:
                d = _read_station_series(p, args.time_col, args.temp_col, args.precip_col)
                d = consumed_station_values(d, clock)
                agg_map = {}
                if args.temp_col in d.columns:
                    agg_map[args.temp_col] = "mean"
                if args.precip_col in d.columns:
                    agg_map[args.precip_col] = "sum"
                d = resample_and_smooth(d, args.resample, agg_map if agg_map else None, args.rolling)
                d = apply_window(d, start, end)
                mem_dfs.append(d)
            except Exception as e:
                logger.warning("member read failed for {} in {}: {}", fname, m.name, e)

        if not mem_dfs:
            logger.warning("No member data for station {} -> skipping", fname)
            continue

        token = Path(fname).stem
        _base, _alt, station_label = format_station_label(token, stations_df, fallback=token)
        subtitle = args.subtitle or station_label
        out_path = out_root / f"{token}.png"
        _plot_station(
            ol_df=ol_df,
            mem_dfs=mem_dfs,
            temp_col=args.temp_col,
            precip_col=args.precip_col,
            hydro_m=int(args.hydro_month),
            hydro_d=int(args.hydro_day),
            title=effective_title,
            subtitle=subtitle,
            backend=args.backend,
            out_path=out_path,
        )

    logger.info("Finished forcing plots -> {}", out_root)
    return 0


if __name__ == "__main__":
    raise SystemExit(cli_main())
