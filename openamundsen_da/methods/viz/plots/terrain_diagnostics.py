"""Per-unit diagnostics for the semi-distributed particle filter."""

import json
from pathlib import Path

import numpy as np
import pandas as pd

from openamundsen_da.io.paths import list_member_dirs, list_steps_sorted, read_step_config, resolve_member_source_dir
from openamundsen_da.methods.pf.terrain_analysis import load_terrain_analysis, terrain_analysis_paths
from openamundsen_da.methods.viz.common import save_figure_png
from openamundsen_da.util.da_events import load_assimilation_events
from openamundsen_da.util.terrain_weights import uses_terrain_weights


def no_accepted_benchmark_observations(project_dir: Path) -> bool:
    """Check that the terrain benchmark explicitly recorded a header-only event score table."""
    if not uses_terrain_weights(project_dir):
        return False
    from openamundsen_da.benchmark.pipeline.core import load_benchmark_config

    benchmark = load_benchmark_config(project_dir).output_dir
    manifest = benchmark / "manifest.json"
    if not manifest.is_file():
        return False
    if json.loads(manifest.read_text(encoding="utf-8")).get("status") != "no_accepted_observations":
        return False
    scores = pd.read_csv(benchmark / "scores" / "event_scores.csv", nrows=1)
    if not scores.empty or not {"score_set", "variable", "representation", "crpss", "ner"}.issubset(scores.columns):
        raise ValueError("The benchmark recorded no accepted observations but the event score table is inconsistent")
    return True


def terrain_events(project_dir: Path):
    """Yield the date, observable and verified analysis of each completed assimilation step."""
    events = load_assimilation_events(project_dir)
    for step, event in zip(list_steps_sorted(project_dir), events):
        outputs = terrain_analysis_paths(step)
        if any(path.exists() for path in outputs):
            yield pd.Timestamp(event.date), event.variable, load_terrain_analysis(step)


def _plot_matrix(fig, ax, table: pd.DataFrame, title: str, **kwargs) -> None:
    image = ax.imshow(table.to_numpy(), origin="lower", aspect="auto", interpolation="nearest", **kwargs)
    for axis, labels, name in ((ax.xaxis, table.columns, "Member"), (ax.yaxis, table.index, "Terrain unit")):
        positions = np.unique(np.linspace(0, len(labels) - 1, min(6, len(labels)), dtype=int))
        axis.set_ticks(positions)
        axis.set_ticklabels([str(labels[i]).removeprefix("member_") for i in positions])
        axis.set_label_text(name)
    ax.set_title(title)
    fig.colorbar(image, ax=ax, shrink=.8)


def plot_terrain_weights(project_dir: Path, output: Path, *, backend: str = "Agg") -> Path:
    """Plot posterior weights by member and unit, one heatmap for each event."""
    import matplotlib

    matplotlib.use(backend or "Agg")
    import matplotlib.pyplot as plt

    events = list(terrain_events(project_dir))
    if not events:
        raise FileNotFoundError(f"No completed terrain analyses in {project_dir}")
    output.parent.mkdir(parents=True, exist_ok=True)
    for start in range(0, len(events), 4):
        page = events[start:start + 4]
        fig, axes = plt.subplots(len(page), 1, figsize=(7.1, 2.5 * len(page)), squeeze=False, layout="constrained")
        for ax, (date, variable, frame) in zip(axes[:, 0], page):
            table = frame.pivot(index="unit_id", columns="member_id", values="weight")
            _plot_matrix(fig, ax, table, f"Posterior weight · {date:%Y-%m-%d} · {variable}", vmin=0, vmax=1)
        path = output if start == 0 else output.with_name(f"{output.stem}_page_{start // 4 + 1:02d}{output.suffix}")
        save_figure_png(fig, path)
        plt.close(fig)
    return output


def plot_terrain_forcing(
    step: Path, output_dir: Path, *, ensemble: str, backend: str, walk: bool = False, terrain: bool = True,
) -> Path:
    """Plot constant corrections or the last corrections in an evolving forcing series."""
    import matplotlib

    matplotlib.use(backend or "Agg")
    import matplotlib.pyplot as plt
    from openamundsen_da.core.terrain_forcing import PARAMETERS, read_terminal_forcing, read_unit_forcing
    from openamundsen_da.terrain_units import read_terrain_unit_grid

    units = [1]
    if terrain:
        grid = read_terrain_unit_grid(step.parent.parent)
        units = np.unique(grid[grid > 0]).tolist()
    end = pd.Timestamp(read_step_config(step)["end_date"]) if walk else None
    records = []
    members = list_member_dirs(step, "prior" if terrain else ensemble)
    for member in members:
        source = resolve_member_source_dir(member) if ensemble == "posterior" and not terrain else member
        rows = read_unit_forcing(source, units) if end is None else read_terminal_forcing(source, units, end)
        for unit, values in rows.items():
            records.append(dict(unit_id=unit, member_id=member.name, **dict(zip(PARAMETERS, values, strict=True))))
    frame = pd.DataFrame(records)
    if ensemble == "posterior" and terrain:
        mapping = load_terrain_analysis(step)[["unit_id", "member_id", "source_member_id"]]
        frame = mapping.merge(frame.rename(columns={"member_id": "source_member_id"}), on=["unit_id", "source_member_id"], validate="many_to_one")
    titles = ("Air temperature offset [K]", "Precipitation factor", "Dew point offset [K]", "Shortwave factor")
    fig, axes = plt.subplots(2, 2, figsize=(10, 6), layout="constrained")
    for ax, name, title in zip(axes.flat, PARAMETERS, titles, strict=True):
        _plot_matrix(fig, ax, frame.pivot(index="unit_id", columns="member_id", values=name), title)
        if not terrain:
            ax.set_ylabel("")
            ax.set_yticks([0], labels=["Domain"])
    if walk:
        fig.suptitle(f"Forcing corrections at window end · {end:%Y-%m-%d %H:%M}")
    output_dir.mkdir(parents=True, exist_ok=True)
    prefix = "terrain_forcing" if terrain else "forcing_corrections"
    path = output_dir / f"{prefix}_{ensemble}.png"
    save_figure_png(fig, path)
    plt.close(fig)
    return path
