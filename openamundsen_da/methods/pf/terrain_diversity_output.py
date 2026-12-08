"""Write paired snow-state spread and parent retention at a terrain PF boundary."""

from datetime import datetime
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd

from openamundsen_da.methods.pf.ensemble_diversity import terrain_diversity
from openamundsen_da.methods.pf.terrain_state_means import read_terrain_state_means


def terrain_diversity_paths(step_dir: Path) -> tuple[Path, Path]:
    directory = step_dir / "assim"
    return directory / "terrain_diversity.csv", directory / "terrain_diversity_summary.csv"


def write_terrain_diversity(
    step_dir: Path, analysis: pd.DataFrame, evidence: pd.DataFrame, *,
    event_time: datetime, variable: str, unit_grid: np.ndarray,
) -> tuple[Path, Path]:
    """Evaluate the same original members at the model instant used by the observation."""
    analysis_time = event_time
    if variable in {"scf", "wet_snow"}:
        times = evidence["matched_model_time"].unique()
        if len(times) != 1 or pd.isna(times[0]):
            raise ValueError(f"Expected one matched model time for terrain {variable} evidence")
        analysis_time = pd.Timestamp(times[0]).to_pydatetime()
    means = read_terrain_state_means(step_dir, analysis, analysis_time=analysis_time, unit_grid=unit_grid)
    frames = terrain_diversity(analysis, means)
    paths = terrain_diversity_paths(step_dir)
    with TemporaryDirectory(dir=paths[0].parent) as staging:
        for path, frame in zip(paths, frames):
            frame.insert(0, "variable", variable)
            frame.insert(0, "analysis_time", analysis_time.isoformat())
            frame.insert(0, "event_date", event_time.date().isoformat())
            frame.to_csv(Path(staging) / path.name, index=False)
        for path in paths:
            (Path(staging) / path.name).replace(path)
    return paths
