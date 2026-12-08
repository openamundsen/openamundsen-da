"""Retain acquisition-matched fields for optical update maps and score replay."""

from __future__ import annotations

from datetime import date
from pathlib import Path
from tempfile import NamedTemporaryFile
from typing import TYPE_CHECKING

import numpy as np
import pandas as pd

from openamundsen_da.io.paths import project_results_root
from openamundsen_da.util.atomic import durable_replace

if TYPE_CHECKING:
    from openamundsen_da.benchmark.optical_scores import OpticalUpdateFields


def optical_update_path(project_dir: Path, event_time: date) -> Path:
    event_date = pd.Timestamp(event_time).date().isoformat()
    return project_results_root(project_dir) / "grids" / "optical_updates" / f"{event_date}.npz"


def _validated_grids(control: np.ndarray, prior: np.ndarray, posterior: np.ndarray) -> dict[str, np.ndarray]:
    grids = {name: np.asarray(grid, dtype=np.float64) for name, grid in (
        ("control", control), ("prior", prior), ("posterior", posterior)
    )}
    if grids["control"].ndim != 2 or len({grid.shape for grid in grids.values()}) != 1:
        raise ValueError("Optical update support fields must share one two-dimensional model grid")
    for name, grid in grids.items():
        valid = grid[~np.isnan(grid)]
        if np.any((valid < 0) | (valid > 1)) or (name == "control" and not np.isin(valid, [0, 1]).all()):
            raise ValueError(f"Optical update support contains invalid {name} values")
    return grids


def write_optical_update(project_dir: Path, *, event_time: date, fields: OpticalUpdateFields) -> Path:
    """Atomically persist one update with the provenance required for replay."""
    path = optical_update_path(project_dir, event_time)
    grids = _validated_grids(fields.control, fields.prior, fields.posterior)
    path.parent.mkdir(parents=True, exist_ok=True)
    stream = NamedTemporaryFile(dir=path.parent, delete=False)
    temp = Path(stream.name)
    try:
        with stream:
            np.savez_compressed(
                stream,
                event_date=pd.Timestamp(event_time).date().isoformat(),
                source=fields.source,
                observation_time=fields.observation_time,
                matched_model_time=fields.matched_model_time,
                model_h0=fields.model_h0,
                weight_sha256=fields.weight_sha256,
                **grids,
            )
        return durable_replace(temp, path)
    finally:
        temp.unlink(missing_ok=True)


def read_optical_update(
    project_dir: Path, *, event_time: date, source: str, observation_time: str, matched_model_time: str,
    model_h0: float, weight_sha256: str,
) -> OpticalUpdateFields | None:
    """Return retained fields only when all scene, operator and weight evidence agrees."""
    from openamundsen_da.benchmark.optical_scores import OpticalUpdateFields

    path = optical_update_path(project_dir, event_time)
    if not path.is_file():
        return None
    expected = dict(
        event_date=pd.Timestamp(event_time).date().isoformat(), source=source,
        observation_time=observation_time, matched_model_time=matched_model_time,
        model_h0=model_h0, weight_sha256=weight_sha256,
    )
    with np.load(path, allow_pickle=False) as stored:
        for key, value in expected.items():
            if key not in stored or stored[key].item() != value:
                raise ValueError(f"Retained optical update {key} differs from current evidence in {path}")
        grids = _validated_grids(stored["control"], stored["prior"], stored["posterior"])
    return OpticalUpdateFields(
        source=source, observation_time=observation_time, matched_model_time=matched_model_time,
        model_h0=model_h0, weight_sha256=weight_sha256, **grids
    )
