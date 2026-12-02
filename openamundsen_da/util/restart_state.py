"""Validation helpers for restart checkpoints owned by openAMUNDSEN-DA."""

from __future__ import annotations

import gzip
import json
import pickle
from pathlib import Path

import numpy as np


def validate_restart_state(path: str | Path) -> Path:
    """Require a readable gzip-pickle state mapping and return its path."""
    path = Path(path)
    if not path.is_file():
        raise RuntimeError(f"Required restart state is missing: {path}")
    try:
        with gzip.open(path, "rb") as stream:
            state = pickle.load(stream)
    except Exception as exc:
        raise RuntimeError(f"Restart state is unreadable: {path}: {exc}") from exc
    if not isinstance(state, dict) or not state:
        raise RuntimeError(f"Restart state must contain a non-empty mapping: {path}")
    if not all(isinstance(values, dict) for values in state.values()):
        raise RuntimeError(f"Restart state categories must be mappings: {path}")
    return path


def restore_terrain_restart(model, grid: np.ndarray, pointer: Path, base_state: Path) -> tuple[Path, ...]:
    """Restore the child's inactive cells and every active cell's full parent state."""
    data = json.loads(pointer.read_text(encoding="utf-8"))
    parents = data.get("unit_checkpoints")
    units = set(np.unique(grid[grid > 0]).tolist())
    if not isinstance(parents, dict) or set(parents) != {str(u) for u in units}:
        raise ValueError(f"Incomplete terrain-unit restart ancestry: {pointer}")
    by_path: dict[Path, list[int]] = {}
    for unit in units:
        path = (pointer.parent / parents[str(unit)]).resolve()
        by_path.setdefault(path, []).append(unit)

    # Read each selected checkpoint once per child. Outside the modeled domain
    # retain the child's own previous values, including static terrain layers.
    expected = {category: set(model.state[category]._meta) for category in model.state.categories}
    checkpoints = tuple(dict.fromkeys((base_state.resolve(), *by_path)))
    for path in checkpoints:
        with gzip.open(path, "rb") as stream:
            state = pickle.load(stream)
        if not isinstance(state, dict) or set(state) != set(expected):
            raise ValueError(f"Restart categories differ from the initialized model: {path}")
        is_base = path == base_state.resolve()
        mask = None if is_base else np.isin(grid, by_path[path])
        for category, names in expected.items():
            if not isinstance(state[category], dict) or set(state[category]) != names:
                raise ValueError(f"Restart variables differ for {category}: {path}")
            for name in names:
                target = model.state[category][name]
                values = np.asarray(state[category][name])
                if target.shape != values.shape or values.shape[-2:] != grid.shape or target.dtype != values.dtype:
                    raise ValueError(f"Restart shape or dtype differs for {category}.{name}: {path}")
                if is_base:
                    target[...] = values
                else:
                    target[..., mask] = values[..., mask]
    return checkpoints


__all__ = ["restore_terrain_restart", "validate_restart_state"]
