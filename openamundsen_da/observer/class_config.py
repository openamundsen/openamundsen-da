"""Observation class mappings and optical fractional snow-cover masks."""

from __future__ import annotations

from pathlib import Path
from typing import Sequence

import numpy as np

from openamundsen_da.core.env import _read_yaml_file
from openamundsen_da.io.paths import find_project_yaml
from openamundsen_da.util.config_validators import require_mapping


_FSC_PERCENT_CLASSES = frozenset(range(101))


def optical_fsc_class_mask(data: np.ndarray, classes: Sequence[int]) -> np.ndarray:
    """Match the full physical percentage interval or an explicit selection of codes."""
    if not _FSC_PERCENT_CLASSES.issubset(classes):
        return np.isin(data, classes)
    matched = (data >= 0) & (data <= 100)
    flags = [code for code in classes if code < 0 or code > 100]
    if flags:
        matched |= np.isin(data, flags)
    return matched


def valid_optical_fsc(
    data: np.ndarray,
    valid_classes: Sequence[int],
    excluded_classes: Sequence[int],
    *,
    raster_nodata: float | int | None,
) -> np.ndarray:
    """Return usable optical FSC pixels in decoded percentage units."""
    percent_codes = [code for code in valid_classes if 0 <= code <= 100] if valid_classes else range(101)
    valid = optical_fsc_class_mask(data, percent_codes)
    if excluded_classes:
        valid &= ~np.isin(data, excluded_classes)
    if raster_nodata is not None:
        valid &= data != raster_nodata
    return valid


def _require_ints(
    values: object,
    *,
    path: str,
    allow_empty: bool = False,
) -> list[int]:
    if not isinstance(values, Sequence) or isinstance(values, (str, bytes)):
        raise ValueError(f"{path} must be a list of integers")
    out: list[int] = []
    for value in values:
        try:
            out.append(int(value))
        except Exception as exc:
            raise ValueError(f"{path} contains non-integer value: {value!r}") from exc
    if not out and not allow_empty:
        raise ValueError(f"{path} must contain at least one integer")
    return out


def load_observation_classes(project_dir: Path, *, obs_key: str) -> dict[str, list[int]]:
    """Load class lists from project.obs.<obs_key>.classes."""
    cfg = require_mapping(_read_yaml_file(find_project_yaml(project_dir)) or {}, path="project")
    obs_cfg = require_mapping(cfg.get("obs"), path="project.obs")
    obs_product_cfg = require_mapping(obs_cfg.get(obs_key), path=f"project.obs.{obs_key}")
    classes = require_mapping(obs_product_cfg.get("classes"), path=f"project.obs.{obs_key}.classes")
    out: dict[str, list[int]] = {}
    for key, values in classes.items():
        out[str(key)] = _require_ints(values, path=f"project.obs.{obs_key}.classes.{key}", allow_empty=True)
    return out


def load_wetsnow_classes(project_dir: Path) -> tuple[list[int], list[int], list[int]]:
    """Load strict wet-snow class mapping from project YAML."""
    classes = load_observation_classes(project_dir, obs_key="wetsnow")
    if "wet" not in classes:
        raise ValueError("Missing required configuration key: project.obs.wetsnow.classes.wet")
    if "valid" not in classes:
        raise ValueError("Missing required configuration key: project.obs.wetsnow.classes.valid")
    if "exclude" not in classes:
        raise ValueError("Missing required configuration key: project.obs.wetsnow.classes.exclude")
    wet = [int(v) for v in classes["wet"]]
    valid = [int(v) for v in classes["valid"]]
    exclude = [int(v) for v in classes["exclude"]]
    return wet, valid, exclude
