"""Model-cell optical snow references from valid, area-weighted satellite FSC."""

from __future__ import annotations

from dataclasses import dataclass, fields
from datetime import date
from numbers import Real
from pathlib import Path

import numpy as np
import pandas as pd

from openamundsen_da.io.paths import find_project_yaml
from openamundsen_da.methods.h_of_x.model_scf import SCFParams, load_hofx_from_project
from openamundsen_da.methods.pf.fraction_support import observation_source_support
from openamundsen_da.util.config_validators import require_mapping
from openamundsen_da.util.landcover_mask import resolve_landcover_mask
from openamundsen_da.util.observation_time import parse_utc_timestamp
from openamundsen_da.util.yaml_utils import read_yaml_mapping

_CONFIG_PATH = "data_assimilation.benchmark.optical_reference"
# The fraction-support likelihood allows 1e-12 in ratio units at the coverage boundary.
_PERCENT_ATOL = 1e-10


@dataclass(frozen=True)
class OpticalReferenceSettings:
    """Thresholds in percentage points, with the primary reference first in each family."""

    primary_fsc_percent: float
    sensitivity_fsc_percent: tuple[float, ...]
    min_valid_area_percent: float
    sensitivity_valid_area_percent: tuple[float, ...]

    @property
    def fsc_thresholds(self) -> tuple[float, ...]:
        return (self.primary_fsc_percent, *self.sensitivity_fsc_percent)

    @property
    def coverage_thresholds(self) -> tuple[float, ...]:
        return (self.min_valid_area_percent, *self.sensitivity_valid_area_percent)


def _percent(value: object, key: str) -> float:
    if isinstance(value, bool) or not isinstance(value, Real) or not 0 <= value <= 100:
        raise ValueError(f"{key} must be a number in [0, 100], got {value!r}")
    return float(value)


def _sensitivity(config: dict, key: str, primary: float) -> tuple[float, ...]:
    values = config.get(key, [])
    if not isinstance(values, list):
        raise ValueError(f"{_CONFIG_PATH}.{key} must be a list of percentages")
    thresholds = tuple(_percent(value, f"{_CONFIG_PATH}.{key}") for value in values)
    if len({primary, *thresholds}) != len(thresholds) + 1:
        raise ValueError(f"{_CONFIG_PATH}.{key} repeats a primary or sensitivity threshold")
    return thresholds


def read_optical_reference(project_dir: Path) -> OpticalReferenceSettings | None:
    """Read the project's optional optical reference and validate its percentages."""
    cfg = read_yaml_mapping(find_project_yaml(project_dir), error_cls=ValueError)
    da = cfg.get("data_assimilation")
    if da is None:
        return None
    benchmark = require_mapping(da, path="data_assimilation").get("benchmark")
    if benchmark is None:
        return None
    benchmark = require_mapping(benchmark, path="data_assimilation.benchmark")
    return parse_optical_reference(benchmark)


def parse_optical_reference(benchmark_mapping: dict) -> OpticalReferenceSettings | None:
    """Parse optical reference settings from a project benchmark mapping."""
    if "optical_reference" not in benchmark_mapping:
        return None
    reference = require_mapping(benchmark_mapping["optical_reference"], path=_CONFIG_PATH)
    unknown = set(reference) - {field.name for field in fields(OpticalReferenceSettings)}
    if unknown:
        raise ValueError(f"Unknown configuration keys under {_CONFIG_PATH}: {', '.join(sorted(map(str, unknown)))}")
    primary = _percent(reference.get("primary_fsc_percent"), f"{_CONFIG_PATH}.primary_fsc_percent")
    coverage = _percent(reference.get("min_valid_area_percent"), f"{_CONFIG_PATH}.min_valid_area_percent")
    return OpticalReferenceSettings(
        primary_fsc_percent=primary,
        sensitivity_fsc_percent=_sensitivity(reference, "sensitivity_fsc_percent", primary),
        min_valid_area_percent=coverage,
        sensitivity_valid_area_percent=_sensitivity(reference, "sensitivity_valid_area_percent", coverage),
    )


def optical_model_operator(project_dir: Path) -> tuple[str, str, SCFParams]:
    """Require the model's deterministic snow-depth class for optical update evaluation."""
    method, variable, params = load_hofx_from_project(project_dir)
    if method != "depth_threshold" or variable != "hs" or not np.isfinite(params.h0):
        raise ValueError("Optical update scoring requires the configured HS depth_threshold operator and finite h0")
    return method, variable, params


def optical_scene_identity(evidence: pd.DataFrame, *, event_date: date | None = None) -> tuple[str, str, str]:
    """Identify a timed acquisition from its prepared observation row or corresponding PF ledger."""
    if ("time_source" in evidence and evidence["time_source"].isin(["midnight_fallback", "date_only"]).any()
            or "time_quality" in evidence and evidence["time_quality"].eq("fallback_midnight").any()):
        raise ValueError("Optical update scoring requires an acquisition time; date-only fallback cannot be scored")
    keys = ["source", "observation_time", "matched_model_time", "time_source", "time_quality"]
    missing = set(keys) - set(evidence)
    if missing:
        raise ValueError(f"Optical update lacks acquisition evidence: {sorted(missing)}")
    rows = evidence[keys].drop_duplicates()
    if len(rows) != 1 or rows.isna().any().any():
        raise ValueError("Optical update must identify one acquisition and matched model time")
    source, acquisition, model_time, time_source, quality = (str(value).strip() for value in rows.iloc[0])
    if not source.strip(" ;,") or not time_source or not quality:
        raise ValueError("Optical update requires a source and acquisition time provenance")
    acquired = parse_utc_timestamp(acquisition, field="observation_time")
    if event_date is not None and acquired.date() != event_date:
        raise ValueError(f"Optical acquisition UTC date {acquired.date()} differs from scheduled event {event_date}")
    stamp = pd.Timestamp(model_time)
    if pd.isna(stamp) or stamp.tz is not None or len(model_time) <= 10 or model_time[10] not in ("T", " "):
        raise ValueError("Optical matched_model_time must be a full timestamp on the naive model clock")
    return source, acquired.isoformat(), stamp.isoformat()


def optical_reference_fields(
    *, setup_dir: Path, project_dir: Path, source: object,
) -> tuple[np.ndarray, np.ndarray]:
    """Return mean FSC on valid area and valid area as a percentage of model-cell area.

    Both grids have NaN outside the eligible, observed footprint. Source tokens
    use the same class flags, overlap weights and tile precedence as assimilation.
    """
    support = observation_source_support(
        setup_dir=setup_dir, project_dir=project_dir, source=source, observable="scf",
        landcover_cfg=resolve_landcover_mask(setup_dir, project_dir), read_only=True,
    )
    footprint = support.footprint
    if footprint is None:
        raise ValueError("Optical observation support is missing its area integrals")
    fsc = np.full(support.mask.shape, np.nan)
    valid_area = np.full_like(fsc, np.nan)
    observed = support.mask & support.eligible_mask
    fsc[observed] = 100 * footprint.positive_area[observed] / footprint.valid_area[observed]
    valid_area[observed] = 100 * footprint.valid_area[observed] / footprint.cell_area
    # Accumulated intersections can exceed 100% by floating-point roundoff.
    return np.clip(fsc, 0, 100), np.clip(valid_area, 0, 100)


def classify_reference(
    fsc_percent: np.ndarray, valid_area_percent: np.ndarray, *, fsc_threshold: float, coverage_threshold: float,
) -> np.ndarray:
    """Classify a cell as snow (1) or snow-free (0) on sufficient observed area."""
    fsc_threshold = _percent(fsc_threshold, "fsc_threshold")
    coverage_threshold = _percent(coverage_threshold, "coverage_threshold")
    fsc = np.asarray(fsc_percent, dtype=float)
    coverage = np.asarray(valid_area_percent, dtype=float)
    if fsc.shape != coverage.shape:
        raise ValueError("Optical FSC and valid-area grids must have the same shape")
    valid = np.isfinite(fsc) & np.isfinite(coverage) & (coverage > 0) & (coverage + _PERCENT_ATOL >= coverage_threshold)
    return np.where(valid, fsc + _PERCENT_ATOL >= fsc_threshold, np.nan)
