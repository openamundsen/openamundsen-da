"""Project configuration for correlation-based station snow-depth transfer."""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass
from datetime import datetime
import math

from openamundsen_da.util.config_validators import require_mapping


_PATH = "project.data_assimilation.station.transfer"
_POLICIES = ("local_only_if_available", "local_first", "background_correlation")


@dataclass(frozen=True)
class StationTransferTaper:
    """External-station error inflation between the correlation cutoffs."""

    full_strength_abs_correlation: float
    max_error_sd_multiplier: float


@dataclass(frozen=True)
class StationTransferConfig:
    """Validated selection controls for a terrain-unit station update."""

    selection: str
    min_abs_correlation: float
    ess_target_ratio: float | None = None
    localization_radius_km: float | None = None
    max_stations: int | None = None
    taper: StationTransferTaper | None = None


def _number(section: dict, key: str, path: str) -> float:
    value = section.get(key)
    if type(value) not in (int, float) or not math.isfinite(value):
        raise ValueError(f"{path}.{key} must be a finite number")
    return float(value)


def _check_keys(section: dict, allowed: set[str], path: str) -> None:
    unknown = sorted(str(key) for key in section if key not in allowed)
    if unknown:
        raise ValueError(f"Unknown configuration key(s) at {path}: {', '.join(unknown)}")


def station_transfer_config(da: dict) -> StationTransferConfig | None:
    """Read the opt-in snow-depth transfer settings from the project DA block."""
    station = da.get("station")
    if not isinstance(station, dict) or "transfer" not in station:
        return None
    section = require_mapping(station["transfer"], path=_PATH)
    if da.get("spatial_mode") != "semi_distributed":
        raise ValueError(f"{_PATH} requires data_assimilation.spatial_mode: semi_distributed")
    _check_keys(
        section,
        {"selection", "min_abs_correlation", "ess_target_ratio", "localization_radius_km", "max_stations", "taper"},
        _PATH,
    )
    selection = section.get("selection")
    if selection not in _POLICIES:
        raise ValueError(f"{_PATH}.selection must be one of: {', '.join(_POLICIES)}")
    cutoff = _number(section, "min_abs_correlation", _PATH)
    if not 0 <= cutoff < 1:
        raise ValueError(f"{_PATH}.min_abs_correlation must lie in [0, 1)")
    target = _number(section, "ess_target_ratio", _PATH) if "ess_target_ratio" in section else None
    if target is not None and not 0 < target <= 1:
        raise ValueError(f"{_PATH}.ess_target_ratio must lie in (0, 1]")
    radius = _number(section, "localization_radius_km", _PATH) if "localization_radius_km" in section else None
    if radius is not None and radius <= 0:
        raise ValueError(f"{_PATH}.localization_radius_km must be positive")
    cap = section.get("max_stations")
    if "max_stations" in section and (type(cap) is not int or cap < 1):
        raise ValueError(f"{_PATH}.max_stations must be a positive integer")
    taper = None
    if "taper" in section:
        path = f"{_PATH}.taper"
        raw = require_mapping(section["taper"], path=path)
        _check_keys(raw, {"full_strength_abs_correlation", "max_error_sd_multiplier"}, path)
        full = _number(raw, "full_strength_abs_correlation", path)
        if not cutoff < full <= 1:
            raise ValueError(f"{path}.full_strength_abs_correlation must exceed min_abs_correlation and be <= 1")
        multiplier = _number(raw, "max_error_sd_multiplier", path)
        if multiplier < 1:
            raise ValueError(f"{path}.max_error_sd_multiplier must be >= 1")
        taper = StationTransferTaper(full, multiplier)
    return StationTransferConfig(selection, cutoff, target, radius, cap, taper)


def validate_protected_station_count(
    config: StationTransferConfig,
    *,
    unit_id: int,
    event_time: datetime,
    station_ids: Iterable[str],
) -> None:
    """Reject a cap that cannot accommodate all accepted protected local stations."""
    if config.max_stations is None or config.selection == "background_correlation":
        return
    accepted = sorted(set(station_ids))
    if len(accepted) > config.max_stations:
        raise ValueError(
            f"Terrain unit {unit_id} at {event_time} has {len(accepted)} accepted protected local stations "
            f"({', '.join(accepted)}), exceeding max_stations={config.max_stations}. Raise or remove the cap."
        )


def station_transfer_depth_output(grids: dict, *, purpose: str = "Station snow-depth transfer") -> dict:
    """Return the unique instantaneous snow-depth source from the model output configuration."""
    return instantaneous_grid_output(grids, name="snowdepth_instantaneous", variable="snow.depth", purpose=purpose)


def instantaneous_grid_output(grids: dict, *, name: str, variable: str, purpose: str) -> dict:
    """Return one unaggregated output matching both the requested name and model variable."""
    matches = [
        field
        for field in grids.get("variables") or []
        if isinstance(field, dict) and field.get("name") == name
    ]
    if len(matches) != 1 or matches[0].get("var") != variable or matches[0].get("agg") is not None:
        raise ValueError(
            f"{purpose} requires exactly one output_data.grids.variables entry with "
            f"var: {variable}, name: {name} and no aggregation."
        )
    return matches[0]
