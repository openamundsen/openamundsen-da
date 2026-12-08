"""Resolve requested optical verification instants against the project model clock."""

from __future__ import annotations

from collections import defaultdict
from datetime import datetime
from pathlib import Path
from typing import TYPE_CHECKING

import pandas as pd

from openamundsen_da.io.paths import find_project_yaml, find_setup_yaml, read_step_config
from openamundsen_da.util.config_validators import require_mapping
from openamundsen_da.util.observation_time import (
    match_observation_to_model_time,
    model_timezone,
    parse_model_timestep,
    parse_utc_timestamp,
)
from openamundsen_da.util.yaml_utils import read_yaml_mapping

if TYPE_CHECKING:
    from openamundsen_da.configuration import ProjectConfiguration

_PATH = "data_assimilation.output.verification"
_FIELD = "snow_presence_probability"


def requested_verification_times(project: dict) -> tuple[datetime, ...]:
    """Parse distinct UTC acquisition instants. An omitted or empty request disables capture."""
    da = project.get("data_assimilation") or {}
    output = da.get("output") or {}
    if "verification" not in output:
        return ()
    verification = require_mapping(output["verification"], path=_PATH)
    if unknown := set(verification) - {_FIELD}:
        raise ValueError(f"Unknown settings in {_PATH}: {sorted(map(str, unknown))}")
    if _FIELD not in verification:
        return ()
    settings = require_mapping(verification[_FIELD], path=f"{_PATH}.{_FIELD}")
    if unknown := set(settings) - {"times"}:
        raise ValueError(f"Unknown settings in {_PATH}.{_FIELD}: {sorted(map(str, unknown))}")
    rows = settings.get("times")
    if not isinstance(rows, list):
        raise ValueError(f"{_PATH}.{_FIELD}.times must be a list of timezone-aware acquisition timestamps")
    if rows and da.get("method") == "particle_batch_smoother":
        raise ValueError("Snow-presence verification requires propagating PF members and does not support PBS")
    times = []
    for raw in rows:
        # The model clock and persisted acquisition identity use Python datetime precision.
        try:
            stamp = pd.Timestamp(str(raw))
        except (ValueError, TypeError) as exc:
            raise ValueError(f"{_PATH}.{_FIELD}.times contains an invalid timestamp: {raw!r}") from exc
        if stamp.nanosecond:
            raise ValueError(f"Verification timestamps must be representable to microsecond precision: {raw!r}")
        times.append(parse_utc_timestamp(raw, field=f"{_PATH}.{_FIELD}.times"))
    if len(set(times)) != len(times):
        raise ValueError(f"Duplicate acquisition instant in {_PATH}.{_FIELD}.times")
    return tuple(sorted(times))


def matched_verification_times(project: dict, setup: dict) -> dict[datetime, tuple[datetime, ...]]:
    """Group configured UTC acquisitions by their unique nearest in-project model timestep."""
    requested = requested_verification_times(project)
    if not requested:
        return {}
    if "timezone" not in setup:
        raise ValueError("Snow-presence verification requires setup.timezone")
    zone = model_timezone(setup["timezone"])
    timestep = parse_model_timestep(setup.get("timestep"))
    start = pd.Timestamp(project.get("start_date"))
    end = pd.Timestamp(project.get("end_date"))
    if pd.isna(start) or pd.isna(end) or start.tz is not None or end.tz is not None or end < start:
        raise ValueError("Snow-presence verification requires ordered local project start_date and end_date")
    timeline = pd.date_range(start, end, freq=timestep)
    matches = defaultdict(list)
    for acquired in requested:
        local = pd.Timestamp(acquired).tz_convert(zone).tz_localize(None)
        if not timeline[0] <= local <= timeline[-1]:
            raise ValueError(f"Verification acquisition {acquired.isoformat()} is outside the project model clock")
        # Only the adjoining clock ticks can win. Localizing unrelated ticks across a DST
        # transition can introduce an ambiguous time on dates with no verification request.
        right = min(max(int(timeline.searchsorted(local)), 1), len(timeline) - 1)
        nearby = timeline[max(0, right - 1):right + 1]
        match = match_observation_to_model_time(
            observation_time=acquired, model_times=nearby, timezone_config=setup["timezone"],
        )
        matches[match.model_time].append(acquired)
    return {stamp: tuple(values) for stamp, values in sorted(matches.items())}


def verification_windows(
    config: ProjectConfiguration, steps: list[Path],
) -> dict[Path, dict[datetime, tuple[datetime, ...]]]:
    """Require one actual propagation window with instantaneous depth output for every grid."""
    if not requested_verification_times(config.project):
        return {}
    setup = config.setup
    requests = matched_verification_times(config.project, setup)
    from openamundsen_da.util.validation import validate_depth_output_time

    windows = [(step, read_step_config(step)) for step in steps]
    by_step = defaultdict(dict)
    for stamp, acquisitions in requests.items():
        owners = [
            (step, cfg) for step, cfg in windows
            if pd.Timestamp(cfg["start_date"]) <= stamp <= pd.Timestamp(cfg["end_date"])
        ]
        if len(owners) != 1:
            raise ValueError(f"Expected exactly one propagation window for verification at {stamp}, found {len(owners)}")
        step, cfg = owners[0]
        if ("timezone" in cfg and model_timezone(cfg["timezone"]) != model_timezone(setup["timezone"])) or (
            "timestep" in cfg and parse_model_timestep(cfg["timestep"]) != parse_model_timestep(setup["timestep"])
        ):
            raise ValueError(f"Verification step clock differs from the project clock in {step}")
        validate_depth_output_time(
            setup, cfg, pd.Timestamp(cfg["start_date"]).to_pydatetime(), stamp, purpose="Snow-presence verification",
        )
        by_step[step][stamp] = acquisitions
    return dict(by_step)


def verification_consumers(project_dir: Path) -> tuple[Path, ...]:
    """Return all required retained grids, including after raw member output retirement."""
    project_dir = Path(project_dir)
    try:
        project_yaml = find_project_yaml(project_dir)
    except FileNotFoundError:
        # Legacy/incomplete layouts without a canonical project file have no configured output.
        return ()
    project = read_yaml_mapping(project_yaml, error_cls=ValueError)
    if not requested_verification_times(project):
        return ()
    from openamundsen_da.benchmark.verification_probability import verification_probability_path

    setup = read_yaml_mapping(find_setup_yaml(project_dir.parent.parent), error_cls=ValueError)
    return tuple(verification_probability_path(project_dir, stamp) for stamp in matched_verification_times(project, setup))
