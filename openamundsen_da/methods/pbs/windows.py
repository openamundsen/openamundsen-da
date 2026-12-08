"""Fixed-interval smoothing windows on the project model clock."""

from datetime import date, datetime, timedelta
from pathlib import Path

import pandas as pd

from openamundsen_da.io.paths import infer_project_dir, infer_setup_dir_from_project
from openamundsen_da.methods.daily_aoi_series import step_start_end
from openamundsen_da.observer.fraction_obs import build_obs_candidate_paths
from openamundsen_da.util.observation_time import load_model_clock_config, match_observation_to_model_time
from openamundsen_da.util.station_da import is_station_variable


def window_root(project_dir: Path) -> Path:
    return project_dir / "results" / "pbs"


def water_year_start(options: dict) -> tuple[int, int] | None:
    raw = options.get("water_year_start")
    if raw is None:
        return None
    if not isinstance(raw, dict) or set(raw) != {"month", "day"}:
        raise ValueError("water_year_start requires month and day")
    month, day = raw["month"], raw["day"]
    if type(month) is not int or type(day) is not int:
        raise ValueError("water_year_start month and day must be integers")
    date(2001, month, day)  # must exist in every year
    return month, day


def smoothing_windows(start, end, timestep, annual_start):
    """Split at midnight on each recurring boundary, retaining both endpoints."""
    starts = [start]
    if annual_start:
        for year in range(start.year, end.year + 1):
            boundary = datetime(year, *annual_start)
            if start < boundary <= end:
                if (boundary - start) % timestep != timedelta(0):
                    raise ValueError(f"Water-year boundary {boundary} falls between model timesteps")
                starts.append(boundary)
    return list(zip(starts, [s - timestep for s in starts[1:]] + [end], strict=True))


def window_for_time(bounds, timestamp):
    """Locate a matched local model instant in the prepared smoothing windows."""
    matches = [step for step, (start, end) in bounds.items() if start <= timestamp <= end]
    if len(matches) != 1:
        raise ValueError(f"Model time {timestamp} belongs to {len(matches)} smoothing windows")
    return matches[0]


def window_steps_for_events(steps, events):
    """Resolve station model times and locate the prepared satellite evidence for each event."""
    if not events:
        return []
    bounds = {step: step_start_end(step) for step in steps}
    clock = load_model_clock_config(infer_setup_dir_from_project(infer_project_dir(steps[0])))
    project_start = bounds[steps[0]][0]
    timeline = pd.date_range(project_start, bounds[steps[-1]][1], freq=clock.timestep)
    assigned = []
    for event in events:
        if is_station_variable(event.variable):
            target = datetime.combine(event.date, project_start.time())
            if target not in timeline:
                raise ValueError(f"Station update {target} is outside the model time grid")
            if event.observation_time is not None:
                match = match_observation_to_model_time(
                    observation_time=event.observation_time, model_times=timeline, timezone_config=clock.timezone,
                )
                if match.model_time != target:
                    raise ValueError(f"Station observation_time does not match the scheduled update at {target}")
            assigned.append(window_for_time(bounds, target))
        else:
            # Preparation used the selected acquisition's actual matched model
            # time. Its UTC calendar date may differ from the local window date.
            owners = [step for step in steps if any(path.is_file() for path in build_obs_candidate_paths(
                step_dir=step, variable=event.variable, date=event.date, product=event.product,
            ))]
            if len(owners) != 1:
                raise ValueError(
                    f"Expected one smoothing window with a prepared {event.variable} observation "
                    f"CSV for {event.date}, found {len(owners)}"
                )
            assigned.append(owners[0])
    return assigned
