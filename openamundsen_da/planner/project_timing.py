"""Fixed project times used to check assimilation schedule dates."""

from collections.abc import Collection
from dataclasses import dataclass
from datetime import date, datetime, time, timedelta

from openamundsen_da.pipeline.project_skeleton import ProjectConfig, ProjectStepPlan, propagation_windows
from openamundsen_da.util.observation_time import parse_model_timestep


def _project_datetime(project, field):
    try:
        stamp = datetime.fromisoformat(str(project[field]))
    except (KeyError, ValueError) as exc:
        raise ValueError(f"project.{field} must be an ISO date or datetime") from exc
    if stamp.tzinfo is not None:
        raise ValueError(f"project.{field} must use local model time without a timezone offset")
    return stamp


@dataclass(frozen=True)
class ProjectTiming:
    start: datetime
    end: datetime
    timestep: timedelta
    batch: bool
    ensemble_open_loop: bool = False

    @classmethod
    def from_config(cls, project, setup):
        start = _project_datetime(project, "start_date")
        end = _project_datetime(project, "end_date")
        if start >= end:
            raise ValueError("Project start_date must precede end_date")
        da = project.get("data_assimilation", {})
        if not isinstance(da, dict):
            raise ValueError("project.data_assimilation must be a mapping")
        return cls(
            start=start, end=end, timestep=parse_model_timestep(setup.get("timestep")),
            batch=da.get("method") == "particle_batch_smoother",
            ensemble_open_loop=da.get("method") == "ensemble_open_loop",
        )

    def contains(self, day: date) -> bool:
        return self.start.date() <= day <= self.end.date()

    def windows(self, dates: Collection[date]) -> dict[date, ProjectStepPlan]:
        """Resolve event windows with the same final propagation step as preparation."""
        for day in dates:
            if not self.contains(day):
                raise ValueError(f"{day} outside project period {self.start.date()} through {self.end.date()}")
        if self.ensemble_open_loop and dates:
            raise ValueError("ensemble_open_loop has no assimilation windows")
        if self.batch:
            # Smoothing matches acquisitions on the continuous project clock before
            # assigning the matched model instant to its (possibly annual) window.
            return dict.fromkeys(dates, ProjectStepPlan("project", self.start, self.end))
        ordered = sorted(dates)
        config = ProjectConfig(self.start, self.end, [datetime.combine(day, time.min) for day in ordered])
        # Each event closes one propagation window. The final window has no update.
        windows = propagation_windows(self.timestep, config)
        return dict(zip(ordered, windows[:-1], strict=True))
