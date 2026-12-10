"""Measure process CPU time and Linux cgroup CPU pressure."""

import math
import os
import time
from pathlib import Path

import psutil


def cgroup_v2() -> Path | None:
    """Locate the current process's cgroup on the standard Linux mount."""
    try:
        for line in Path("/proc/self/cgroup").read_text().splitlines():
            if line.startswith("0::"):
                path = Path("/sys/fs/cgroup") / line[3:].lstrip("/")
                if (path / "cgroup.procs").is_file():
                    return path
    except OSError:
        pass
    return None


def cpu_quota(directory: Path | None) -> float | None:
    """Return the tightest visible CPU quota in logical CPU equivalents."""
    if directory is None:
        return None
    quota = math.inf
    found = False
    for path in (directory, *directory.parents):
        if not path.is_relative_to("/sys/fs/cgroup"):
            break
        try:
            maximum, period = (path / "cpu.max").read_text().split()
            found = True
            if maximum != "max":
                quota = min(quota, int(maximum) / int(period))
        except (OSError, ValueError, ZeroDivisionError):
            continue
    return quota if found else None


def cpu_pressure_some(directory: Path | None) -> tuple[float | None, float | None]:
    """Read the 10- and 60-second Linux CPU pressure averages."""
    if directory is not None:
        try:
            for line in (directory / "cpu.pressure").read_text().splitlines():
                if line.startswith("some "):
                    fields = dict(item.split("=", 1) for item in line.split()[1:])
                    return float(fields["avg10"]), float(fields["avg60"])
        except (OSError, ValueError, KeyError):
            pass
    return None, None


class ProcessCpuSampler:
    """Sample CPU time for the monitor's process and its descendants."""

    def __init__(self) -> None:
        self.root = psutil.Process(os.getpid())
        self.group = cgroup_v2()
        self.previous: dict[tuple[int, float], float] = {}
        self.previous_time = time.monotonic()

    def sample(self) -> tuple[float | None, float | None]:
        """Return CPU equivalents and percent of observable CPU capacity."""
        current = {}
        assigned = set()
        affinity_available = True
        for process in [self.root, *self.root.children(recursive=True)]:
            try:
                with process.oneshot():
                    times = process.cpu_times()
                    current[process.pid, process.create_time()] = times.user + times.system
                    get_affinity = getattr(process, "cpu_affinity", None)
                    if get_affinity is None:
                        affinity_available = False
                    else:
                        assigned.update(get_affinity())
            except (psutil.AccessDenied, psutil.ZombieProcess):
                affinity_available = False
            except psutil.NoSuchProcess:
                continue
        now = time.monotonic()
        old, self.previous = self.previous, current
        elapsed, self.previous_time = now - self.previous_time, now
        if not old or elapsed <= 0:
            return None, None
        equivalents = sum(current[key] - old[key] for key in current.keys() & old.keys()) / elapsed
        quota = cpu_quota(self.group)
        if not affinity_available or not assigned or quota is None:
            return equivalents, None
        capacity = min(len(assigned), quota)
        return equivalents, min(100.0, 100 * equivalents / capacity) if capacity > 0 else None
