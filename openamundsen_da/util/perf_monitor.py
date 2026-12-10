"""Minimal performance monitor for project runs (CPU / RAM / storage / thermal).

When enabled, a background thread samples:
- System CPU percent
- System RAM percent/GB
- Filesystem disk usage percent/GB
- Project directory disk usage GB, throttled to avoid expensive scans
- CPU package temperature when host sensors are exposed

Outputs under `<project_dir>/results/plots/perf/`:
- `project_perf_metrics.csv`
- `project_perf.png` (CPU, RAM, project size and optional CPU temperature)

Dependencies: psutil (required), matplotlib (optional for plotting).
If psutil is missing, the monitor logs a warning and no files are written.
"""

from __future__ import annotations

import csv
import json
import os
import shutil
import sys
import tempfile
from dataclasses import dataclass
from datetime import datetime, timezone
from math import isfinite
from pathlib import Path
from threading import Event, Thread
from typing import List

from loguru import logger
from openamundsen_da.io.paths import project_plot_perf_dir
from openamundsen_da.methods.viz.common import force_figure_text_black, save_figure_png
from openamundsen_da.methods.viz.theme import FIGWIDTH_OVERVIEW_PAPER

try:
    import psutil  # type: ignore[import]
except Exception:  # pragma: no cover
    psutil = None  # type: ignore[assignment]

try:
    import matplotlib.pyplot as plt  # type: ignore[import]
except Exception:  # pragma: no cover
    plt = None  # type: ignore[assignment]

PROJECT_PERF_FIGSIZE = (FIGWIDTH_OVERVIEW_PAPER, 2.1)
DEFAULT_DISK_SCAN_INTERVAL_SEC = 150.0
PERF_PLOT_RIGHT_MARGIN_WITH_TEMPERATURE = 0.83
PERF_PLOT_RIGHT_AXIS_GAP_POINTS = 4.0
THERMAL_SYSFS_ROOT_ENV = "OA_DA_THERMAL_SYSFS_ROOT"
DEFAULT_THERMAL_SYSFS_ROOT = Path("/sys/class/hwmon")
PERF_PLOT_COLORS = {
    "cpu": "#0072B2",
    "ram": "#CC79A7",
    "project_size": "#222222",
    "cpu_temp": "#D55E00",
    "cpu_temp_crit": "#8B1A1A",
}


DEFAULT_METRICS = ("host-cpu", "ram", "project-size", "temperature")
CPU_FIELDS = (
    "process_cpu_percent", "process_cpu_equivalents", "cpu_pressure_some_avg10", "cpu_pressure_some_avg60",
)
METRIC_GUIDE = {
    "model-cpu": (
        "Process CPU utilization",
        "is the share of available CPU capacity in use (80–100% is high during parallel computation). "
        "Low utilization and low pressure may justify more workers when parallel work is available.",
    ),
    "cpu-wait": (
        "CPU pressure",
        "(Linux PSI some avg60) measures scheduling delay for tasks ready to run. High utilization "
        "with low pressure indicates little delay. Sustained pressure can favor fewer workers or a larger CPU allocation.",
    ),
    "host-cpu": (
        "System CPU utilization",
        "measures CPU time across all visible logical CPUs. On a system with two hardware threads per "
        "core, 50% can indicate one fully occupied hardware thread per physical core.",
    ),
    "ram": (
        "System RAM utilization",
        "shows the share of physical memory unavailable for new work. Additional workers require enough "
        "available RAM to cover their measured peaks and leave room for temporary increases.",
    ),
    "project-size": (
        "Project size",
        "shows the disk space occupied by project files. Higher concurrency requires sufficient free "
        "disk space for remaining outputs and temporary files from concurrently active workers.",
    ),
    "temperature": (
        "CPU sensor temperature",
        "is the temperature reported by the available CPU sensor. Sustained temperatures near the "
        "documented hardware limit may warrant checking for thermal throttling.",
    ),
}


def add_perf_arguments(parser) -> None:
    """Expose the same performance selection at each run entry point."""
    import argparse

    def parse(value):
        metrics = tuple(dict.fromkeys(value.split(",")))
        if set(metrics) - METRIC_GUIDE.keys():
            raise argparse.ArgumentTypeError("Choose from " + ", ".join(METRIC_GUIDE))
        return metrics

    parser.add_argument("--perf-metrics", type=parse, help="Comma-separated metrics: " + ", ".join(METRIC_GUIDE))
    parser.add_argument("--no-perf-footer", action="store_true", help="Hide the performance plot reading guide")


def _read_metrics(path: Path) -> list[dict[str, str]]:
    if not path.exists():
        return []
    with path.open(newline="", encoding="utf-8") as stream:
        return list(csv.DictReader(stream))


def _cpu_history(rows, field):
    return [_csv_optional_float(row, field) for row in rows]


@dataclass(frozen=True)
class PerfMonitorConfig:
    project_dir: Path
    sample_interval_sec: float = 5.0
    plot_interval_sec: float = 30.0
    disk_scan_interval_sec: float = DEFAULT_DISK_SCAN_INTERVAL_SEC
    run_start: datetime | None = None
    storage_ledger_path: Path | None = None
    temperature_reporting_levels_c: tuple[float, ...] = (85.0, 90.0, 95.0)
    metrics: tuple[str, ...] | None = None
    show_footer: bool = True


@dataclass(frozen=True)
class PerfMonitorHandle:
    """Own one background monitor thread and its final snapshots."""

    config: PerfMonitorConfig
    out_dir: Path
    stop_event: Event
    thread: Thread

    def stop_and_join(self) -> None:
        """Request shutdown and wait until the sampler has fully stopped."""

        self.stop_event.set()
        self.thread.join()

    def capture_now(self) -> bool:
        """Append and render one exact, unthrottled project-size snapshot."""

        return capture_perf_snapshot(self.config, self.out_dir)


@dataclass(frozen=True)
class CpuThermalSample:
    temp_c: float | None
    source: str
    crit_c: float | None = None


@dataclass(frozen=True)
class _ThermalCandidate:
    score: int
    temp_c: float
    source: str
    crit_c: float | None = None


def start_perf_monitor(cfg: PerfMonitorConfig) -> PerfMonitorHandle | None:
    """Start a background performance monitor thread."""
    if psutil is None:
        logger.warning("psutil is not available; performance monitoring is disabled.")
        return None

    out_dir = project_plot_perf_dir(cfg.project_dir)
    try:
        out_dir.mkdir(parents=True, exist_ok=True)
    except Exception as exc:  # pragma: no cover
        logger.warning("Could not create perf monitor output directory {}: {}", out_dir, exc)
        return None

    stop_event = Event()
    thread = Thread(
        target=_monitor_loop,
        args=(cfg, out_dir, stop_event),
        name="oa-da-perf-monitor",
        daemon=True,
    )
    thread.start()
    logger.info("Performance monitor started -> {}", out_dir)
    return PerfMonitorHandle(cfg, out_dir, stop_event, thread)


def _monitor_loop(cfg: PerfMonitorConfig, out_dir: Path, stop_event: Event) -> None:
    csv_path = out_dir / "project_perf_metrics.csv"
    png_path = out_dir / "project_perf.png"
    phase_csv_path = out_dir / "project_perf_phases.csv"
    phase_png_path = out_dir / "project_perf_phases.png"

    history = _read_metrics(csv_path)
    timestamps = [datetime.fromisoformat(row["timestamp"]) for row in history]
    cpu_pct = [_csv_float(row, "cpu_total_pct") for row in history]
    mem_pct = [_csv_float(row, "mem_used_pct") for row in history]
    mem_used_gb = [_csv_float(row, "mem_used_gb") for row in history]
    mem_total_gb = [_csv_float(row, "mem_total_gb") for row in history]
    disk_fs_used_pct = [_csv_float(row, "disk_fs_used_pct") for row in history]
    disk_fs_used_gb = [_csv_float(row, "disk_fs_used_gb") for row in history]
    disk_fs_free_gb = [_csv_float(row, "disk_fs_free_gb") for row in history]
    disk_fs_total_gb = [_csv_float(row, "disk_fs_total_gb") for row in history]
    disk_project_used_gb = [_csv_float(row, "disk_project_used_gb") for row in history]
    cpu_temp_c = _cpu_history(history, "cpu_temp_c")
    cpu_temp_crit_c = _cpu_history(history, "cpu_temp_crit_c")
    cpu_columns = {field: _cpu_history(history, field) for field in CPU_FIELDS}
    metrics = cfg.metrics or DEFAULT_METRICS
    from openamundsen_da.util.perf_cpu import ProcessCpuSampler, cgroup_v2, cpu_pressure_some

    sampler = ProcessCpuSampler() if "model-cpu" in metrics else None
    pressure_group = cgroup_v2() if "cpu-wait" in metrics else None

    last_plot_ts: float | None = None
    last_disk_scan_ts: float | None = None
    last_project_used_gb = 0.0
    run_start = min(_naive_utc(cfg.run_start), timestamps[0]) if cfg.run_start and timestamps else (
        _naive_utc(cfg.run_start) if cfg.run_start else (timestamps[0] if timestamps else datetime.utcnow())
    )
    ledger_path = cfg.storage_ledger_path or (
        cfg.project_dir / "results" / "storage" / "storage_reservation.json"
    )
    baseline_materialized, baseline_removed, current_phase = _storage_ledger_state(ledger_path)
    ledger_baseline = _storage_ledger_baseline(ledger_path)
    if ledger_baseline is None:
        baseline_project_used_gb = _directory_size_gb(cfg.project_dir)
    else:
        (
            baseline_project_used_gb,
            baseline_materialized,
            baseline_removed,
        ) = ledger_baseline
    last_project_used_gb = baseline_project_used_gb
    if current_phase is None:
        last_disk_scan_ts = datetime.utcnow().timestamp()
    phase_events = _load_phase_events(phase_csv_path)
    if phase_events:
        _append_phase_event(
            phase_csv_path,
            datetime.utcnow(),
            "unmonitored_downtime",
        )
        phase_events.append((datetime.utcnow(), "unmonitored_downtime"))
    if current_phase:
        phase_time = datetime.utcnow()
        _append_phase_event(phase_csv_path, phase_time, current_phase)
        phase_events.append((phase_time, current_phase))
    last_phase = current_phase

    while not stop_event.is_set():
        now = datetime.utcnow()
        now_ts = now.timestamp()
        try:
            vm = psutil.virtual_memory() if psutil is not None else None  # type: ignore[assignment]
            cpu_val = psutil.cpu_percent(interval=None) if psutil is not None else 0.0  # type: ignore[assignment]
        except Exception as exc:  # pragma: no cover
            logger.warning("Performance monitor sampling failed: {}", exc)
            break

        timestamps.append(now)
        cpu_pct.append(float(cpu_val))
        if vm is not None:
            mem_pct.append(float(vm.percent))
            mem_used_gb.append(vm.used / (1024.0 * 1024.0 * 1024.0))
            mem_total_gb.append(vm.total / (1024.0 * 1024.0 * 1024.0))
        else:
            mem_pct.append(0.0)
            mem_used_gb.append(0.0)
            mem_total_gb.append(0.0)

        fs_used_pct, fs_used_gb, fs_free_gb, fs_total_gb = _filesystem_disk_usage_gb(cfg.project_dir)
        disk_fs_used_pct.append(fs_used_pct)
        disk_fs_used_gb.append(fs_used_gb)
        disk_fs_free_gb.append(fs_free_gb)
        disk_fs_total_gb.append(fs_total_gb)

        thermal_sample = _sample_cpu_temperature_c() if "temperature" in metrics else CpuThermalSample(None, "unavailable")
        cpu_temp_c.append(thermal_sample.temp_c)
        cpu_temp_crit_c.append(thermal_sample.crit_c)
        equivalents, process_percent = sampler.sample() if sampler else (None, None)
        new_cpu_values = (process_percent, equivalents, *cpu_pressure_some(pressure_group))
        for field, value in zip(CPU_FIELDS, new_cpu_values):
            cpu_columns[field].append(value)

        materialized, removed, phase = _storage_ledger_state(ledger_path)
        if phase is not None:
            last_project_used_gb = max(
                0.0,
                baseline_project_used_gb
                + _bytes_to_gb(materialized - baseline_materialized)
                - _bytes_to_gb(removed - baseline_removed),
            )
            if phase != last_phase:
                _append_phase_event(phase_csv_path, now, phase)
                phase_events.append((now, phase))
                last_phase = phase
        else:
            disk_interval = max(0.0, float(cfg.disk_scan_interval_sec or 0.0))
            if last_disk_scan_ts is None or (now_ts - last_disk_scan_ts) >= disk_interval:
                last_project_used_gb = _directory_size_gb(cfg.project_dir)
                last_disk_scan_ts = now_ts
        disk_project_used_gb.append(last_project_used_gb)

        try:
            _append_csv_row(
                csv_path,
                now,
                cpu_pct[-1],
                mem_pct[-1],
                mem_used_gb[-1],
                mem_total_gb[-1],
                disk_fs_used_pct[-1],
                disk_fs_used_gb[-1],
                disk_fs_free_gb[-1],
                disk_fs_total_gb[-1],
                disk_project_used_gb[-1],
                cpu_temp_c=cpu_temp_c[-1],
                cpu_temp_source=thermal_sample.source,
                cpu_temp_crit_c=cpu_temp_crit_c[-1],
                thermal_sample_ok=thermal_sample.temp_c is not None,
                extra_cpu=new_cpu_values,
            )
        except Exception as exc:  # pragma: no cover
            logger.warning("Performance monitor failed to update CSV {}: {}", csv_path, exc)

        if plt is not None:
            ts = now.timestamp()
            plot_interval = _adaptive_plot_interval_seconds(
                cfg.plot_interval_sec,
                len(timestamps),
            )
            if last_plot_ts is None or (ts - last_plot_ts) >= plot_interval:
                try:
                    _render_plot(
                        png_path,
                        timestamps,
                        cpu_pct,
                        mem_pct,
                        mem_used_gb,
                        mem_total_gb,
                        run_start,
                        disk_fs_used_pct=disk_fs_used_pct,
                        disk_fs_free_gb=disk_fs_free_gb,
                        disk_project_used_gb=disk_project_used_gb,
                        cpu_temp_c=cpu_temp_c,
                        cpu_temp_crit_c=cpu_temp_crit_c,
                        temperature_reporting_levels_c=(
                            cfg.temperature_reporting_levels_c
                        ),
                        metrics=cfg.metrics, show_footer=cfg.show_footer, cpu_columns=cpu_columns,
                    )
                    _render_phase_timeline(
                        phase_png_path,
                        phase_events,
                        end=now,
                    )
                    last_plot_ts = ts
                except Exception as exc:  # pragma: no cover
                    logger.warning("Performance monitor failed to update plot: {}", exc)

        stop_event.wait(cfg.sample_interval_sec)


def _bytes_to_gb(value: float) -> float:
    return float(value) / (1024.0 * 1024.0 * 1024.0)


def _adaptive_plot_interval_seconds(base: float, sample_count: int) -> float:
    """Refresh less often as the retained history grows."""
    base = max(1.0, float(base))
    if sample_count >= 10_000:
        return max(base, 300.0)
    if sample_count >= 2_000:
        return max(base, 120.0)
    if sample_count >= 500:
        return max(base, 60.0)
    return base


def _filesystem_disk_usage_gb(path: Path) -> tuple[float, float, float, float]:
    try:
        usage = shutil.disk_usage(path)
    except Exception as exc:  # pragma: no cover
        logger.warning("Performance monitor disk usage sampling failed for {}: {}", path, exc)
        return 0.0, 0.0, 0.0, 0.0
    total_gb = _bytes_to_gb(usage.total)
    used_gb = _bytes_to_gb(usage.used)
    free_gb = _bytes_to_gb(usage.free)
    used_pct = (used_gb / total_gb * 100.0) if total_gb > 0 else 0.0
    return used_pct, used_gb, free_gb, total_gb


def _directory_size_gb(path: Path) -> float:
    return _bytes_to_gb(project_tree_size_bytes(path))


def project_tree_size_bytes(path: Path) -> int:
    """Return one physical non-symlink project-tree reconciliation."""
    total = 0
    try:
        for entry in os.scandir(path):
            total += _directory_entry_size_bytes(entry)
    except FileNotFoundError:
        return 0
    except Exception as exc:  # pragma: no cover
        logger.warning("Performance monitor project disk scan failed for {}: {}", path, exc)
        return 0
    return total


def _directory_entry_size_bytes(entry: os.DirEntry[str]) -> int:
    try:
        if entry.is_symlink():
            return 0
        if entry.is_file(follow_symlinks=False):
            return int(entry.stat(follow_symlinks=False).st_size)
        if entry.is_dir(follow_symlinks=False):
            total = 0
            with os.scandir(entry.path) as it:
                for child in it:
                    total += _directory_entry_size_bytes(child)
            return total
    except (FileNotFoundError, PermissionError):
        return 0
    return 0


def _storage_ledger_state(path: Path) -> tuple[int, int, str | None]:
    """Return accounting counters from one atomic storage-ledger snapshot."""
    try:
        payload = json.loads(Path(path).read_text(encoding="utf-8"))
    except (FileNotFoundError, OSError, json.JSONDecodeError):
        return 0, 0, None
    try:
        materialized = int(payload.get("materialized_bytes_total", 0))
        removed = int(payload.get("removed_bytes_total", 0))
    except (TypeError, ValueError):
        return 0, 0, None
    if materialized < 0 or removed < 0:
        return 0, 0, None
    phase = str(payload.get("phase") or "").strip() or None
    return materialized, removed, phase


def _storage_ledger_baseline(path: Path) -> tuple[float, int, int] | None:
    try:
        payload = json.loads(Path(path).read_text(encoding="utf-8"))
        size = int(payload["project_size_baseline_bytes"])
        materialized = int(payload.get("project_size_baseline_materialized_bytes", 0))
        removed = int(payload.get("project_size_baseline_removed_bytes", 0))
    except (FileNotFoundError, OSError, KeyError, TypeError, ValueError, json.JSONDecodeError):
        return None
    if min(size, materialized, removed) < 0:
        return None
    return _bytes_to_gb(size), materialized, removed


def _load_phase_events(path: Path) -> list[tuple[datetime, str]]:
    if not path.is_file():
        return []
    import csv

    events: list[tuple[datetime, str]] = []
    try:
        with path.open("r", encoding="utf-8", newline="") as stream:
            for row in csv.DictReader(stream):
                events.append(
                    (datetime.fromisoformat(row["timestamp"]), str(row["phase"]))
                )
    except (OSError, KeyError, ValueError):
        return []
    return events


def _append_phase_event(path: Path, timestamp: datetime, phase: str) -> None:
    is_new = not path.exists()
    with path.open("a", encoding="utf-8") as stream:
        if is_new:
            stream.write("timestamp,phase\n")
        stream.write(
            f"{timestamp.isoformat(timespec='seconds')},{_sanitize_csv_string(phase)}\n"
        )


def record_perf_phase(project_dir: Path, phase: str) -> None:
    """Retain a parent lifecycle phase even when no sampler thread is active."""
    out_dir = project_plot_perf_dir(Path(project_dir))
    out_dir.mkdir(parents=True, exist_ok=True)
    csv_path = out_dir / "project_perf_phases.csv"
    events = _load_phase_events(csv_path)
    normalized = str(phase).strip()
    if not normalized or (events and events[-1][1] == normalized):
        return
    now = datetime.utcnow()
    _append_phase_event(csv_path, now, normalized)
    events.append((now, normalized))
    _render_phase_timeline(
        out_dir / "project_perf_phases.png",
        events,
        end=now,
    )


def _render_phase_timeline(
    out_path: Path,
    events: list[tuple[datetime, str]],
    *,
    end: datetime,
) -> None:
    """Render compact command phases, including explicit monitor gaps."""
    if plt is None or not events:
        return
    import matplotlib.dates as mdates

    fig, axis = plt.subplots(figsize=(PROJECT_PERF_FIGSIZE[0], 1.15))
    palette = {
        "preflight": "#56B4E9",
        "wave_preflight": "#56B4E9",
        "running": "#009E73",
        "project_finalizing": "#E69F00",
        "finalization_admission": "#E69F00",
        "leaf_finalized": "#0072B2",
        "parent_merge": "#CC79A7",
        "parent_render": "#D55E00",
        "completed": "#333333",
        "unmonitored_downtime": "#BDBDBD",
    }
    ordered = sorted(events, key=lambda item: item[0])
    for index, (start, phase) in enumerate(ordered):
        stop = ordered[index + 1][0] if index + 1 < len(ordered) else end
        if stop <= start:
            continue
        axis.axvspan(
            start,
            stop,
            color=palette.get(phase, "#999999"),
            alpha=0.9,
            label=phase,
        )
    handles, labels = axis.get_legend_handles_labels()
    unique = dict(zip(labels, handles, strict=False))
    axis.legend(
        unique.values(),
        unique.keys(),
        loc="upper center",
        bbox_to_anchor=(0.5, -0.22),
        ncol=min(4, max(1, len(unique))),
        fontsize=7,
        frameon=False,
    )
    axis.set_yticks([])
    axis.set_xlabel("Workflow phase")
    axis.xaxis.set_major_formatter(mdates.DateFormatter("%m-%d %H:%M"))
    axis.grid(axis="x", alpha=0.25)
    fig.subplots_adjust(left=0.075, right=0.98, top=0.94, bottom=0.42)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    force_figure_text_black(fig, [axis])
    _save_perf_plot_atomic(fig, out_path)
    plt.close(fig)


def _sample_cpu_temperature_c(sysfs_root: Path | None = None) -> CpuThermalSample:
    """Return the best CPU temperature sample available on this host."""
    psutil_sample = _sample_cpu_temperature_psutil()
    if psutil_sample is not None:
        return psutil_sample
    sysfs_sample = _sample_cpu_temperature_sysfs(sysfs_root)
    if sysfs_sample is not None:
        return sysfs_sample
    return CpuThermalSample(temp_c=None, source="unavailable")


def _sample_cpu_temperature_psutil() -> CpuThermalSample | None:
    if psutil is None:
        return None
    sensors_fn = getattr(psutil, "sensors_temperatures", None)
    if not callable(sensors_fn):
        return None
    try:
        sensors = sensors_fn(fahrenheit=False)
    except Exception:
        return None

    candidates: list[_ThermalCandidate] = []
    for chip, entries in (sensors or {}).items():
        for entry in entries or []:
            label = str(getattr(entry, "label", "") or "")
            temp_c = _thermal_value_c(getattr(entry, "current", None))
            score = _thermal_candidate_score(str(chip), label, temp_c)
            if score is None or temp_c is None:
                continue
            crit_c = _thermal_value_c(getattr(entry, "critical", None))
            if crit_c is None:
                crit_c = _thermal_value_c(getattr(entry, "high", None))
            candidates.append(
                _ThermalCandidate(
                    score=score,
                    temp_c=temp_c,
                    source=_thermal_source("psutil", str(chip), label),
                    crit_c=crit_c,
                )
            )
    return _best_thermal_sample(candidates)


def _sample_cpu_temperature_sysfs(sysfs_root: Path | None = None) -> CpuThermalSample | None:
    if sysfs_root is None:
        root = Path(os.environ.get(THERMAL_SYSFS_ROOT_ENV, str(DEFAULT_THERMAL_SYSFS_ROOT)))
    else:
        root = sysfs_root
    if not root.is_dir():
        return None

    try:
        hwmon_dirs = sorted(path for path in root.glob("hwmon*") if path.is_dir())
    except Exception:
        return None

    candidates: list[_ThermalCandidate] = []
    for hwmon_dir in hwmon_dirs:
        chip = _read_first_line(hwmon_dir / "name") or hwmon_dir.name
        try:
            input_paths = sorted(hwmon_dir.glob("temp*_input"))
        except Exception:
            continue
        for input_path in input_paths:
            sensor_prefix = input_path.name.removesuffix("_input")
            label = _read_first_line(hwmon_dir / f"{sensor_prefix}_label") or sensor_prefix
            temp_c = _thermal_value_c(_read_first_line(input_path), millidegrees=True)
            score = _thermal_candidate_score(chip, label, temp_c)
            if score is None or temp_c is None:
                continue
            crit_c = _thermal_value_c(_read_first_line(hwmon_dir / f"{sensor_prefix}_crit"), millidegrees=True)
            if crit_c is None:
                crit_c = _thermal_value_c(_read_first_line(hwmon_dir / f"{sensor_prefix}_max"), millidegrees=True)
            candidates.append(
                _ThermalCandidate(
                    score=score,
                    temp_c=temp_c,
                    source=_thermal_source("sysfs", chip, label),
                    crit_c=crit_c,
                )
            )
    return _best_thermal_sample(candidates)


def _thermal_value_c(value: object, *, millidegrees: bool = False) -> float | None:
    if value is None:
        return None
    try:
        parsed = float(value)
    except (TypeError, ValueError):
        return None
    if millidegrees:
        parsed /= 1000.0
    if not isfinite(parsed) or parsed <= 0.0 or parsed > 130.0:
        return None
    return parsed


def _thermal_candidate_score(chip: str, label: str, temp_c: float | None) -> int | None:
    if temp_c is None:
        return None
    chip_norm = chip.strip().lower()
    label_norm = label.strip().lower()
    if chip_norm == "k10temp" and label_norm == "tctl":
        return 0
    if chip_norm == "k10temp" and label_norm == "tdie":
        return 1
    if "package id 0" in label_norm:
        return 2
    if chip_norm == "lenovo_ec" and label_norm == "cpu1":
        return 3
    if "package" in label_norm:
        return 4
    if "cpu" in label_norm:
        return 5
    if label_norm.startswith("core") or " core " in f" {label_norm} ":
        return 6
    if chip_norm == "k10temp":
        return 7
    if "cpu" in chip_norm or "processor" in chip_norm:
        return 8
    return None


def _best_thermal_sample(candidates: list[_ThermalCandidate]) -> CpuThermalSample | None:
    if not candidates:
        return None
    candidate = sorted(candidates, key=lambda item: (item.score, -item.temp_c))[0]
    return CpuThermalSample(temp_c=candidate.temp_c, source=candidate.source, crit_c=candidate.crit_c)


def _thermal_source(kind: str, chip: str, label: str) -> str:
    parts = [kind, chip.strip() or "unknown"]
    if label.strip():
        parts.append(label.strip())
    return ":".join(_sanitize_csv_string(part) for part in parts)


def _read_first_line(path: Path) -> str | None:
    try:
        with path.open("r", encoding="utf-8", errors="replace") as handle:
            line = handle.readline().strip()
    except (OSError, UnicodeError):
        return None
    return line or None


def _format_optional_csv_float(value: float | None) -> str:
    if value is None:
        return ""
    try:
        parsed = float(value)
    except (TypeError, ValueError):
        return ""
    if not isfinite(parsed):
        return ""
    return f"{parsed:.3f}"


def _sanitize_csv_string(value: object) -> str:
    sanitized = (
        str(value or "")
        .replace(",", ";")
        .replace("\n", " ")
        .replace("\r", " ")
        .strip()
    )
    return sanitized or "unavailable"


def _append_csv_row(
    csv_path: Path,
    t: datetime,
    cpu_total_pct: float,
    mem_used_pct: float,
    mem_used_gb: float,
    mem_total_gb: float,
    disk_fs_used_pct: float = 0.0,
    disk_fs_used_gb: float = 0.0,
    disk_fs_free_gb: float = 0.0,
    disk_fs_total_gb: float = 0.0,
    disk_project_used_gb: float = 0.0,
    cpu_temp_c: float | None = None,
    cpu_temp_source: str = "unavailable",
    cpu_temp_crit_c: float | None = None,
    thermal_sample_ok: bool = False,
    extra_cpu: tuple[float | None, ...] = (None, None, None, None),
) -> None:
    legacy_header = (
        "timestamp,cpu_total_pct,mem_used_pct,mem_used_gb,mem_total_gb,"
        "disk_fs_used_pct,disk_fs_used_gb,disk_fs_free_gb,disk_fs_total_gb,"
        "disk_project_used_gb,cpu_temp_c,cpu_temp_source,cpu_temp_crit_c,thermal_sample_ok"
    )
    header = legacy_header + "," + ",".join(CPU_FIELDS)
    previous_header = legacy_header + "," + ",".join(CPU_FIELDS[:-1])
    old_headers = {legacy_header, previous_header}
    if csv_path.exists():
        with csv_path.open(encoding="utf-8") as stream:
            old_header = stream.readline().rstrip("\r\n")
            if old_header in old_headers:
                rows = stream.readlines()
            elif old_header != header:
                raise ValueError(f"Unrecognized performance CSV header: {csv_path}")
        if old_header in old_headers:
            with tempfile.NamedTemporaryFile(mode="w", dir=csv_path.parent, delete=False, encoding="utf-8") as stream:
                temporary = Path(stream.name)
                try:
                    stream.write(header + "\n")
                    missing = header.count(",") - old_header.count(",")
                    for row in rows:
                        stream.write(row.rstrip("\r\n") + "," * missing + "\n")
                    stream.close()
                    temporary.replace(csv_path)
                finally:
                    temporary.unlink(missing_ok=True)
    else:
        csv_path.write_text(header + "\n", encoding="utf-8")
    source = _sanitize_csv_string(cpu_temp_source)
    line = (
        f"{t.isoformat(timespec='seconds')},{cpu_total_pct:.3f},{mem_used_pct:.3f},"
        f"{mem_used_gb:.3f},{mem_total_gb:.3f},"
        f"{disk_fs_used_pct:.3f},{disk_fs_used_gb:.3f},{disk_fs_free_gb:.3f},{disk_fs_total_gb:.3f},"
        f"{disk_project_used_gb:.3f},{_format_optional_csv_float(cpu_temp_c)},{source},"
        f"{_format_optional_csv_float(cpu_temp_crit_c)},{str(bool(thermal_sample_ok)).lower()},"
        + ",".join(_format_optional_csv_float(value) for value in extra_cpu)
    )
    with csv_path.open("a", encoding="utf-8") as stream:
        stream.write(line + "\n")


def _csv_float(row: dict[str, str], key: str, *, default: float = 0.0) -> float:
    value = row.get(key, "")
    try:
        return float(value) if value not in (None, "") else default
    except (TypeError, ValueError):
        return default


def _csv_optional_float(row: dict[str, str], key: str) -> float | None:
    value = row.get(key, "")
    if value in (None, ""):
        return None
    try:
        parsed = float(value)
    except (TypeError, ValueError):
        return None
    return parsed if isfinite(parsed) else None


def _naive_utc(value: datetime) -> datetime:
    if value.tzinfo is None:
        return value
    return value.astimezone(timezone.utc).replace(tzinfo=None)


def capture_perf_snapshot(cfg: PerfMonitorConfig, out_dir: Path | None = None) -> bool:
    """Append and render one unthrottled snapshot from an existing monitor CSV."""

    if psutil is None:
        return False
    out_dir = Path(out_dir) if out_dir is not None else project_plot_perf_dir(cfg.project_dir)
    csv_path = out_dir / "project_perf_metrics.csv"
    png_path = out_dir / "project_perf.png"
    if not csv_path.is_file():
        logger.warning("Performance monitor final snapshot skipped; CSV is missing: {}", csv_path)
        return False

    try:
        import csv

        with csv_path.open("r", encoding="utf-8", newline="") as stream:
            rows = list(csv.DictReader(stream))
        if not rows:
            raise ValueError("CSV has no data rows")

        timestamps = [datetime.fromisoformat(row["timestamp"]) for row in rows]
        cpu_pct = [_csv_float(row, "cpu_total_pct") for row in rows]
        mem_pct = [_csv_float(row, "mem_used_pct") for row in rows]
        mem_used_gb = [_csv_float(row, "mem_used_gb") for row in rows]
        mem_total_gb = [_csv_float(row, "mem_total_gb") for row in rows]
        disk_fs_used_pct = [_csv_float(row, "disk_fs_used_pct") for row in rows]
        disk_fs_free_gb = [_csv_float(row, "disk_fs_free_gb") for row in rows]
        disk_project_used_gb = [_csv_float(row, "disk_project_used_gb") for row in rows]
        cpu_temp_c = [_csv_optional_float(row, "cpu_temp_c") for row in rows]
        cpu_temp_crit_c = [_csv_optional_float(row, "cpu_temp_crit_c") for row in rows]

        now = datetime.utcnow()
        vm = psutil.virtual_memory()
        cpu_value = float(psutil.cpu_percent(interval=None))
        fs_used_pct, fs_used_gb, fs_free_gb, fs_total_gb = _filesystem_disk_usage_gb(cfg.project_dir)
        project_used_gb = _directory_size_gb(cfg.project_dir)
        thermal = (_sample_cpu_temperature_c() if "temperature" in (cfg.metrics or DEFAULT_METRICS)
                   else CpuThermalSample(None, "unavailable"))

        timestamps.append(now)
        cpu_pct.append(cpu_value)
        mem_pct.append(float(vm.percent))
        mem_used_gb.append(_bytes_to_gb(vm.used))
        mem_total_gb.append(_bytes_to_gb(vm.total))
        disk_fs_used_pct.append(fs_used_pct)
        disk_fs_free_gb.append(fs_free_gb)
        disk_project_used_gb.append(project_used_gb)
        cpu_temp_c.append(thermal.temp_c)
        cpu_temp_crit_c.append(thermal.crit_c)

        _append_csv_row(
            csv_path,
            now,
            cpu_value,
            float(vm.percent),
            _bytes_to_gb(vm.used),
            _bytes_to_gb(vm.total),
            fs_used_pct,
            fs_used_gb,
            fs_free_gb,
            fs_total_gb,
            project_used_gb,
            cpu_temp_c=thermal.temp_c,
            cpu_temp_source=thermal.source,
            cpu_temp_crit_c=thermal.crit_c,
            thermal_sample_ok=thermal.temp_c is not None,
        )
        if plt is not None:
            run_start = _naive_utc(cfg.run_start) if cfg.run_start is not None else timestamps[0]
            _render_plot(
                png_path,
                timestamps,
                cpu_pct,
                mem_pct,
                mem_used_gb,
                mem_total_gb,
                run_start,
                disk_fs_used_pct=disk_fs_used_pct,
                disk_fs_free_gb=disk_fs_free_gb,
                disk_project_used_gb=disk_project_used_gb,
                cpu_temp_c=cpu_temp_c,
                cpu_temp_crit_c=cpu_temp_crit_c,
                temperature_reporting_levels_c=(
                    cfg.temperature_reporting_levels_c
                ),
                metrics=cfg.metrics, show_footer=cfg.show_footer,
                cpu_columns={field: _cpu_history(rows, field) + [None] for field in CPU_FIELDS},
            )
            _render_phase_timeline(
                out_dir / "project_perf_phases.png",
                _load_phase_events(out_dir / "project_perf_phases.csv"),
                end=now,
            )
        return True
    except Exception as exc:  # pragma: no cover - final monitoring is best effort
        logger.warning("Performance monitor final snapshot failed for {}: {}", cfg.project_dir, exc)
        return False


def _draw_reading_guide(fig, rows: list[tuple[str, str]]) -> float:
    """Wrap the reading guide to the figure's available text width."""
    if not rows:
        return 0.0

    from matplotlib.font_manager import FontProperties

    renderer = fig.canvas.get_renderer()
    body = FontProperties(size=7)
    heading = FontProperties(size=7, weight="bold")
    left, right = 0.03, 0.97

    def text_width(text, properties):
        return renderer.get_text_width_height_descent(text, properties, ismath=False)[0]

    wrapped = []
    for name, description in rows:
        name_width = text_width(name + " ", heading)
        width = (right - left) * fig.bbox.width
        line, lines = "", []
        for word in description.split():
            candidate = f"{line} {word}" if line else word
            budget = width if lines else width - name_width
            if line and text_width(candidate, body) > budget:
                lines.append(line)
                line = word
            else:
                line = candidate
        lines.append(line)
        wrapped.append((name, name_width / fig.bbox.width, lines))

    row_heights = [0.125 * len(lines) + 0.08 for _, _, lines in wrapped]
    footer_height = sum(row_heights) + 0.10
    height = fig.get_figheight() + footer_height
    fig.set_figheight(height)
    y = footer_height - 0.05
    for (name, name_offset, lines), row_height in zip(wrapped, row_heights):
        fig.text(left, y / height, name, va="top", fontproperties=heading)
        fig.text(left + name_offset, y / height, lines[0], va="top", fontproperties=body)
        if len(lines) > 1:
            fig.text(left, (y - 0.125) / height, "\n".join(lines[1:]),
                     va="top", fontproperties=body, linespacing=1.2)
        y -= row_height
    return footer_height


def _render_plot(
    out_path: Path,
    timestamps: List[datetime],
    cpu_pct: List[float],
    mem_pct: List[float],
    mem_used_gb: List[float],
    mem_total_gb: List[float],
    run_start: datetime,
    disk_fs_used_pct: List[float] | None = None,
    disk_fs_free_gb: List[float] | None = None,
    disk_project_used_gb: List[float] | None = None,
    cpu_temp_c: List[float | None] | None = None,
    cpu_temp_crit_c: List[float | None] | None = None,
    temperature_reporting_levels_c: tuple[float, ...] = (85.0, 90.0, 95.0),
    metrics: tuple[str, ...] | None = None,
    show_footer: bool = True,
    cpu_columns: dict[str, list[float | None]] | None = None,
) -> None:
    if not timestamps or plt is None:
        return

    selected = metrics or DEFAULT_METRICS
    if "temperature" not in selected:
        cpu_temp_c = cpu_temp_crit_c = None
    if "project-size" not in selected:
        disk_project_used_gb = None
    full_timestamps = list(timestamps)
    full_project_size = list(disk_project_used_gb or [])
    full_temp = _optional_plot_series(cpu_temp_c)
    indices = _plot_sample_indices(timestamps)
    timestamps = [timestamps[index] for index in indices]
    cpu_pct = _gap_broken_series(
        timestamps,
        [cpu_pct[index] for index in indices],
    )
    mem_pct = _gap_broken_series(
        timestamps,
        [mem_pct[index] for index in indices],
    )
    mem_used_gb = [mem_used_gb[index] for index in indices]
    mem_total_gb = [mem_total_gb[index] for index in indices]
    disk_project_used_gb = (
        _gap_broken_series(
            timestamps,
            [disk_project_used_gb[index] for index in indices],
        )
        if disk_project_used_gb
        else []
    )
    cpu_temp_c = (
        _gap_broken_series(
            timestamps,
            [cpu_temp_c[index] for index in indices],
            missing=None,
        )
        if cpu_temp_c
        else []
    )
    cpu_temp_crit_c = (
        _gap_broken_series(
            timestamps,
            [cpu_temp_crit_c[index] for index in indices],
            missing=None,
        )
        if cpu_temp_crit_c
        else []
    )

    width, height = PROJECT_PERF_FIGSIZE
    if metrics is not None:
        height *= 1.22
    fig, ax1 = plt.subplots(figsize=(width, height))
    shown = []
    equivalents_axis = None
    columns = cpu_columns or {}
    for key, field, label, color in (
        ("model-cpu", CPU_FIELDS[0], "Process CPU [%]", "#440154"),
        ("cpu-wait", CPU_FIELDS[3], "CPU pressure (some avg60) [%]", "#31688E"),
    ):
        if key not in selected:
            continue
        data = columns.get(field, [])
        if key == "model-cpu" and not any(value is not None for value in data):
            data = columns.get(CPU_FIELDS[1], [])
            if any(value is not None for value in data):
                equivalents_axis = ax1.twinx()
                equivalents_axis.spines["right"].set_position(("axes", 1.16 if cpu_temp_c else 1.08))
                equivalents_axis.set_ylabel("Process CPU [CPU equivalents]")
                equivalents_axis.plot(timestamps, [data[i] for i in indices], color=color, linewidth=1.2,
                                      label="Process CPU [CPU equivalents]")
                shown.append(key)
        elif any(value is not None for value in data):
            series = _gap_broken_series(timestamps, [data[i] for i in indices], missing=None)
            ax1.plot(timestamps, series, label=label, color=color, linewidth=1.2)
            shown.append(key)

    if "host-cpu" in selected:
        ax1.plot(timestamps, cpu_pct, label="CPU [%]", color=PERF_PLOT_COLORS["cpu"] if metrics is None else "#414487", linewidth=1.2 if metrics is not None else None)
        shown.append("host-cpu")
    if "ram" in selected:
        ax1.plot(timestamps, mem_pct, label="RAM [%]" if metrics is None else "System RAM [%]",
                 color=PERF_PLOT_COLORS["ram"] if metrics is None else "#1F9E89",
                 linewidth=1.2 if metrics is not None else None)
        shown.append("ram")
    ax1.set_ylabel("CPU / RAM [%]")
    ax1.set_ylim(bottom=0, top=100 if metrics is not None else None)
    ax1.grid(True, alpha=0.3)

    ax2 = ax1.twinx()
    if metrics is not None:
        ax1.set_zorder(ax2.get_zorder() + 1)
        ax1.patch.set_visible(False)
    if disk_project_used_gb:
        shown.append("project-size")
        ax2.plot(
            timestamps,
            disk_project_used_gb,
            label="Project size [GB]",
            color=PERF_PLOT_COLORS["project_size"] if metrics is None else "#999999",
            linewidth=0.9 if metrics is not None else None,
            linestyle="-",
        )
    if disk_project_used_gb:
        ax2.set_ylabel("Project size [GB]")
    else:
        ax2.set_yticks([])
    ax2.set_ylim(bottom=0)

    ax3 = None
    cpu_temp_plot = _optional_plot_series(cpu_temp_c)
    cpu_temp_values = [value for value in cpu_temp_plot if value is not None]
    cpu_temp_crit_plot = _optional_plot_series(cpu_temp_crit_c)
    cpu_temp_crit_values = [value for value in cpu_temp_crit_plot if value is not None]
    if cpu_temp_values:
        shown.append("temperature")
        ax3 = ax1.twinx()
        ax3.plot(
            timestamps,
            cpu_temp_plot,
            label="CPU temp [°C]",
            color=PERF_PLOT_COLORS["cpu_temp"] if metrics is None else "#5EC962",
            linewidth=1.4,
        )
        if cpu_temp_crit_values:
            ax3.plot(
                timestamps,
                cpu_temp_crit_plot,
                label="CPU temp crit [°C]",
                color=PERF_PLOT_COLORS["cpu_temp_crit"],
                linestyle=":",
                linewidth=1.1,
            )
        temp_axis_top = max(100.0, max([*cpu_temp_values, *cpu_temp_crit_values]) * 1.08)
        ax3.set_ylabel("CPU temp [°C]")
        ax3.set_ylim(bottom=0, top=temp_axis_top)

    axes = [ax1, ax2] + ([ax3] if ax3 is not None else [])
    if equivalents_axis is not None:
        axes.append(equivalents_axis)
    lines = [line for axis in axes for line in axis.get_lines()]
    labels = [line.get_label() for line in lines]
    ax1.legend(
        lines,
        labels,
        loc="upper center",
        bbox_to_anchor=(0.5, -0.26),
        fontsize=8,
        ncol=max(1, len(labels)),
        columnspacing=1.0, handlelength=1.4,
        frameon=False,
    )

    elapsed_sec = max(0, int((timestamps[-1] - run_start).total_seconds()))
    hh, rem = divmod(elapsed_sec, 3600)
    mm = rem // 60
    elapsed_hhmm = f"{hh:02d}:{mm:02d}"
    peak_project_size = max(full_project_size) if full_project_size else 0.0
    final_project_size = full_project_size[-1] if full_project_size else 0.0
    summary_parts = [f"Elapsed: {elapsed_hhmm}"]
    temperature_hours_summary: str | None = None
    full_temp_values = [value for value in full_temp if value is not None]
    if full_temp_values:
        summary_parts.append(
            "CPU temp p50/p95/max: "
            f"{_percentile(full_temp_values, 50):.1f}/"
            f"{_percentile(full_temp_values, 95):.1f}/"
            f"{max(full_temp_values):.1f} °C"
        )
        above = _temperature_time_above(
            full_timestamps,
            full_temp,
            temperature_reporting_levels_c,
        )
        temperature_hours_summary = (
            "Temp hours "
            + "/".join(
                f">={level:g}°:{above[level] / 3600.0:.1f}"
                for level in temperature_reporting_levels_c
            )
        )
    if "ram" in selected:
        summary_parts.append(f"Peak RAM: {max(mem_used_gb or [0]):.1f} / {max(mem_total_gb or [0]):.1f} GB")
    if "project-size" in selected:
        summary_parts.append(f"Project: peak {peak_project_size:.1f} GB → final {final_project_size:.1f} GB")
    summary = "   ".join(summary_parts)
    if temperature_hours_summary is not None:
        summary += "\n" + temperature_hours_summary
    paragraphs = []
    if metrics is not None and show_footer:
        for key in shown:
            name, explanation = METRIC_GUIDE[key]
            if key == "model-cpu" and equivalents_axis is not None:
                explanation = "shows CPU time as fully used logical CPUs when the allocation cannot be determined."
            paragraphs.append((name, explanation))
    footer_height = _draw_reading_guide(fig, paragraphs)
    full_height = height + footer_height
    fig.text(0.5, 0.985, summary, ha="center", va="top", fontsize=9)

    right_margin = PERF_PLOT_RIGHT_MARGIN_WITH_TEMPERATURE if ax3 is not None else 0.91
    if equivalents_axis is not None:
        right_margin = 0.75 if ax3 is not None else 0.81
    fig.subplots_adjust(
        left=0.09 if metrics is not None else 0.075,
        right=right_margin,
        top=(footer_height + (0.78 if temperature_hours_summary is not None else 0.86) * height) / full_height,
        bottom=(footer_height + 0.27 * height) / full_height,
    )
    if timestamps[0] < timestamps[-1]:
        ax1.set_xlim(timestamps[0], timestamps[-1])
    _show_every_second_time_label(ax1)
    if ax3 is not None and equivalents_axis is None:
        _layout_performance_right_axes(fig, ax1, ax2, ax3)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    force_figure_text_black(fig, axes)
    _save_perf_plot_atomic(fig, out_path)
    plt.close(fig)


def _layout_performance_right_axes(
    fig: object,
    primary_axis: object,
    project_axis: object,
    temperature_axis: object,
) -> None:
    """Separate the two right axes using their rendered text footprints."""

    gap_px = PERF_PLOT_RIGHT_AXIS_GAP_POINTS * float(fig.dpi) / 72.0
    base_right = PERF_PLOT_RIGHT_MARGIN_WITH_TEMPERATURE

    # Two passes are sufficient: the first measures the text and reserves the
    # required figure margin; the second repositions the outer spine after the
    # primary axes width changes.
    for pass_index in range(2):
        fig.canvas.draw()
        renderer = fig.canvas.get_renderer()
        axes_right_px = float(primary_axis.transAxes.transform((1.0, 0.0))[0])
        project_bbox = project_axis.yaxis.get_tightbbox(renderer)
        project_right_px = max(
            axes_right_px,
            float(project_bbox.x1) if project_bbox is not None else axes_right_px,
        )
        temperature_spine_px = project_right_px + gap_px
        temperature_spine_axes = float(
            primary_axis.transAxes.inverted().transform((temperature_spine_px, 0.0))[0]
        )
        temperature_axis.spines["right"].set_position(
            ("axes", temperature_spine_axes)
        )

        if pass_index == 0:
            fig.canvas.draw()
            renderer = fig.canvas.get_renderer()
            temperature_bbox = temperature_axis.yaxis.get_tightbbox(renderer)
            temperature_right_px = max(
                temperature_spine_px,
                float(temperature_bbox.x1)
                if temperature_bbox is not None
                else temperature_spine_px,
            )
            outer_width_px = temperature_right_px - axes_right_px
            available_right_px = float(fig.bbox.width) - gap_px
            required_right = (
                available_right_px - outer_width_px
            ) / float(fig.bbox.width)
            fig.subplots_adjust(right=min(base_right, required_right))


def _show_every_second_time_label(axis: object) -> None:
    """Hide alternate time-label text without changing ticks or grid positions."""

    from matplotlib.ticker import Formatter

    axis.figure.canvas.draw()
    formatter = axis.xaxis.get_major_formatter()

    class _AlternatingFormatter(Formatter):
        def __call__(self, value: float, position: int | None = None) -> str:
            if position is not None and position % 2 == 1:
                return ""
            return formatter(value, position)

        def set_locs(self, locs: object) -> None:
            super().set_locs(locs)
            formatter.set_locs(locs)

        def get_offset(self) -> str:
            return formatter.get_offset()

    axis.xaxis.set_major_formatter(_AlternatingFormatter())


def _optional_plot_series(values: List[float | None] | None) -> list[float | None]:
    if not values:
        return []
    plotted: list[float | None] = []
    for value in values:
        plotted.append(_finite_float(value))
    return plotted


def _plot_sample_indices(
    timestamps: List[datetime],
    *,
    maximum: int = 2400,
) -> list[int]:
    """Bound PNG work while preserving both endpoints and detected gaps."""
    count = len(timestamps)
    if count <= maximum:
        return list(range(count))
    stride = max(1, (count - 2 + maximum - 3) // (maximum - 2))
    selected = {0, count - 1, *range(1, count - 1, stride)}
    gap_limit = _gap_limit_seconds(timestamps)
    for index in range(1, count):
        if (timestamps[index] - timestamps[index - 1]).total_seconds() > gap_limit:
            selected.update((index - 1, index))
    return sorted(selected)


def _gap_limit_seconds(timestamps: List[datetime]) -> float:
    intervals = sorted(
        (current - previous).total_seconds()
        for previous, current in zip(timestamps, timestamps[1:], strict=False)
        if current > previous
    )
    if not intervals:
        return float("inf")
    median = intervals[len(intervals) // 2]
    return max(60.0, median * 3.0)


def _gap_broken_series(
    timestamps: List[datetime],
    values: list,
    *,
    missing: object = float("nan"),
) -> list:
    plotted = list(values)
    gap_limit = _gap_limit_seconds(timestamps)
    for index in range(1, len(timestamps)):
        if (timestamps[index] - timestamps[index - 1]).total_seconds() > gap_limit:
            plotted[index] = missing
    return plotted


def _percentile(values: list[float], percentile: float) -> float:
    ordered = sorted(values)
    if len(ordered) == 1:
        return ordered[0]
    position = (len(ordered) - 1) * percentile / 100.0
    lower = int(position)
    upper = min(lower + 1, len(ordered) - 1)
    fraction = position - lower
    return ordered[lower] * (1.0 - fraction) + ordered[upper] * fraction


def _temperature_time_above(
    timestamps: List[datetime],
    values: list[float | None],
    levels: tuple[float, ...],
) -> dict[float, float]:
    durations = {float(level): 0.0 for level in levels}
    gap_limit = _gap_limit_seconds(timestamps)
    for previous_time, current_time, value in zip(
        timestamps,
        timestamps[1:],
        values,
        strict=False,
    ):
        elapsed = (current_time - previous_time).total_seconds()
        if elapsed <= 0 or elapsed > gap_limit or value is None:
            continue
        for level in durations:
            if value >= level:
                durations[level] += elapsed
    return durations


def _finite_float(value: float | None) -> float | None:
    if value is None:
        return None
    try:
        parsed = float(value)
    except (TypeError, ValueError):
        return None
    if not isfinite(parsed):
        return None
    return parsed


def _save_perf_plot_atomic(fig, out_path: Path) -> None:
    """Replace the performance PNG only after a complete image was written."""
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            dir=out_path.parent,
            prefix=f".{out_path.name}.",
            suffix=".tmp.png",
            delete=False,
        ) as tmp:
            tmp_path = Path(tmp.name)
        save_figure_png(fig, tmp_path)
        tmp_path.chmod(0o644)
        os.replace(tmp_path, out_path)
        tmp_path = None
    finally:
        if tmp_path is not None:
            tmp_path.unlink(missing_ok=True)


def cli_main(argv: List[str] | None = None) -> int:
    """Foreground performance monitor for a project directory."""
    import argparse

    p = argparse.ArgumentParser(
        prog="oa-da-perf-monitor",
        description="Monitor CPU/RAM/disk usage and optional CPU temperature for a project directory.",
    )
    p.add_argument("--project-dir", required=True, type=Path, help="Project directory (contains steps/)")
    p.add_argument("--sample-interval", type=float, default=5.0, help="Sampling interval in seconds (default: 5)")
    p.add_argument("--plot-interval", type=float, default=30.0, help="Plot refresh interval in seconds (default: 30)")
    p.add_argument(
        "--disk-scan-interval",
        type=float,
        default=DEFAULT_DISK_SCAN_INTERVAL_SEC,
        help="Recursive project directory disk scan interval in seconds (default: 150)",
    )
    p.add_argument("--log-level", default="INFO", help="Log level (default: INFO)")
    add_perf_arguments(p)
    args = p.parse_args(argv)

    logger.remove()
    logger.add(sys.stdout, level=args.log_level.upper(), colorize=True, enqueue=True)

    if psutil is None:
        logger.error("psutil is required for performance monitoring but is not installed.")
        return 1

    project_dir = Path(args.project_dir)
    out_dir = project_plot_perf_dir(project_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    cfg = PerfMonitorConfig(
        project_dir=project_dir,
        sample_interval_sec=float(args.sample_interval or 5.0),
        plot_interval_sec=float(args.plot_interval or 30.0),
        disk_scan_interval_sec=float(
            args.disk_scan_interval or DEFAULT_DISK_SCAN_INTERVAL_SEC
        ),
        run_start=datetime.utcnow(),
        metrics=args.perf_metrics, show_footer=not args.no_perf_footer,
    )
    stop_event = Event()
    try:
        _monitor_loop(cfg, out_dir, stop_event)
        return 0
    except KeyboardInterrupt:
        logger.info("Performance monitor interrupted by user.")
        return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(cli_main())
