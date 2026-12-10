from __future__ import annotations

from datetime import datetime, timedelta
import json
from pathlib import Path
import stat
from types import SimpleNamespace

import pytest
from PIL import Image

from openamundsen_da.methods.viz.theme import EXPORT_DPI, FIGWIDTH_OVERVIEW_PAPER
from openamundsen_da.util import perf_monitor


def test_project_perf_plot_uses_report_overview_page_width(tmp_path: Path) -> None:
    if perf_monitor.plt is None:
        pytest.skip("matplotlib is not available")

    start = datetime(2026, 1, 1, 12, 0)
    timestamps = [start + timedelta(minutes=idx) for idx in range(4)]
    out = tmp_path / "project_perf.png"

    perf_monitor._render_plot(
        out,
        timestamps,
        cpu_pct=[0.0, 55.0, 100.0, 25.0],
        mem_pct=[20.0, 22.0, 23.0, 21.0],
        mem_used_gb=[5.0, 5.5, 5.7, 5.3],
        mem_total_gb=[24.0, 24.0, 24.0, 24.0],
        run_start=start,
    )

    with Image.open(out) as image:
        width, height = image.size

    assert width == pytest.approx(FIGWIDTH_OVERVIEW_PAPER * EXPORT_DPI, abs=2)
    assert height == pytest.approx(2.1 * EXPORT_DPI, abs=2)


@pytest.mark.parametrize("duration_minutes", [9, 34, 90])
def test_project_perf_plot_hides_alternate_time_labels_only(
    duration_minutes: int,
) -> None:
    if perf_monitor.plt is None:
        pytest.skip("matplotlib is not available")

    start = datetime(2026, 1, 1, 12, 0)
    timestamps = [
        start + timedelta(seconds=5 * idx)
        for idx in range(duration_minutes * 12 + 1)
    ]
    fig, axis = perf_monitor.plt.subplots(figsize=perf_monitor.PROJECT_PERF_FIGSIZE)
    try:
        axis.plot(timestamps, range(len(timestamps)))
        axis.grid(True)
        fig.canvas.draw()
        positions_before = list(axis.get_xticks())
        grid_positions_before = [
            tuple(line.get_xdata()) for line in axis.get_xgridlines()
        ]

        perf_monitor._show_every_second_time_label(axis)
        fig.canvas.draw()

        ticks = axis.xaxis.get_major_ticks()
        labels = [tick.label1.get_text() for tick in ticks]
        assert list(axis.get_xticks()) == positions_before
        grid_lines = axis.get_xgridlines()
        assert [tuple(line.get_xdata()) for line in grid_lines] == grid_positions_before
        assert all(line.get_visible() for line in grid_lines)
        assert len(ticks) == len(positions_before)
        assert labels[0]
        assert all(tick.tick1line.get_visible() for tick in ticks)
        assert all(
            label if index % 2 == 0 else not label
            for index, label in enumerate(labels)
        )
        assert len({label for label in labels if label}) > 1
    finally:
        perf_monitor.plt.close(fig)


def test_project_perf_plot_replaces_target_atomically(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    out = tmp_path / "project_perf.png"
    out.write_text("old", encoding="utf-8")
    saved_paths: list[Path] = []

    def _fake_save(_fig, path: Path, **_kwargs) -> None:
        saved_paths.append(Path(path))
        Path(path).write_text("new", encoding="utf-8")

    monkeypatch.setattr(perf_monitor, "save_figure_png", _fake_save)

    perf_monitor._save_perf_plot_atomic(object(), out)

    assert out.read_text(encoding="utf-8") == "new"
    assert len(saved_paths) == 1
    assert saved_paths[0].parent == out.parent
    assert saved_paths[0].name != out.name
    assert not saved_paths[0].exists()
    assert stat.S_IMODE(out.stat().st_mode) == 0o644


def test_project_perf_plot_places_one_row_legend_below_axes_without_x_title(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    if perf_monitor.plt is None:
        pytest.skip("matplotlib is not available")

    start = datetime(2026, 1, 1, 12, 0)
    timestamps = [start + timedelta(minutes=idx) for idx in range(4)]
    captured: dict[str, object] = {}

    def _capture_figure(fig, _out_path: Path) -> None:
        captured["figure"] = fig

    monkeypatch.setattr(perf_monitor, "_save_perf_plot_atomic", _capture_figure)

    perf_monitor._render_plot(
        tmp_path / "project_perf.png",
        timestamps,
        cpu_pct=[10.0, 50.0, 80.0, 30.0],
        mem_pct=[20.0, 25.0, 30.0, 26.0],
        mem_used_gb=[20.0, 25.0, 30.0, 26.0],
        mem_total_gb=[128.0, 128.0, 128.0, 128.0],
        run_start=start,
        disk_fs_used_pct=[40.0, 42.0, 43.0, 45.0],
        disk_project_used_gb=[5.0, 20.0, 50.0, 80.0],
        cpu_temp_c=[70.0, 75.0, 83.0, 78.0],
        cpu_temp_crit_c=[95.0, 95.0, 95.0, 95.0],
    )

    fig = captured["figure"]
    primary_axis = fig.axes[0]
    legend = primary_axis.get_legend()
    assert primary_axis.get_xlabel() == ""
    assert primary_axis.get_ylabel() == "CPU / RAM [%]"
    assert legend is not None
    assert legend._ncols == len(legend.get_texts())
    assert legend.get_bbox_to_anchor()._bbox.y0 < 0
    labels = [text.get_text() for text in legend.get_texts()]
    assert labels == [
        "CPU [%]",
        "RAM [%]",
        "Project size [GB]",
        "CPU temp [°C]",
        "CPU temp crit [°C]",
    ]
    assert "Disk used [%]" not in labels
    summary = " ".join(text.get_text() for text in fig.texts)
    assert "CPU temp p50/p95/max: 76.5/82.2/83.0 °C" in summary
    assert "Temp hours >=85°:0.0/>=90°:0.0/>=95°:0.0" in summary
    assert "Peak RAM: 30.0 / 128.0 GB" in summary
    assert "Project: peak 80.0 GB \N{RIGHTWARDS ARROW} final 80.0 GB" in summary
    fig.canvas.draw()
    legend_bounds = legend.get_window_extent()
    figure_bounds = fig.bbox
    assert legend_bounds.x0 >= figure_bounds.x0
    assert legend_bounds.x1 <= figure_bounds.x1
    assert legend_bounds.y0 >= figure_bounds.y0


@pytest.mark.parametrize(
    ("project_size_gb", "expected_right_margin"),
    [(8.0, 0.83), (285.0, 0.83), (2500.0, None)],
)
def test_project_perf_plot_separates_dynamic_right_axes(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    project_size_gb: float,
    expected_right_margin: float | None,
) -> None:
    if perf_monitor.plt is None:
        pytest.skip("matplotlib is not available")

    start = datetime(2026, 1, 1, 12, 0)
    captured: dict[str, object] = {}
    monkeypatch.setattr(
        perf_monitor,
        "_save_perf_plot_atomic",
        lambda fig, _out_path: captured.setdefault("figure", fig),
    )

    perf_monitor._render_plot(
        tmp_path / "project_perf.png",
        [start, start + timedelta(minutes=3)],
        cpu_pct=[50.0, 90.0],
        mem_pct=[20.0, 30.0],
        mem_used_gb=[25.0, 30.0],
        mem_total_gb=[128.0, 128.0],
        run_start=start,
        disk_project_used_gb=[0.0, project_size_gb],
        cpu_temp_c=[80.0, 90.0],
        cpu_temp_crit_c=[95.0, 95.0],
    )

    fig = captured["figure"]
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    _primary_axis, project_axis, temperature_axis = fig.axes
    project_bbox = project_axis.yaxis.get_tightbbox(renderer)
    temperature_spine_bbox = temperature_axis.spines["right"].get_window_extent(
        renderer
    )
    temperature_bbox = temperature_axis.yaxis.get_tightbbox(renderer)
    gap_px = (
        perf_monitor.PERF_PLOT_RIGHT_AXIS_GAP_POINTS * float(fig.dpi) / 72.0
    )

    assert project_bbox is not None
    assert temperature_bbox is not None
    assert temperature_spine_bbox.x0 >= project_bbox.x1 + gap_px - 0.5
    assert temperature_bbox.x1 <= fig.bbox.x1
    assert tuple(fig.get_size_inches()) == pytest.approx(
        perf_monitor.PROJECT_PERF_FIGSIZE
    )
    if expected_right_margin is not None:
        assert fig.subplotpars.right == pytest.approx(expected_right_margin)
    else:
        assert fig.subplotpars.right < perf_monitor.PERF_PLOT_RIGHT_MARGIN_WITH_TEMPERATURE


def test_performance_monitor_defaults_to_150_second_project_size_scan() -> None:
    config = perf_monitor.PerfMonitorConfig(project_dir=Path("project"))

    assert perf_monitor.DEFAULT_DISK_SCAN_INTERVAL_SEC == 150.0
    assert config.disk_scan_interval_sec == 150.0


def test_project_perf_csv_appends_disk_and_thermal_columns(tmp_path: Path) -> None:
    csv_path = tmp_path / "project_perf_metrics.csv"
    t = datetime(2026, 1, 1, 12, 0)

    perf_monitor._append_csv_row(
        csv_path,
        t,
        cpu_total_pct=12.3456,
        mem_used_pct=45.6789,
        mem_used_gb=10.1234,
        mem_total_gb=64.0,
        disk_fs_used_pct=37.5,
        disk_fs_used_gb=1500.0,
        disk_fs_free_gb=2500.0,
        disk_fs_total_gb=4000.0,
        disk_project_used_gb=123.4567,
        cpu_temp_c=83.246,
        cpu_temp_source="psutil:k10temp:Tctl",
        cpu_temp_crit_c=95.0,
        thermal_sample_ok=True,
    )

    lines = csv_path.read_text(encoding="utf-8").splitlines()

    assert lines[0] == (
        "timestamp,cpu_total_pct,mem_used_pct,mem_used_gb,mem_total_gb,"
        "disk_fs_used_pct,disk_fs_used_gb,disk_fs_free_gb,"
        "disk_fs_total_gb,disk_project_used_gb,"
        "cpu_temp_c,cpu_temp_source,cpu_temp_crit_c,thermal_sample_ok,"
        "process_cpu_percent,process_cpu_equivalents,cpu_pressure_some_avg10,cpu_pressure_some_avg60"
    )
    assert lines[1] == (
        "2026-01-01T12:00:00,12.346,45.679,10.123,64.000,"
        "37.500,1500.000,2500.000,4000.000,123.457,"
        "83.246,psutil:k10temp:Tctl,95.000,true,,,,"
    )


def test_project_perf_csv_handles_missing_thermal_data(tmp_path: Path) -> None:
    csv_path = tmp_path / "project_perf_metrics.csv"
    t = datetime(2026, 1, 1, 12, 0)

    perf_monitor._append_csv_row(
        csv_path,
        t,
        cpu_total_pct=12.0,
        mem_used_pct=45.0,
        mem_used_gb=10.0,
        mem_total_gb=64.0,
        disk_fs_used_pct=37.5,
        disk_fs_used_gb=1500.0,
        disk_fs_free_gb=2500.0,
        disk_fs_total_gb=4000.0,
        disk_project_used_gb=123.0,
    )

    lines = csv_path.read_text(encoding="utf-8").splitlines()

    assert lines[1] == (
        "2026-01-01T12:00:00,12.000,45.000,10.000,64.000,"
        "37.500,1500.000,2500.000,4000.000,123.000,,unavailable,,false,,,,"
    )


def test_project_perf_plot_accepts_raw_disk_telemetry_without_plotting_it(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    if perf_monitor.plt is None:
        pytest.skip("matplotlib is not available")

    start = datetime(2026, 1, 1, 12, 0)
    timestamps = [start + timedelta(minutes=idx) for idx in range(4)]
    captured_labels: list[str] = []

    def _capture_labels(fig, _out_path: Path) -> None:
        for axis in fig.axes:
            captured_labels.extend(line.get_label() for line in axis.get_lines())

    monkeypatch.setattr(perf_monitor, "_save_perf_plot_atomic", _capture_labels)

    perf_monitor._render_plot(
        tmp_path / "project_perf.png",
        timestamps,
        cpu_pct=[10.0, 50.0, 80.0, 30.0],
        mem_pct=[20.0, 25.0, 30.0, 26.0],
        mem_used_gb=[20.0, 25.0, 30.0, 26.0],
        mem_total_gb=[128.0, 128.0, 128.0, 128.0],
        run_start=start,
        disk_fs_used_pct=[40.0, 42.0, 43.0, 45.0],
        disk_fs_free_gb=[2200.0, 2150.0, 2125.0, 2100.0],
        disk_project_used_gb=[5.0, 20.0, 50.0, 80.0],
        cpu_temp_c=[70.0, 75.0, 83.0, 78.0],
        cpu_temp_crit_c=[95.0, 95.0, 95.0, 95.0],
    )

    assert "Disk used [%]" not in captured_labels
    assert "Project size [GB]" in captured_labels


def test_project_perf_plot_omits_disk_free_series(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    if perf_monitor.plt is None:
        pytest.skip("matplotlib is not available")

    start = datetime(2026, 1, 1, 12, 0)
    timestamps = [start + timedelta(minutes=idx) for idx in range(4)]
    captured_labels: list[str] = []

    def _capture_labels(fig, _out_path: Path) -> None:
        for axis in fig.axes:
            captured_labels.extend(line.get_label() for line in axis.get_lines())

    monkeypatch.setattr(perf_monitor, "_save_perf_plot_atomic", _capture_labels)

    perf_monitor._render_plot(
        tmp_path / "project_perf.png",
        timestamps,
        cpu_pct=[10.0, 50.0, 80.0, 30.0],
        mem_pct=[20.0, 25.0, 30.0, 26.0],
        mem_used_gb=[20.0, 25.0, 30.0, 26.0],
        mem_total_gb=[128.0, 128.0, 128.0, 128.0],
        run_start=start,
        disk_fs_used_pct=[40.0, 42.0, 43.0, 45.0],
        disk_fs_free_gb=[2200.0, 2150.0, 2125.0, 2100.0],
        disk_project_used_gb=[5.0, 20.0, 50.0, 80.0],
    )

    assert "Disk free [GB]" not in captured_labels
    assert "Disk used [%]" not in captured_labels
    assert "Project size [GB]" in captured_labels


def test_forced_snapshot_preserves_csv_schema_and_refreshes_exact_project_size(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    project_dir = tmp_path / "project"
    out_dir = project_dir / "results" / "plots" / "perf"
    out_dir.mkdir(parents=True)
    csv_path = out_dir / "project_perf_metrics.csv"
    start = datetime(2026, 1, 1, 12, 0)
    perf_monitor._append_csv_row(
        csv_path,
        start,
        cpu_total_pct=10.0,
        mem_used_pct=20.0,
        mem_used_gb=8.0,
        mem_total_gb=32.0,
        disk_fs_used_pct=40.0,
        disk_fs_used_gb=400.0,
        disk_fs_free_gb=600.0,
        disk_fs_total_gb=1000.0,
        disk_project_used_gb=12.0,
    )
    fake_vm = SimpleNamespace(percent=25.0, used=9 * 1024**3, total=32 * 1024**3)
    monkeypatch.setattr(
        perf_monitor,
        "psutil",
        SimpleNamespace(
            virtual_memory=lambda: fake_vm,
            cpu_percent=lambda interval=None: 30.0,
        ),
    )
    monkeypatch.setattr(
        perf_monitor,
        "_filesystem_disk_usage_gb",
        lambda _path: (45.0, 450.0, 550.0, 1000.0),
    )
    monkeypatch.setattr(perf_monitor, "_directory_size_gb", lambda _path: 3.25)
    monkeypatch.setattr(
        perf_monitor,
        "_sample_cpu_temperature_c",
        lambda: perf_monitor.CpuThermalSample(70.0, "psutil:k10temp:Tctl", 95.0),
    )
    rendered: dict[str, object] = {}

    def _capture_render(_path: Path, _timestamps, _cpu, _mem, _used, _total, _start, **kwargs) -> None:
        rendered.update(kwargs)

    monkeypatch.setattr(perf_monitor, "_render_plot", _capture_render)

    captured = perf_monitor.capture_perf_snapshot(
        perf_monitor.PerfMonitorConfig(project_dir=project_dir, run_start=start),
        out_dir,
    )

    lines = csv_path.read_text(encoding="utf-8").splitlines()
    assert captured is True
    assert len(lines) == 3
    assert lines[0].split(",") == [
        "timestamp",
        "cpu_total_pct",
        "mem_used_pct",
        "mem_used_gb",
        "mem_total_gb",
        "disk_fs_used_pct",
        "disk_fs_used_gb",
        "disk_fs_free_gb",
        "disk_fs_total_gb",
        "disk_project_used_gb",
        "cpu_temp_c",
        "cpu_temp_source",
        "cpu_temp_crit_c",
        "thermal_sample_ok",
        *perf_monitor.CPU_FIELDS,
    ]
    assert lines[-1].split(",")[5:10] == ["45.000", "450.000", "550.000", "1000.000", "3.250"]
    assert rendered["disk_fs_used_pct"] == [40.0, 45.0]
    assert rendered["disk_project_used_gb"] == [12.0, 3.25]


def test_monitor_handle_stops_thread_before_forced_snapshot(monkeypatch: pytest.MonkeyPatch) -> None:
    calls: list[str] = []

    class FakeEvent:
        def set(self) -> None:
            calls.append("stop")

    class FakeThread:
        def join(self) -> None:
            calls.append("join")

    monkeypatch.setattr(
        perf_monitor,
        "capture_perf_snapshot",
        lambda _config, _out_dir: calls.append("capture") or True,
    )
    handle = perf_monitor.PerfMonitorHandle(
        perf_monitor.PerfMonitorConfig(project_dir=Path("project")),
        Path("perf"),
        FakeEvent(),  # type: ignore[arg-type]
        FakeThread(),  # type: ignore[arg-type]
    )

    handle.stop_and_join()
    handle.capture_now()

    assert calls == ["stop", "join", "capture"]


def test_cpu_temperature_prefers_psutil_k10temp_tctl(monkeypatch: pytest.MonkeyPatch) -> None:
    fake_psutil = SimpleNamespace(
        sensors_temperatures=lambda fahrenheit=False: {
            "nvme": [SimpleNamespace(label="Composite", current=42.0, high=80.0, critical=85.0)],
            "k10temp": [SimpleNamespace(label="Tctl", current=83.25, high=90.0, critical=95.0)],
        }
    )
    monkeypatch.setattr(perf_monitor, "psutil", fake_psutil)

    sample = perf_monitor._sample_cpu_temperature_c()

    assert sample.temp_c == pytest.approx(83.25)
    assert sample.source == "psutil:k10temp:Tctl"
    assert sample.crit_c == pytest.approx(95.0)


def test_cpu_temperature_falls_back_to_sysfs(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    fake_psutil = SimpleNamespace(sensors_temperatures=lambda fahrenheit=False: {})
    monkeypatch.setattr(perf_monitor, "psutil", fake_psutil)
    hwmon = tmp_path / "hwmon0"
    hwmon.mkdir()
    (hwmon / "name").write_text("k10temp\n", encoding="utf-8")
    (hwmon / "temp1_label").write_text("Tctl\n", encoding="utf-8")
    (hwmon / "temp1_input").write_text("83250\n", encoding="utf-8")
    (hwmon / "temp1_crit").write_text("95000\n", encoding="utf-8")

    sample = perf_monitor._sample_cpu_temperature_c(sysfs_root=tmp_path)

    assert sample.temp_c == pytest.approx(83.25)
    assert sample.source == "sysfs:k10temp:Tctl"
    assert sample.crit_c == pytest.approx(95.0)


def test_cpu_temperature_missing_sensors_are_non_fatal(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    fake_psutil = SimpleNamespace(sensors_temperatures=lambda fahrenheit=False: {})
    monkeypatch.setattr(perf_monitor, "psutil", fake_psutil)

    sample = perf_monitor._sample_cpu_temperature_c(sysfs_root=tmp_path / "missing")

    assert sample == perf_monitor.CpuThermalSample(temp_c=None, source="unavailable")


def test_project_size_scan_is_throttled(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    out_dir = tmp_path / "perf"
    out_dir.mkdir()
    scans: list[Path] = []

    class StopAfterThreeSamples:
        def __init__(self) -> None:
            self.waits = 0

        def is_set(self) -> bool:
            return self.waits >= 3

        def wait(self, _interval: float) -> None:
            self.waits += 1

    fake_vm = SimpleNamespace(percent=25.0, used=8 * 1024**3, total=32 * 1024**3)
    fake_psutil = SimpleNamespace(
        virtual_memory=lambda: fake_vm,
        cpu_percent=lambda interval=None: 50.0,
    )
    monkeypatch.setattr(perf_monitor, "psutil", fake_psutil)
    monkeypatch.setattr(perf_monitor, "plt", None)
    monkeypatch.setattr(perf_monitor, "_filesystem_disk_usage_gb", lambda _path: (40.0, 400.0, 600.0, 1000.0))
    monkeypatch.setattr(
        perf_monitor,
        "_sample_cpu_temperature_c",
        lambda: perf_monitor.CpuThermalSample(temp_c=None, source="unavailable"),
    )

    def _fake_directory_size(path: Path) -> float:
        scans.append(path)
        return 12.0

    monkeypatch.setattr(perf_monitor, "_directory_size_gb", _fake_directory_size)

    perf_monitor._monitor_loop(
        perf_monitor.PerfMonitorConfig(
            project_dir=tmp_path,
            sample_interval_sec=0.0,
            plot_interval_sec=9999.0,
            disk_scan_interval_sec=9999.0,
            run_start=datetime(2026, 1, 1, 12, 0),
        ),
        out_dir,
        StopAfterThreeSamples(),
    )

    rows = (out_dir / "project_perf_metrics.csv").read_text(encoding="utf-8").splitlines()
    header = rows[0].split(",")
    data_rows = [dict(zip(header, row.split(","))) for row in rows[1:]]

    assert len(rows) == 4
    assert scans == [tmp_path]
    assert [row["disk_project_used_gb"] for row in data_rows] == ["12.000", "12.000", "12.000"]
    assert [row["thermal_sample_ok"] for row in data_rows] == ["false", "false", "false"]


def test_monitor_uses_storage_ledger_without_recurring_tree_scans(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    out_dir = tmp_path / "results" / "plots" / "perf"
    out_dir.mkdir(parents=True)
    ledger = tmp_path / "results" / "storage" / "storage_reservation.json"
    ledger.parent.mkdir(parents=True)

    def write_ledger(materialized: int, removed: int, phase: str) -> None:
        ledger.write_text(
            json.dumps(
                {
                    "materialized_bytes_total": materialized,
                    "removed_bytes_total": removed,
                    "project_size_baseline_bytes": 10 * 1024**3,
                    "project_size_baseline_materialized_bytes": 100,
                    "project_size_baseline_removed_bytes": 20,
                    "phase": phase,
                }
            ),
            encoding="utf-8",
        )

    write_ledger(100, 20, "preflight")
    scans: list[Path] = []
    monkeypatch.setattr(
        perf_monitor,
        "_directory_size_gb",
        lambda path: scans.append(path) or 10.0,
    )
    monkeypatch.setattr(
        perf_monitor,
        "_filesystem_disk_usage_gb",
        lambda _path: (40.0, 400.0, 600.0, 1000.0),
    )
    monkeypatch.setattr(
        perf_monitor,
        "_sample_cpu_temperature_c",
        lambda: perf_monitor.CpuThermalSample(None, "unavailable"),
    )
    monkeypatch.setattr(
        perf_monitor,
        "psutil",
        SimpleNamespace(
            virtual_memory=lambda: SimpleNamespace(percent=25.0, used=8, total=32),
            cpu_percent=lambda interval=None: 50.0,
        ),
    )
    monkeypatch.setattr(perf_monitor, "plt", None)

    class StopAfterThreeSamples:
        def __init__(self) -> None:
            self.waits = 0

        def is_set(self) -> bool:
            return self.waits >= 3

        def wait(self, _interval: float) -> None:
            self.waits += 1
            if self.waits == 1:
                write_ledger(100 + 1024**3, 20, "running")
            elif self.waits == 2:
                write_ledger(
                    100 + 1024**3,
                    20 + 512 * 1024**2,
                    "cleanup",
                )

    perf_monitor._monitor_loop(
        perf_monitor.PerfMonitorConfig(
            project_dir=tmp_path,
            storage_ledger_path=ledger,
            sample_interval_sec=0.0,
        ),
        out_dir,
        StopAfterThreeSamples(),
    )

    rows = (out_dir / "project_perf_metrics.csv").read_text(encoding="utf-8").splitlines()
    header = rows[0].split(",")
    data_rows = [dict(zip(header, row.split(","))) for row in rows[1:]]
    assert scans == []
    assert [row["disk_project_used_gb"] for row in data_rows] == [
        "10.000",
        "11.000",
        "10.500",
    ]
    phases = (out_dir / "project_perf_phases.csv").read_text(encoding="utf-8")
    assert "preflight" in phases
    assert "running" in phases
    assert "cleanup" in phases


@pytest.mark.parametrize("old_extra_count", [0, 3])
def test_cpu_columns_migrate_legacy_csv(tmp_path, old_extra_count):
    import csv
    from datetime import datetime

    from openamundsen_da.util.perf_monitor import CPU_FIELDS, _append_csv_row, _read_metrics

    output = tmp_path / "project_perf_metrics.csv"
    timestamp = datetime(2026, 12, 10)
    _append_csv_row(output, timestamp, 40, 50, 5, 10, extra_cpu=(None, None, 0.1, None))
    # Recreate an existing file from before the optional CPU fields.
    rows = list(csv.reader(output.read_text().splitlines()))
    output.write_text("\n".join(",".join(row[:-(len(CPU_FIELDS) - old_extra_count)]) for row in rows) + "\n")

    _append_csv_row(output, timestamp, 42, 52, 5.2, 10, extra_cpu=(85.0, 3.4, None, None))
    _append_csv_row(output, timestamp, 42, 52, 5.2, 10, extra_cpu=(None, 3.4, 0.2, 0.4))

    old, new, resumed = _read_metrics(output)
    assert old["cpu_total_pct"] == "40.000"
    assert [old[field] for field in CPU_FIELDS] == ["", "", "0.100" if old_extra_count else "", ""]
    assert [new[field] for field in CPU_FIELDS] == ["85.000", "3.400", "", ""]
    assert [resumed[field] for field in CPU_FIELDS] == ["", "3.400", "0.200", "0.400"]


def test_cpu_pressure_reads_cgroup_and_handles_absence(tmp_path):
    from openamundsen_da.util.perf_cpu import cpu_pressure_some

    assert cpu_pressure_some(tmp_path) == (None, None)
    (tmp_path / "cpu.pressure").write_text("some avg10=0.25 avg60=0.1 avg300=0.0 total=300\n")
    assert cpu_pressure_some(tmp_path) == (0.25, 0.1)


def test_selected_cpu_plot_omits_unavailable_pressure_and_keeps_history(tmp_path, monkeypatch):
    if perf_monitor.plt is None:
        pytest.skip("matplotlib is not available")

    start = datetime(2026, 12, 10)
    hours = [start + timedelta(hours=index) for index in range(3)]
    figures = []
    monkeypatch.setattr(perf_monitor, "_save_perf_plot_atomic", lambda figure, _: figures.append(figure))
    perf_monitor._render_plot(
        tmp_path / "plot.png", hours, [40] * 3, [20] * 3, [4] * 3, [20] * 3, start,
        disk_project_used_gb=[1, 2, 3],
        metrics=("model-cpu", "cpu-wait", "ram", "project-size"),
        cpu_columns={"process_cpu_percent": [None, 80, 90], "cpu_pressure_some_avg10": [2.0] * 3, "cpu_pressure_some_avg60": [None] * 3},
    )
    figure = figures[0]
    legend = figure.axes[0].get_legend()
    labels = [text.get_text() for text in legend.get_texts()]
    assert labels == ["Process CPU [%]", "System RAM [%]", "Project size [GB]"]
    assert figure.axes[0].lines[0].get_ydata().tolist() == [None, 80, 90]
    assert "Process CPU utilization" in [text.get_text() for text in figure.texts]
    from matplotlib.dates import date2num

    assert figure.axes[0].get_xlim() == pytest.approx((date2num(hours[0]), date2num(hours[-1])))
    figure.canvas.draw()
    assert figure.bbox.contains(legend.get_window_extent().x1, legend.get_window_extent().y0)
    for text in figure.texts:
        if text.get_position()[1] < figure.axes[0].get_position().y0:
            bounds = text.get_window_extent()
            assert figure.bbox.contains(bounds.x0, bounds.y0)
            assert bounds.x1 <= 0.98 * figure.bbox.width
