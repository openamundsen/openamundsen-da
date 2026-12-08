from __future__ import annotations

from datetime import datetime
from pathlib import Path

import matplotlib.colors as mcolors
import numpy as np
import pandas as pd
import pytest

import openamundsen_da.methods.viz.plots.project_ensemble as plot_mod
from openamundsen_da.methods.pf.weights import initialize_prior_weights
from openamundsen_da.methods.viz.plots.theme import COLOR_DA_OBS, LS_STATION_OBS, da_variable_style
from openamundsen_da.methods.viz.plots.project_ensemble import plot_setup_results
from openamundsen_da.util.forcing_output import write_project_ensemble_forcing
from openamundsen_da.util.point_output import write_project_ensemble_points


def test_point_file_matches_result_variable_keeps_matching_roi_aggregates() -> None:
    assert plot_mod._point_file_matches_result_variable("point_swe_roi.csv", "swe")
    assert plot_mod._point_file_matches_result_variable("point_snow_depth_roi.csv", "snow_depth")
    assert plot_mod._point_file_matches_result_variable("point_12345.csv", "snow_depth")


def test_point_file_matches_result_variable_skips_unrelated_roi_aggregates() -> None:
    assert not plot_mod._point_file_matches_result_variable("point_scf_roi.csv", "snow_depth")
    assert not plot_mod._point_file_matches_result_variable("point_wet_snow_roi.csv", "swe")
    assert not plot_mod._point_file_matches_result_variable("point_wet_snow_line_roi.csv", "swe")
    assert not plot_mod._point_file_matches_result_variable("point_swe_roi.csv", "snow_depth")


def _write_text(path: Path, content: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(content, encoding="utf-8")


def _write_csv(path: Path, rows: list[dict[str, object]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(path, index=False)


def _build_project(tmp_path: Path, *, include_open_loop: bool = True) -> Path:
    project_dir = tmp_path / "projects" / "project_2022_2023"
    step_dir = project_dir / "steps" / "step_00_init"
    project_lines = [
        "start_date: '2022-11-01'",
        "end_date: '2023-06-30'",
    ]
    project_lines.extend(
        [
            "data_assimilation:",
            "  assimilation_events:",
            "    - date: '2022-11-22'",
            "      variable: station_hs",
        ]
    )
    _write_text(
        project_dir / "project_2022_2023.yml",
        "\n".join(project_lines) + "\n",
    )
    _write_text(
        step_dir / "step_00_init.yml",
        "\n".join(
            [
                "start_date: '2022-11-01'",
                "end_date: '2022-12-01'",
            ]
        )
        + "\n",
    )
    if include_open_loop:
        _write_csv(
            step_dir / "ensembles" / "prior" / "open_loop" / "results" / "point_latschbloder.csv",
            [
                {"time": "2022-11-01", "swe": 10.0},
                {"time": "2022-11-02", "swe": 12.0},
            ],
        )
    _write_csv(
        step_dir / "ensembles" / "prior" / "member_001" / "results" / "point_latschbloder.csv",
        [
            {"time": "2022-11-01", "swe": 8.0},
            {"time": "2022-11-02", "swe": 9.0},
        ],
    )
    _write_csv(
        step_dir / "ensembles" / "prior" / "member_002" / "results" / "point_latschbloder.csv",
        [
            {"time": "2022-11-01", "swe": 14.0},
            {"time": "2022-11-02", "swe": 15.0},
        ],
    )
    return project_dir


def test_setup_forcing_plot_compact_fallback_matches_raw_series(
    tmp_path: Path,
    monkeypatch,
) -> None:
    project = tmp_path / "projects" / "demo"
    project.mkdir(parents=True)
    _write_text(
        project / "demo.yml",
        "start_date: 2023-01-01\n"
        "end_date: 2023-01-03\n"
        "data_assimilation:\n"
        "  assimilation_events:\n"
        "    - {date: 2023-01-02, variable: station_hs, product: test}\n",
    )
    for step_name, rows in (
        (
            "step_00",
            "date,temp,precip\n2023-01-01,270,1\n2023-01-02,280,10\n",
        ),
        (
            "step_01",
            "date,temp,precip\n2023-01-02,284,14\n2023-01-03,273,3\n",
        ),
    ):
        step = project / "steps" / step_name
        _write_text(
            step / f"{step_name}.yml",
            "start_date: 2023-01-01\nend_date: 2023-01-03\n",
        )
        for member in ("open_loop", "member_001"):
            meteo = step / "ensembles" / "prior" / member / "meteo"
            _write_text(meteo / "stations.csv", "id,name,x,y,alt\na,A,0,0,0\n")
            _write_text(meteo / "a.csv", rows)
    write_project_ensemble_forcing(project)
    captures: list[list[list[float]]] = []

    def capture_figure(fig, _path, **_kwargs):
        captures.append(
            [
                [float(value) for value in line.get_ydata()]
                for axis in fig.axes
                for line in axis.lines
            ]
        )

    monkeypatch.setattr(plot_mod, "save_figure_png", capture_figure)
    plot_mod.plot_setup_forcing(setup_dir=project, configure_logger=False)
    for path in project.glob("steps/step_*/ensembles/*/*/meteo/a.csv"):
        path.unlink()
    plot_mod.plot_setup_forcing(setup_dir=project, configure_logger=False)

    assert len(captures) == 2
    assert len(captures[0]) == len(captures[1])
    for raw, compact in zip(captures[0], captures[1]):
        np.testing.assert_array_equal(raw, compact)


@pytest.mark.parametrize("mode", ["members", "band"])
def test_reference_station_plot_matches_after_compact_cleanup(tmp_path: Path, monkeypatch, mode: str) -> None:
    project = _build_project(tmp_path)
    step = project / "steps/step_00_init"
    prior = step / "ensembles/prior"
    (project / f"{project.name}.yml").write_text("data_assimilation: {method: ensemble_open_loop}\n")
    station_table = "id,name,x,y,alt\nlatschbloder,Latschbloder,0,0,2300\n"
    _write_text(tmp_path / "meteo/stations.csv", station_table)
    members = ["member_001", "member_002"]
    initialize_prior_weights(step, members)
    times = pd.date_range("2022-11-01", periods=6, freq="12h")
    for member, offset in zip(["open_loop", *members], [0, 4, 10], strict=True):
        _write_text(prior / member / "meteo/stations.csv", station_table)
        _write_csv(prior / member / "results/point_latschbloder.csv", [
            {"time": str(time), "swe": value + offset}
            for time, value in zip(times, [2, 8, 7, 13, 16, 24], strict=True)
        ])
    write_project_ensemble_points(project)
    captures = []

    def capture(fig, _path, **_kwargs):
        ax = fig.axes[0]
        captures.append((
            ax.get_title(loc="left"),
            [(list(pd.to_datetime(line.get_xdata())), list(line.get_ydata())) for line in ax.lines],
            [polygon.vertices.tolist() for band in ax.collections for polygon in band.get_paths()],
        ))

    monkeypatch.setattr(plot_mod, "save_figure_png", capture)
    options = dict(
        setup_dir=project, var_col="swe", mode=mode, resample="D", resample_agg="mean", rolling=2,
        start_date=datetime(2022, 11, 2), end_date=datetime(2022, 11, 3), configure_logger=False,
    )
    plot_setup_results(**options)
    for path in prior.glob("*/*/*.csv"):
        path.unlink()
    plot_setup_results(**options)

    raw, compact = captures
    assert compact == raw
    title, lines, bands = compact
    assert "Latschbloder (2300 m)" in title
    dates = [pd.Timestamp("2022-11-02"), pd.Timestamp("2022-11-03")]
    expected_members = [[11.5, 19.0], [17.5, 25.0]] if mode == "members" else [[14.5, 22.0]]
    assert lines == [(dates, values) for values in [*expected_members, [7.5, 15.0]]]
    assert bool(bands) == (mode == "band")


def test_plot_setup_results_members_mode_draws_members_without_band(tmp_path: Path) -> None:
    import matplotlib.pyplot as plt

    project_dir = _build_project(tmp_path)
    original_close = plt.close
    plt.close = lambda fig=None: None
    try:
        out_dir = plot_setup_results(
            setup_dir=project_dir,
            var_col="swe",
            mode="members",
            configure_logger=False,
        )
        assert out_dir == project_dir / "results" / "plots" / "points"
        assert not (project_dir / "plots").exists()
        assert (out_dir / "setup_results_point_latschbloder_swe_2022_2023.png").is_file()
        fig = plt.gcf()
        ax = fig.axes[0]
        assert len(ax.collections) == 0
        assert len(ax.lines) == 4
        legend_labels = [text.get_text() for text in fig.legends[0].get_texts()]
        assert legend_labels == ["open loop", "data assimilation event"]
        assert ax.get_title(loc="left").endswith("openAMUNDSEN ensemble and open loop")
    finally:
        plt.close = original_close
        original_close("all")


def test_plot_setup_results_band_mode_uses_configured_band(tmp_path: Path) -> None:
    import matplotlib.pyplot as plt

    project_dir = _build_project(tmp_path)
    original_close = plt.close
    plt.close = lambda fig=None: None
    try:
        plot_setup_results(
            setup_dir=project_dir,
            var_col="swe",
            mode="band",
            band_low=0.25,
            band_high=0.75,
            configure_logger=False,
        )
        fig = plt.gcf()
        ax = fig.axes[0]
        assert len(ax.collections) == 1
        assert len(ax.lines) == 3
        legend_labels = [text.get_text() for text in fig.legends[0].get_texts()]
        assert legend_labels == ["open loop", "ensemble (with mean)", "data assimilation event"]
    finally:
        plt.close = original_close
        original_close("all")


def test_open_loop_ensemble_labels_its_control_and_has_no_update_marker(tmp_path, monkeypatch):
    import matplotlib.pyplot as plt

    project = _build_project(tmp_path)
    (project / f"{project.name}.yml").write_text(
        "start_date: '2022-11-01'\nend_date: '2022-12-01'\ndata_assimilation: {method: ensemble_open_loop}\n"
    )
    with monkeypatch.context() as patch:
        patch.setattr(plt, "close", lambda *args: None)
        plot_setup_results(setup_dir=project, var_col="swe", mode="band", configure_logger=False)
        fig = plt.gcf()
        assert "open-loop ensemble" in fig.axes[0].get_title(loc="left")
        assert [text.get_text() for text in fig.legends[0].get_texts()] == [
            "deterministic control", "open-loop ensemble (with mean)",
        ]
    plt.close(fig)


def test_plot_setup_results_legend_omits_open_loop_when_not_drawn(tmp_path: Path) -> None:
    import matplotlib.pyplot as plt

    project_dir = _build_project(tmp_path, include_open_loop=False)
    original_close = plt.close
    plt.close = lambda fig=None: None
    try:
        plot_setup_results(
            setup_dir=project_dir,
            var_col="swe",
            mode="members",
            configure_logger=False,
        )
        legend_labels = [text.get_text() for text in plt.gcf().legends[0].get_texts()]
        assert legend_labels == ["data assimilation event"]
    finally:
        plt.close = original_close
        original_close("all")


def test_plot_setup_results_legend_omits_da_event_when_not_drawn(tmp_path: Path) -> None:
    import matplotlib.pyplot as plt

    fig = plt.figure()
    try:
        plot_mod._build_station_result_legend(
            fig,
            show_open_loop=True,
            show_station_observation=False,
            mean_color="#111111",
            band_color="#999999",
            show_ensemble_summary=False,
            show_da_event=False,
        )
        legend_labels = [text.get_text() for text in fig.legends[0].get_texts()]
        assert legend_labels == ["open loop"]
    finally:
        plt.close(fig)


def test_station_result_colors_use_shared_da_palette() -> None:
    assert plot_mod._station_model_color("hs") == da_variable_style("station_hs")["line"]
    assert plot_mod._station_model_color("snow_depth") == da_variable_style("station_hs")["line"]
    assert plot_mod._station_model_color("swe") == da_variable_style("station_swe")["line"]


def test_station_result_observations_use_shared_accessible_style(tmp_path: Path) -> None:
    import matplotlib.pyplot as plt

    project_dir = _build_project(tmp_path)
    _write_csv(
        tmp_path / "obs" / "stations" / "latschbloder.csv",
        [
            {"time": "2022-11-01", "swe": 9.0},
            {"time": "2022-11-02", "swe": 11.0},
        ],
    )
    original_close = plt.close
    plt.close = lambda fig=None: None
    try:
        plot_setup_results(
            setup_dir=project_dir,
            var_col="swe",
            mode="band",
            configure_logger=False,
        )
        fig = plt.gcf()
        ax = fig.axes[0]
        observation_lines = [line for line in ax.lines if line.get_color() == COLOR_DA_OBS]
        assert any(line.get_linestyle() == LS_STATION_OBS for line in observation_lines)
        station_legend_line = next(
            line for line, text in zip(fig.legends[0].get_lines(), fig.legends[0].get_texts())
            if text.get_text() == "station observation"
        )
        assert station_legend_line.get_color() == COLOR_DA_OBS
        assert station_legend_line.get_linestyle() == LS_STATION_OBS
        assert ax.get_title(loc="left").endswith("openAMUNDSEN ensemble and station observation")
    finally:
        plt.close = original_close
        original_close("all")


def test_station_result_band_uses_shared_fill_color(tmp_path: Path) -> None:
    import matplotlib.pyplot as plt

    project_dir = _build_project(tmp_path)
    original_close = plt.close
    plt.close = lambda fig=None: None
    try:
        plot_setup_results(
            setup_dir=project_dir,
            var_col="swe",
            mode="band",
            band_low=0.25,
            band_high=0.75,
            configure_logger=False,
        )
        fig = plt.gcf()
        ax = fig.axes[0]
        band = ax.collections[0]
        legend = fig.legends[0]
        legend_patches = list(legend.get_patches())
        assert len(legend_patches) == 1
        ensemble_patch = legend_patches[0]
        expected_fill = mcolors.to_rgb(da_variable_style("station_swe")["fill"])

        expected_line = da_variable_style("station_swe")["line"]

        assert band.get_facecolor()[0][:3] == pytest.approx(expected_fill, abs=1e-6)
        assert ensemble_patch.get_facecolor()[:3] == pytest.approx(expected_fill, abs=1e-6)
        assert any(line.get_color() == expected_line for line in ax.lines)
    finally:
        plt.close = original_close
        original_close("all")


def test_standalone_result_da_dates_prefer_configured_events_over_step_boundaries() -> None:
    steps = [
        plot_mod.StepInfo(Path("step_00_init"), datetime(2022, 10, 1), datetime(2022, 11, 22, 21)),
        plot_mod.StepInfo(Path("step_01_event"), datetime(2022, 11, 23), datetime(2022, 12, 22, 21)),
        plot_mod.StepInfo(Path("step_02_final"), datetime(2022, 12, 23), datetime(2023, 1, 31, 0)),
    ]
    configured_events = [datetime(2022, 11, 22), datetime(2022, 12, 22)]

    assert plot_mod._standalone_assimilation_dates(steps, configured_events) == configured_events
