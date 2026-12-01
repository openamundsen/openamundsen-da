from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
import rasterio
from rasterio.transform import from_origin
from ruamel.yaml import YAML

from openamundsen_da.core.terrain_forcing import write_unit_forcing
from openamundsen_da.methods.pf.terrain_analysis import analyze_terrain_event
from openamundsen_da.methods.viz.fraction_series import load_weighted_member_envelope
from openamundsen_da.methods.viz.maps.panel_renderers import _posterior_weighted_wet_fraction_array
from openamundsen_da.methods.viz.plots.assimilation.ess_timeline import load_setup_ess_series
from openamundsen_da.methods.viz.plots.assimilation.weights import plot_setup_weights_overview
from openamundsen_da.methods.viz.plots.forcing_ensemble import cli_main as plot_forcing
from openamundsen_da.terrain_units import terrain_unit_paths
from openamundsen_da.util.fraction_envelope import aggregate_fraction_envelope


def _raster(path: Path, values: list[int], nodata: int) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    data = np.array([values], dtype=np.uint8)
    with rasterio.open(
        path, "w", driver="GTiff", count=1, width=len(values), height=1,
        dtype=data.dtype, crs="EPSG:25832", transform=from_origin(0, 100, 100, 100), nodata=nodata,
    ) as stream:
        stream.write(data, 1)


@pytest.fixture
def project(tmp_path):
    project = tmp_path / "projects/demo"
    project.mkdir(parents=True)
    _raster(tmp_path / "grids/dem_demo_100.tif", [40, 50], 255)
    _raster(terrain_unit_paths(project)[0], [1, 2], 0)
    YAML().dump({
        "domain": "demo", "resolution": 100, "crs": "EPSG:25832",
        "output_data": {"timeseries": {"add_default_points": False, "points": [
            {"name": "a", "x": 50, "y": 50}, {"name": "b", "x": 150, "y": 50},
        ]}},
    }, tmp_path / "demo.yml")
    dates = ["2024-01-01", "2024-01-02"]
    YAML().dump({"data_assimilation": {"spatial_mode": "semi_distributed", "assimilation_events": [
        {"date": dates[0], "variable": "station_hs", "product": "STATION"},
    ]}}, project / "demo.yml")
    members = ["member_001", "member_002"]
    for index, date in enumerate(dates):
        step = project / "steps" / f"step_{index:02}"
        step.mkdir(parents=True)
        YAML().dump({"start_date": date, "end_date": date}, step / f"{step.name}.yml")
        for i, member in enumerate(members):
            directory = step / "ensembles/prior" / member
            results = directory / "results"
            results.mkdir(parents=True)
            data = pd.DataFrame({"time": [date], "snow_depth": [float(i)], "swe": [80.0 * i]})
            for name in ("a", "b"):
                data.to_csv(results / f"point_{name}.csv", index=False)
            write_unit_forcing(directory, {1: (1, 1, 0, 1), 2: (0, 1.1 + i, 0, 1)})
            _raster(results / "wet_snow" / f"wet_snow_mask_{date}T0000.tif", [i, i], 255)
    evidence = pd.DataFrame({
        "unit_id": [1, 1, 2, 2], "member_id": members * 2, "accepted": True, "reason": "accepted",
        "log_likelihood": np.log([.8, .2, .3, .7]),
    })
    analyze_terrain_event(
        step_dir=project / "steps/step_00", previous_step_dir=None, unit_ids=[1, 2], member_ids=members,
        evidence=evidence, event_key="2024-01-01:station_hs", seed=1, ess_threshold=1,
    )
    return project


def test_station_envelopes_use_incoming_weights_at_point_unit(project):
    for point, expected in (("a", .2), ("b", .7)):
        series = load_weighted_member_envelope(project, f"point_{point}.csv", "snow_depth")
        np.testing.assert_allclose(series.value_mean, [.5, expected])
        assert set(series.weighting) == {"terrain_unit_prior"}
    assert aggregate_fraction_envelope(
        setup_dir=project, filename="point_scf_roi.csv", value_col="scf", output_name="roi.csv",
    ) is None
    assert not (project / "roi.csv").exists()


def test_wet_posterior_map_weights_same_member_differently_at_adjacent_cells(project):
    data = _posterior_weighted_wet_fraction_array(
        context=SimpleNamespace(project_dir=project, roi_mask=np.ones((1, 2), dtype=bool)),
        date=pd.Timestamp("2024-01-01"), derived_cache=None, allow_retained=False,
    )
    np.testing.assert_allclose(data, [[.2, .7]])


def test_unit_diagnostic_plots_and_local_ess(project):
    ess = load_setup_ess_series(project)
    assert ess.unit_id.tolist() == [1, 2]
    np.testing.assert_allclose(ess.ess, [1 / (.8**2 + .2**2), 1 / (.3**2 + .7**2)])
    assert plot_setup_weights_overview(project).is_file()
    step = project / "steps/step_00"
    assert plot_forcing(["--step-dir", str(step), "--ensemble", "prior"], configure_logger=False) == 0
    assert (step / "plots/forcing/terrain_forcing_prior.png").is_file()


def test_project_plot_runner_renders_configured_station_and_ess_panels(project):
    from openamundsen_da.methods.viz.plots.runner import render_project_plots

    YAML().dump({"panels": [
        {"panel": "roi-sd"}, {"panel": "station-sd", "station_id": "a"}, {"panel": "ess"},
    ]}, project / "plots.yml")
    rendered = render_project_plots(project_dir=project, plot_workers=1)
    assert {"fraction_overlay", "setup_ess_timeline", "setup_weights_overview"}.issubset(rendered)
    assert (project / "results/plots/results/result_overview.png").is_file()
    assert (project / "results/plots/points/setup_results_point_a_snow_depth_demo.png").is_file()


@pytest.mark.parametrize("output_dir", ["results/benchmark", "results/local_scores"])
def test_neutral_benchmark_removes_only_score_panels_and_ignores_stale_score_image(project, monkeypatch, output_dir):
    from openamundsen_da.methods.viz.plots import result_overview
    from openamundsen_da.methods.viz.reports.project_collection_pdf import collect_project_pdf_items

    # All terrain units rejected the scheduled optical scene.
    date = "2024-01-01"
    YAML().dump({"data_assimilation": {"spatial_mode": "semi_distributed", "benchmark": {"output_dir": output_dir},
                                      "assimilation_events": [
        {"date": date, "variable": "scf", "product": "OPTICAL"},
    ]}}, project / "demo.yml")
    analyze_terrain_event(
        step_dir=project / "steps/step_00", previous_step_dir=None, unit_ids=[1, 2],
        member_ids=["member_001", "member_002"], event_key=f"{date}:scf", seed=1, ess_threshold=1,
        evidence=pd.DataFrame({
            "member_id": ["member_001", "member_002"] * 2, "unit_id": [1, 1, 2, 2],
            "accepted": False, "reason": "no_valid_observed_area", "log_likelihood": np.nan,
        }), overwrite=True,
    )
    benchmark = project / output_dir
    table = benchmark / "scores/event_scores.csv"
    table.parent.mkdir(parents=True)
    table.write_text("score_set,variable,representation,crpss,ner\n")
    stale = project / "results/plots/assim/scores/performance_scores.png"
    stale.parent.mkdir(parents=True)
    stale.write_bytes(b"old performance score plot")
    args = ["--project-dir", str(project)]
    plots = project / "plots.yml"
    YAML().dump({"panels": [{"panel": "ess"}, {"panel": "scores-crpss"}]}, plots)

    # Header-only tables alone do not excuse missing benchmark results.
    assert result_overview.cli_main(args, configure_logger=False) == 1
    (benchmark / "manifest.json").write_text('{"status":"no_accepted_observations"}')
    calls = []
    with monkeypatch.context() as patch:
        patch.setattr(result_overview, "plot_result_overview", lambda **kw: calls.append(kw))
        assert result_overview.cli_main(args, configure_logger=False) == 0
    assert [spec.panel for spec in calls[0]["panel_specs"]] == ["ess"]
    assert calls[0]["score_points"] is None
    assert collect_project_pdf_items(project).performance_scores_item is None

    # A previous score-only overview must be replaced with this run's explanation.
    output = project / "results/plots/results/result_overview.png"
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_bytes(b"old score overview")
    YAML().dump({"panels": [{"panel": "scores-ner"}]}, plots)
    assert result_overview.cli_main(args, configure_logger=False) == 0
    assert output.read_bytes().startswith(b"\x89PNG")

    table.write_text(table.read_text() + "analysis,scf,prior,0.2,0.2\n")
    assert result_overview.cli_main(args, configure_logger=False) == 1
