import json
from datetime import UTC, datetime
from types import SimpleNamespace

import geopandas as gpd
import numpy as np
import pandas as pd
import pytest
import rasterio
import xarray as xr
import yaml
from pyproj import CRS
from rasterio.transform import from_origin
from shapely.geometry import box

from openamundsen_da.benchmark.verification_probability import (
    verification_probability_path,
    write_verification_probability,
)
from openamundsen_da.manifests import sha256_file
from openamundsen_da.methods.pbs import summaries
from openamundsen_da.methods.pbs.windows import window_root
from openamundsen_da.methods.pf.terrain_analysis import analyze_terrain_event
from openamundsen_da.methods.pf.weights import write_prior_weights
from openamundsen_da.pipeline.batch_smoother import _publish_window
from openamundsen_da.terrain_units import terrain_unit_paths

TIME = datetime(2023, 5, 1, 12)
REQUESTS = (datetime(2023, 5, 1, 10, 48, tzinfo=UTC), datetime(2023, 5, 1, 11, 5, tzinfo=UTC))
IDS = ["member_001", "member_002"]


def _raster(path, values, nodata=-9999, dtype="float32"):
    path.parent.mkdir(parents=True, exist_ok=True)
    data = np.atleast_2d(np.asarray(values, dtype=dtype))
    with rasterio.open(path, "w", driver="GTiff", width=data.shape[1], height=data.shape[0], count=1, dtype=dtype,
                       nodata=nodata, crs="EPSG:32632", transform=from_origin(400000, 5200100, 100, 100)) as dst:
        dst.write(data, 1)


def _example(tmp_path, spatial, *, first=False, no_da=False):
    setup = tmp_path / "demo"
    project = setup / "projects" / "test"
    previous = project / "steps/step_00_init"
    step = previous if first else project / "steps/step_01_final"
    step.mkdir(parents=True)
    period = {"start_date": "2023-05-01", "end_date": "2023-05-02"}
    (step / "step.yml").write_text(yaml.safe_dump(period))
    if not first:
        previous.mkdir()
        (previous / "step.yml").write_text("start_date: '2023-04-15'\nend_date: '2023-04-30 21:00'")
    (setup / "demo.yml").write_text(yaml.safe_dump({
        "domain": "demo", "snow": {"min_thickness": [.1, .2]}, "resolution": 100, "crs": "EPSG:32632", "timestep": "3h", "timezone": 1,
        "output_data": {"grids": {"format": "geotiff"}},
    }))
    events = [] if no_da else [{"date": "2023-04-30", "variable": "station_hs"}]
    da = {"spatial_mode": "semi_distributed" if spatial else "domain_wide",
              "h_of_x": {"method": "depth_threshold", "variable": "hs", "params": {"h0": .03}},
              "prior_forcing": {"ensemble_size": 2}, "assimilation_events": events}
    (project / "test.yml").write_text(yaml.safe_dump({
        "start_date": "2023-05-01" if first else "2023-04-15", "end_date": period["end_date"], "data_assimilation": da,
    }))
    (setup / "env").mkdir()
    gpd.GeoDataFrame(geometry=[box(400000, 5200000, 400400, 5200100)], crs="EPSG:32632").to_file(setup / "env/roi.gpkg")
    _raster(setup / "grids/dem.tif", [1] * 4)
    for member, values in zip(IDS, [[.031, 0, -9999, .03], [.029, .4, .4, .03]]):
        results = step / "ensembles/prior" / member / "results"
        _raster(results / "snowdepth_instantaneous_2023-05-01T1200.tif", values)
        _raster(results / "snowdepth_instantaneous_2023-05-01T0000.tif", [1] * 4)
    if spatial:
        _raster(terrain_unit_paths(project)[0], [1, 500, 1, 0], nodata=0, dtype="int32")
        if not first and not no_da:
            evidence = pd.DataFrame({"unit_id": [500, 500, 1, 1], "member_id": IDS * 2,
                                         "accepted": True, "reason": "accepted", "log_likelihood": np.log([.3, .7, .9, .1])})
            analyze_terrain_event(step_dir=previous, previous_step_dir=None, unit_ids=[500, 1], member_ids=IDS,
                                  evidence=evidence, event_key="2023-04-30:station_hs", seed=1, ess_threshold=1.5)
    elif not no_da:
        write_prior_weights(step, member_ids=IDS[::-1], weights=[.25, .75] if not first else None,
                            mode="carried_posterior" if not first else "initialized_uniform")
    return setup, project, step


def _wet_sources(project, step, method="liquid_water_amount"):
    path = project / "test.yml"
    cfg = yaml.safe_load(path.read_text())
    cfg["data_assimilation"]["wet_snow"] = {"classification_method": method, "classification_threshold_percent": 5}
    path.write_text(yaml.safe_dump(cfg))
    # Snow presence alone disagrees with wetness at the last cell. The two
    # layers together cross the amount threshold, and the zero-HS cells stay dry.
    for member, values in zip(IDS, [[3, 10, 3, 3], [0, 3, 3, 0]], strict=True):
        results = step / "ensembles/prior" / member / "results"
        for layer in (0, 1):
            _raster(results / f"liquid_water_content_instantaneous_{layer}_2023-05-01T1200.tif", values)
            _raster(results / f"liquid_water_content_instantaneous_{layer}_2023-05-01T0000.tif", [0] * 4)


@pytest.mark.parametrize("reference", [False, True])
@pytest.mark.parametrize("method", ["liquid_water_amount", "liquid_water_fraction"])
def test_wet_pf_and_open_loop_use_configured_operator_on_the_matched_instant(tmp_path, method, reference):
    setup, project, step = _example(tmp_path, spatial=False, first=reference, no_da=reference)
    _wet_sources(project, step, method=method)
    cfg_path = project / "test.yml"
    config = yaml.safe_load(cfg_path.read_text())
    del config["data_assimilation"]["h_of_x"]  # A wet-only request has no optical-model dependency.
    if reference:
        config["data_assimilation"]["method"] = "ensemble_open_loop"
    cfg_path.write_text(yaml.safe_dump(config))
    path = write_verification_probability(setup, project, step, TIME, REQUESTS, field="wet_snow_probability")
    assert path == project / "results/verification/wet_snow_probability/20230501T120000.nc"
    with xr.open_dataset(path) as ds:
        p = .5 if reference else .75
        # The second member has 6 mm of water over 0.4 m of snow: 1.5% volumetric water.
        second = 1 - p if method == "liquid_water_amount" else 0
        np.testing.assert_allclose(ds.wet_snow_probability[0, 0], [p, second, np.nan, p])
        assert ds.classification_method == method and ds.min_depth_m == .005
        assert ds.weight_basis == ("uniform_no_assimilation" if reference else "domain_window_entry")
        assert "wet_snow_sha256" in json.loads(ds.member_inputs)[IDS[0]]


@pytest.mark.parametrize("spatial", [False, True])
def test_final_window_probability_uses_entry_weights_and_exact_instant(tmp_path, spatial):
    setup, project, step = _example(tmp_path, spatial)
    path = write_verification_probability(setup, project, step, TIME, REQUESTS)
    assert path == verification_probability_path(project, TIME)
    with xr.open_dataset(path) as ds:
        # Unit 1 resampled in the preceding analysis. Its next-window weights are uniform.
        expected = [.5, .7, np.nan, np.nan] if spatial else [.75, .25, np.nan, 0]
        np.testing.assert_allclose(ds.snow_presence_probability.values, [[expected]], equal_nan=True)
        assert ds.time.values[0] == np.datetime64("2023-05-01T11:00:00")
        assert ds.x.values.tolist() == [400050, 400150, 400250, 400350]
        assert ds.y.values.tolist() == [5200050]
        assert ds.crs.attrs["grid_mapping_name"] == "transverse_mercator"
        assert ds.model_hs_threshold_m == .03 and ds.member_count == 2
        assert json.loads(ds.observation_times_utc) == [t.isoformat() for t in REQUESTS]
        assert set(json.loads(ds.member_inputs)) == set(IDS) and len(ds.weight_manifest_sha256) == 64


@pytest.mark.parametrize("spatial", [False, True])
@pytest.mark.parametrize("has_evidence", [False, True])
def test_pbs_window_exports_at_acquisition_with_final_smoothing_weights(tmp_path, monkeypatch, spatial, has_evidence):
    setup, project, step = _example(tmp_path, spatial, no_da=True)
    config_path = project / "test.yml"
    config = yaml.safe_load(config_path.read_text())
    da = config["data_assimilation"]
    da["method"] = "particle_batch_smoother"
    evidence = []
    units = [500, 1] if spatial else None
    if has_evidence:
        # The acquisition on May 1 is reconstructed with evidence from May 2.
        da["assimilation_events"] = [{"date": "2023-05-02", "variable": "station_hs"}]
        evidence = [pd.DataFrame({
            "date": "2023-05-02", "variable": "station_hs", "product": "station", "accepted": True, "reason": "accepted",
            "unit_id": [500, 500, 1, 1] if spatial else [0, 0],
            "member_id": IDS * (2 if spatial else 1),
            "log_likelihood": np.log([.4, .6, .9, .1] if spatial else [.8, .2]),
        })]
    config_path.write_text(yaml.safe_dump(config))
    _wet_sources(project, step)
    window_root(project).mkdir(parents=True)
    monkeypatch.setattr(summaries, "write_window_summaries", lambda **kwargs: None)
    members = [step / "ensembles/prior" / name for name in IDS]
    _publish_window(SimpleNamespace(setup_dir=setup, project_dir=project), step, evidence, members, units, {
        "snow_presence_probability": {TIME: REQUESTS}, "wet_snow_probability": {TIME: REQUESTS},
    })
    manifest = window_root(project) / step.name / "analysis_manifest.json"
    grid = verification_probability_path(project, TIME)
    with xr.open_dataset(grid) as ds:
        first_cells = [.5, .5]
        if has_evidence:
            first_cells = [.9, .6] if spatial else [.8, .2]
        np.testing.assert_allclose(ds.snow_presence_probability[0, 0], [*first_cells, np.nan, np.nan if spatial else 0])
        assert ds.weight_basis == ("terrain_window_final" if spatial else "domain_window_final")
        assert ds.weight_manifest_sha256 == sha256_file(manifest)
        assert json.loads(ds.observation_times_utc) == [t.isoformat() for t in REQUESTS]
    wet_grid = verification_probability_path(project, TIME, field="wet_snow_probability")
    with xr.open_dataset(wet_grid) as ds:
        np.testing.assert_allclose(ds.wet_snow_probability[0, 0], [*first_cells, np.nan, np.nan if spatial else first_cells[0]])
        assert ds.weight_manifest_sha256 == sha256_file(manifest)
    # A standalone repeat must not silently use altered final weights.
    with (manifest.parent / "weights.csv").open("a") as stream:
        stream.write("\n")
    with pytest.raises(ValueError, match="Invalid PBS weight ledger"):
        write_verification_probability(setup, project, step, TIME, REQUESTS)


@pytest.mark.parametrize("spatial,no_da", [(False, False), (True, False), (False, True), (True, True)])
def test_cold_start_and_no_assimilation_references_use_uniform_weights(tmp_path, spatial, no_da):
    setup, project, step = _example(tmp_path, spatial, first=True, no_da=no_da)
    path = write_verification_probability(setup, project, step, TIME, REQUESTS)
    with xr.open_dataset(path) as ds:
        np.testing.assert_allclose(ds.snow_presence_probability.values[0, 0, :2], [.5, .5])
        assert (ds.weight_basis == "uniform_no_assimilation") == no_da


@pytest.mark.parametrize("spatial", [False, True])
def test_open_loop_method_needs_no_event_list_or_weight_updates(tmp_path, spatial):
    setup, project, step = _example(tmp_path, spatial, first=True, no_da=True)
    config_path = project / "test.yml"
    config = yaml.safe_load(config_path.read_text())
    da = config["data_assimilation"]
    da["method"] = "ensemble_open_loop"
    del da["assimilation_events"]
    config_path.write_text(yaml.safe_dump(config))
    with xr.open_dataset(write_verification_probability(setup, project, step, TIME, REQUESTS)) as ds:
        assert ds.weight_basis == "uniform_no_assimilation"
        np.testing.assert_allclose(ds.snow_presence_probability.values[0, 0, :2], [.5, .5])


@pytest.mark.parametrize("spatial", [False, True])
def test_missing_expected_ledger_does_not_replace_previous_export(tmp_path, spatial):
    setup, project, step = _example(tmp_path, spatial)
    path = write_verification_probability(setup, project, step, TIME, REQUESTS)
    before = path.read_bytes()
    if spatial:
        (project / "steps/step_00_init/assim/terrain_analysis_manifest.json").unlink()
    else:
        (step / "assim/prior_weights_manifest.json").unlink()
    with pytest.raises(FileNotFoundError):
        write_verification_probability(setup, project, step, TIME, REQUESTS)
    assert path.read_bytes() == before



def test_native_netcdf_member_input_and_retry(tmp_path):
    setup, project, step = _example(tmp_path, spatial=False)
    _wet_sources(project, step)
    cfg = setup / "demo.yml"
    cfg.write_text(cfg.read_text().replace("format: geotiff", "format: netcdf"))
    _raster(setup / "grids/dem.tif", np.ones((2, 4)))
    for i, member_id in enumerate(IDS):
        results = step / "ensembles/prior" / member_id / "results"
        for tif in results.glob("*.tif"):
            tif.unlink()
        fields = xr.Dataset(
            {"snowdepth_instantaneous": (("time", "y", "x"), np.stack([np.ones((2, 4)), np.full((2, 4), i)]))},
            coords={"time": [np.datetime64("2023-05-01"), np.datetime64("2023-05-01T12:00")],
                    "x": [400050., 400150., 400250., 400350.], "y": [5200050., 5199950.]},
        )
        fields["liquid_water_content_instantaneous"] = (
            ("time", "snow_layer", "y", "x"), np.stack([np.zeros((2, 2, 4)), np.full((2, 2, 4), 3 * i)]),
        )
        fields["crs"] = xr.DataArray(0, attrs=CRS.from_epsg(32632).to_cf())
        fields.to_netcdf(results / "output_grids.nc")

    path = write_verification_probability(setup, project, step, TIME, REQUESTS)
    with xr.open_dataset(path) as ds:
        np.testing.assert_allclose(ds.snow_presence_probability[0, 0].values, [.25] * 4)
        assert np.isnan(ds.snow_presence_probability[0, 1].values).all()
        before = ds.load()
    assert write_verification_probability(setup, project, step, TIME, REQUESTS) == path
    with xr.open_dataset(path) as after:
        xr.testing.assert_identical(before, after)

    wet = write_verification_probability(setup, project, step, TIME, REQUESTS, field="wet_snow_probability")
    with xr.open_dataset(wet) as ds:
        np.testing.assert_allclose(ds.wet_snow_probability[0, 0], [.25] * 4)
        assert np.isnan(ds.wet_snow_probability[0, 1]).all()


def test_missing_last_liquid_water_layer_rejects_partial_export(tmp_path):
    setup, project, step = _example(tmp_path, spatial=False)
    _wet_sources(project, step)
    field = "wet_snow_probability"
    path = write_verification_probability(setup, project, step, TIME, REQUESTS, field=field)
    before = path.read_bytes()
    (step / "ensembles/prior/member_001/results/liquid_water_content_instantaneous_1_2023-05-01T1200.tif").unlink()
    with pytest.raises(ValueError, match="Expected 2 instantaneous liquid-water layers"):
        write_verification_probability(setup, project, step, TIME, REQUESTS, field=field)
    assert path.read_bytes() == before
