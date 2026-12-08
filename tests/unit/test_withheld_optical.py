"""Public withheld-scene scoring, with unequal pixel support and equal scene weight."""

import json

import numpy as np
import pandas as pd
import pytest
import rasterio
import xarray as xr
import yaml
from pyproj import CRS
from rasterio.transform import from_origin

from openamundsen_da.cli import main
from openamundsen_da.manifests import file_inventory, inventory_digest, sha256_file, write_manifest_atomic

SETTINGS = {"primary_fsc_percent": 10, "sensitivity_fsc_percent": [50, 90],
            "min_valid_area_percent": 75, "sensitivity_valid_area_percent": [100]}
ACQUIRED = pd.to_datetime(["2023-04-03T10:16Z", "2023-05-04T10:18Z", "2023-06-05T10:20Z"], utc=True)
CRS_ATTRS = CRS.from_epsg(25832).to_cf()


def _raster(path, values):
    path.parent.mkdir(parents=True, exist_ok=True)
    with rasterio.open(path, "w", driver="AAIGrid" if path.suffix == ".asc" else "GTiff",
                       width=len(values), height=1, count=1, dtype="uint8", crs="EPSG:25832",
                       transform=from_origin(0, 100, 100, 100), nodata=255) as dst:
        dst.write(np.asarray([values], dtype=np.uint8), 1)


def _example(tmp, method="particle_filter", *, variant="", variable="scf"):
    setup = tmp / "demo"
    setup.mkdir()
    setup_yaml = setup / "demo.yml"
    setup_yaml.write_text("timezone: 1\ntimestep: 3h\ninput_data: {grids: {dir: grids}}\n")
    coords = {"x": [50., 150., 250., 350.], "y": [50.]}
    dims = ("time", "y", "x")
    attrs = {"grid_mapping": "spatial_ref", "units": "%"}
    clock = ACQUIRED.ceil("h")
    sources = ["april.tif", "may.tif", "june.tif"]
    source_table = pd.DataFrame(dict(winter="2022_2023", source_id=sources, observation_time_utc=ACQUIRED,
                                     model_time_local=(clock.tz_localize(None) + pd.Timedelta(hours=1)),
                                     model_time_utc=clock, snow_depth_gt_m=.03))
    wet = variable == "wet_snow"
    field = "wet_snow_probability" if wet else "snow_presence_probability"
    raw_files = []
    obs = {}
    if wet:
        setup_yaml.write_text(setup_yaml.read_text() + "domain: demo\nresolution: 100\ncrs: EPSG:25832\n")
        _raster(setup / "grids/dem_demo_100.tif", [1, 1, 1, 1])
        _raster(setup / "grids/roi_demo_100.asc", [1, 1, 1, 0])
        records = []
        for i, source in enumerate(sources):
            path = setup / "obs/radar" / source
            _raster(path, [110, 200 if i == 1 else 125, 110, 110])
            records.append(dict(product="WETSNOW", source=source, product_identity=source,
                                acquisition_time=ACQUIRED[i].isoformat(), time_source="metadata",
                                time_quality="verified", source_sha256=sha256_file(path)))
        manifest = setup / "obs/acquisitions.csv"
        pd.DataFrame(records).to_csv(manifest, index=False)
        raw_files = [*manifest.parent.rglob("*.tif"), manifest, *(setup / "grids").glob("*")]
        obs = {"wetsnow": {"dir": "obs/radar", "format": "geotiff", "product_tag": "WETSNOW",
                           "acquisition_manifest": "obs/acquisitions.csv",
                           "classes": {"valid": [110, 125, 200], "wet": [110], "exclude": [200]}}}
        source_table = source_table.drop(columns="snow_depth_gt_m").assign(variable=variable)
        source_table = pd.concat([source_table, source_table.iloc[[0]].assign(variable="scf")])
    if variant == "duplicate":
        source_table = pd.concat([source_table, source_table.iloc[[0]]])
    request = tmp / "requests.csv"
    source_table.to_csv(request, index=False)
    reference = tmp / "reference.nc"
    ref = xr.Dataset(
        {"mean_fsc": (dims, np.tile([[[10., 0, 90, 100]]], (3, 1, 1)), attrs),
         "valid_area": (dims, np.array([[[100., 75, 75, 100]], [[100, 70, 100, 100]], [[100, 75, 100, 100]]]), attrs),
         "eligible": (("y", "x"), [[1, 1, 1, 0]], {"grid_mapping": "spatial_ref"}),
         "source_id": ("time", sources), "spatial_ref": ((), 0, CRS_ATTRS)},
        coords={**coords, "time": ACQUIRED.tz_localize(None).values})
    ref.to_netcdf(reference)
    for name in ("da", "ol"):
        is_da = name == "da"
        project = setup / "projects" / name
        step = project / "steps/step_00_init"
        step.mkdir(parents=True)
        bounds = dict(start_date="2022-10-01", end_date="2023-06-30 21:00")
        steps = [step / "step.yml"]
        if variant == "split" and is_da:
            later = project / "steps/step_01_20230501"
            later.mkdir(parents=True)
            steps.append(later / "step.yml")
            steps[1].write_text(yaml.safe_dump({**bounds, "start_date": "2023-05-01"}))
        overrides = {"snow": {"model": "other"}} if variant == "initial" and is_da else {}
        if len(steps) > 1:
            overrides["end_date"] = "2023-04-30 21:00"
        (step / "step.yml").write_text(yaml.safe_dump({**bounds, **overrides}))
        da = {"method": method if is_da else "ensemble_open_loop",
              "prior_forcing": {"ensemble_size": 2, "random_seed": 1},
              "benchmark": {"optical_reference": SETTINGS},
              "output": {"verification": {field: {"times": [t.isoformat() for t in ACQUIRED]}}}}
        operator = dict(classification_method="liquid_water_amount",
                        liquid_water_amount_threshold_mm=4.0 if variant == "operator" and is_da else 5.0)
        if wet:
            da["wet_snow"] = operator
            da["landcover_mask"] = {"enabled": False}
        terrain_digest = ""
        if variant in {"terrain", "terrain_matched"}:
            da["spatial_mode"] = "semi_distributed"
            terrain = project / "results/terrain_units/terrain_units.tif"
            terrain.parent.mkdir(parents=True)
            with rasterio.open(terrain, "w", driver="GTiff", width=4, height=1, count=1, dtype="uint8",
                               crs="EPSG:25832", transform=from_origin(0, 100, 100, 100), nodata=0) as src:
                src.write(np.array([[1, 1, 2 if variant == "terrain_matched" or is_da else 1, 0]], dtype="uint8"), 1)
            terrain_digest = sha256_file(terrain)
        forcing = {"precipitation": {"decorrelation_hours": 7 if variant == "persistence" and is_da else 24}}
        if method == "particle_batch_smoother" and is_da:
            da["particle_batch_smoother"] = {"forcing_persistence": forcing}
        elif variant != "legacy" or not is_da:
            da["forcing_persistence"] = forcing
        if is_da:
            event = {"date": "2023-05-04", "variable": "wet_snow", "product": "WETSNOW", "observation_time": "2023-05-04T05:23Z"}
            if variant == "assimilated":
                event.update(variable="scf", product="SNOWCOVER", observation_time=ACQUIRED[1].isoformat())
            elif variant == "wet_line_overlap":
                event.update(variable="wet_snow_line", observation_time=ACQUIRED[1].isoformat())
            elif variant == "different_optical":
                event.update(variable="scf", product="SNOWCOVER")
            da["assimilation_events"] = [event]
        project_yaml = project / f"{name}.yml"
        project_yaml.write_text(yaml.safe_dump({**bounds, "obs": obs, "data_assimilation": da}))
        inventory = [{"path": "meteo/station.csv", "sha256": "b" * 64 if variant == "forcing" and is_da else "a" * 64}]
        initial = write_manifest_atomic(step / "assim/prior_forcing_manifest.json", {
            "status": "complete", "event_seed": 7, "input_inventory": inventory, "input_inventory_sha256": inventory_digest(inventory)})
        basis = "domain_window_final" if method == "particle_batch_smoother" else "domain_window_entry"
        if variant == "terrain_matched":
            basis = basis.replace("domain", "terrain")
        if variant == "wrong_phase" and is_da:
            basis = "uniform_no_assimilation"
        for i, t in enumerate(clock):
            da_values = [[1., 0, 1, 0], [0., 0, np.nan, 0], [.5, 0, .5, 0]][i]
            ol_values = [[0., 1, 0, 0], [1., 0, 0, 0], [.5, np.nan, .5, 0]][i]
            if variant == "empty" and i == 1:
                ol_values = [np.nan] * 4
            if variant == "zero_reference":
                ol_values = [1., 0, 1, 1]
            local = t.tz_convert("Etc/GMT-1").tz_localize(None)
            ds = xr.Dataset(
                {field: (dims, np.array([[da_values if is_da else ol_values]]), {"units": "1", "grid_mapping": "crs"}),
                 "crs": ((), 0, CRS_ATTRS)}, coords={**coords, "time": [t.tz_localize(None).to_datetime64()]},
                attrs=dict(project=name, step=step.name, window_start=bounds["start_date"], window_end=bounds["end_date"],
                           model_time=local.isoformat(), model_time_utc=t.isoformat(), model_hs_threshold_m=.03,
                           observation_times_utc=json.dumps([ACQUIRED[i].isoformat()]), member_count=2,
                           weight_basis=basis if is_da else "uniform_no_assimilation", weight_manifest_sha256="b" * 64 if is_da and basis != "terrain_window_entry" else "",
                           terrain_mapping_sha256=terrain_digest, project_config_sha256=sha256_file(project_yaml), setup_config_sha256=sha256_file(setup_yaml),
                           initial_forcing_manifest_sha256=sha256_file(initial)))
            if wet:
                del ds.attrs["model_hs_threshold_m"]
                ds.attrs.update(operator, min_depth_m=.005, water_density_kg_m3=1000.)
                if variant == "export_operator" and is_da:
                    ds.attrs["liquid_water_amount_threshold_mm"] = 42.
            ds.time.attrs["timezone"] = "UTC"
            if variant == "shifted" and is_da:
                ds = ds.assign_coords(x=ds.x + 1)
            if variant == "time" and is_da:
                ds.attrs["model_time_utc"] = ACQUIRED[i].isoformat()
            out = project / "results/verification" / field / f"{local:%Y%m%dT%H%M%S}.nc"
            out.parent.mkdir(parents=True, exist_ok=True)
            ds.to_netcdf(out)
        inputs = file_inventory(root=setup, files=[setup_yaml, project_yaml, *steps, *raw_files])
        inputs.append({"path": "grids/dem.asc", "sha256": "d" * 64})
        outputs = file_inventory(root=setup, files=out.parent.glob("*.nc"))
        write_manifest_atomic(project / "results/run_manifest.json",
                              {"status": "success", "inputs": inputs, "input_digest": inventory_digest(inputs), "outputs": outputs, "output_digest": inventory_digest(outputs)})
    return list(map(str, ["benchmark", "withheld", "--variable", variable, setup / "projects/da", "--open-loop", setup / "projects/ol",
                          *([] if wet else ["--reference", reference]), "--requests", request, "--winter", "2022_2023", "--out-dir", tmp / "report", "--json"]))


@pytest.mark.parametrize("method", ["particle_filter", "particle_batch_smoother"])
def test_equal_scene_skill_common_support_and_repeatable_report(tmp_path, method, capsys):
    argv = _example(tmp_path, method)
    assert main(argv) == 0, capsys.readouterr()
    output = json.loads(capsys.readouterr().out)["result"]
    scenes = pd.read_csv(output["scenes_path"])
    assert len(scenes) == 18
    primary = scenes[scenes.primary]
    assert primary.n_valid_cells.tolist() == [3, 1, 2]
    assert primary.brier_da.tolist() == [0, 1, .25]
    assert primary.brier_open_loop.tolist() == [1, 0, .25]
    assert primary.same_day_assimilation.iloc[1].startswith("wet_snow 2023-05-04T05:23")
    full = scenes[(scenes.min_valid_area_percent == 100) & (scenes.fsc_percent == 50)]
    assert full.n_valid_cells.tolist() == [1, 1, 2]
    assert full.brier_da.iloc[0] == 1
    summary = pd.read_csv(output["summary_path"])
    row = summary[summary.primary].iloc[0]
    assert row.mean_brier_da == pytest.approx(1.25 / 3)
    assert row.mean_brier_open_loop == pytest.approx(1.25 / 3)
    assert row.brier_skill_score == 0
    alternative = summary[(summary.fsc_percent == 50) & (summary.min_valid_area_percent == 75)].iloc[0]
    assert alternative.brier_skill_score == pytest.approx(16 / 23)
    assert row.n_cell_dates == 6 and row.skill_status == "defined"
    with xr.open_dataset(output["maps_path"]) as ds:
        maps = ds.sel(fsc_percent=10, min_valid_area_percent=75)
        np.testing.assert_array_equal(maps.n_valid_scenes, [[3, 1, 2, 0]])
        np.testing.assert_allclose(maps.brier_improvement, [[0, 1, .5, np.nan]])
        np.testing.assert_allclose(maps.brier_da, [[1.25 / 3, 0, .125, np.nan]])
        assert maps.brier_da.attrs["grid_mapping"] == "spatial_ref"
    assert main(argv) == 0, capsys.readouterr()


@pytest.mark.parametrize(("variant", "reason"), [("empty", "empty_scene"), ("zero_reference", "zero_open_loop_brier")])
def test_undefined_skill(tmp_path, variant, reason, capsys):
    assert main(_example(tmp_path, variant=variant)) == 0, capsys.readouterr()
    summary = pd.read_csv(tmp_path / "report/withheld_scf_winter.csv")
    row = summary[summary.primary].iloc[0]
    assert np.isnan(row.brier_skill_score) and row.skill_status == reason
    assert row.n_scored_scenes == (2 if variant == "empty" else 3)


@pytest.mark.parametrize(("variant", "message"), [
    ("duplicate", "Duplicate acquisition"), ("assimilated", "overlaps an assimilated acquisition"),
    ("forcing", "station_inputs"), ("wrong_phase", "weight_basis mismatch"), ("time", "time mismatch"),
    ("shifted", "grids do not align"), ("persistence", "forcing_law"), ("legacy", "legacy PF redraws"),
    ("initial", "initial_step_settings"), ("terrain", "terrain_mapping"),
])
def test_incompatible_inputs_fail_before_publication(tmp_path, variant, message, capsys):
    assert main(_example(tmp_path, variant=variant)) == 1
    assert message in json.loads(capsys.readouterr().out)["error"]["message"]
    assert not (tmp_path / "report").exists()

def test_different_timed_optical_scene_on_same_date_is_allowed(tmp_path, capsys):
    assert main(_example(tmp_path, variant="different_optical")) == 0, capsys.readouterr()


def test_pbs_secondary_window_requires_a_different_reference(tmp_path, capsys):
    argv = _example(tmp_path, "particle_batch_smoother", variant="split")
    assert main(argv) == 1
    assert "only matches the initial smoothing window" in json.loads(capsys.readouterr().out)["error"]["message"]


def test_changed_retained_probability_fails_manifest_check(tmp_path, capsys):
    argv = _example(tmp_path)
    path = next((tmp_path / "demo/projects/da/results/verification/snow_presence_probability").glob("*.nc"))
    with xr.open_dataset(path) as source:
        ds = source.load()
    ds["snow_presence_probability"].values[0, 0, 0] = .123
    ds.to_netcdf(path)
    assert main(argv) == 1
    assert "completed run inventory" in json.loads(capsys.readouterr().out)["error"]["message"]
    assert not (tmp_path / "report").exists()


@pytest.mark.parametrize("method", ["particle_filter", "particle_batch_smoother"])
def test_wet_snow_scores_final_binary_cells_on_paired_support(tmp_path, method, capsys):
    argv = _example(tmp_path, method, variable="wet_snow")
    assert main(argv) == 0, capsys.readouterr()
    output = json.loads(capsys.readouterr().out)["result"]
    scenes = pd.read_csv(output["scenes_path"])
    assert scenes.n_valid_cells.tolist() == [3, 1, 2]
    assert scenes.n_wet_cells.tolist() == [2, 1, 2]
    assert scenes.brier_da.tolist() == [0, 1, .25]
    assert scenes.brier_open_loop.tolist() == [1, 0, .25]
    assert scenes.reference_sha256.str.len().tolist() == [64] * 3
    summary = pd.read_csv(output["summary_path"])
    assert len(summary) == 1
    assert summary.brier_skill_score.iloc[0] == 0
    assert summary.classification_method.iloc[0] == "liquid_water_amount"
    with xr.open_dataset(output["maps_path"]) as ds:
        assert ds.brier_improvement.dims == ("y", "x")
        np.testing.assert_array_equal(ds.n_valid_scenes, [[3, 1, 2, 0]])
        np.testing.assert_allclose(ds.brier_improvement, [[0, 1, .5, np.nan]])
    assert main(argv) == 0, capsys.readouterr()


@pytest.mark.parametrize(("variant", "message"), [
    ("operator", "wet_snow_operator"), ("export_operator", "liquid_water_amount_threshold_mm mismatch"),
    ("wet_line_overlap", "overlaps an assimilated acquisition"),
])
def test_wet_snow_rejects_operator_mismatch_and_assimilated_sources(tmp_path, variant, message, capsys):
    assert main(_example(tmp_path, variant=variant, variable="wet_snow")) == 1
    assert message in json.loads(capsys.readouterr().out)["error"]["message"]
    assert not (tmp_path / "report").exists()


def test_initial_terrain_pf_verification_uses_implicit_uniform_prior(tmp_path, capsys):
    argv = _example(tmp_path, variable="wet_snow", variant="terrain_matched")
    assert main(argv) == 0, capsys.readouterr()
    summary = pd.read_csv(tmp_path / "report/withheld_wet_snow_winter.csv")
    assert summary.da_weight_basis.tolist() == ["terrain_window_entry"]
