"""Fraction and station likelihoods at their actual area and point support."""

from datetime import datetime
from types import SimpleNamespace
import shutil

import numpy as np
import pandas as pd
import pytest
import rasterio
from rasterio.transform import from_origin
from openamundsen import statevars
from ruamel.yaml import YAML

from openamundsen_da.methods.pf.assimilate_fraction import assimilate_scf_for_date, assimilate_wet_snow_for_date
from openamundsen_da.methods.pf.assimilate_station import assimilate_station_for_date
from openamundsen_da.util.roi_grid import ensure_setup_roi_vector
from openamundsen_da.core.runner import _dump_init_data, _resolve_state_file
from openamundsen_da.core.terrain_forcing import read_unit_forcing, write_unit_forcing
from openamundsen_da.io.paths import state_pointer_path
from openamundsen_da.methods.pf.terrain_analysis import analyze_terrain_event
from openamundsen_da.methods.pf.terrain_transition import inherit_forcing_particles
from openamundsen_da.terrain_units import terrain_unit_paths
from openamundsen_da.util.restart_state import restore_terrain_restart


def write_raster(path, data, transform, nodata=255, dtype="uint8"):
    path.parent.mkdir(parents=True, exist_ok=True)
    data = np.asarray(data, dtype=dtype)
    with rasterio.open(
        path, "w", driver="AAIGrid" if path.suffix == ".asc" else "GTiff",
        width=data.shape[1], height=data.shape[0], count=1, dtype=data.dtype,
        transform=transform, crs="EPSG:25832", nodata=nodata,
    ) as dst:
        dst.write(data, 1)


def write_yaml(path, cfg):
    path.parent.mkdir(parents=True, exist_ok=True)
    YAML().dump(cfg, path)


def write_csv(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(path, index=False)


def setup_grid(root, *, output=None):
    project = root / "projects" / "demo_project"
    project.mkdir(parents=True)
    transform = from_origin(0, 100, 100, 100)
    grid = np.array([[1, 1, 2, 2, 3]])
    write_raster(root / "grids/dem_demo_100.tif", np.ones_like(grid), transform)
    write_raster(root / "grids/roi_demo_100.asc", np.ones_like(grid), transform, nodata=0)
    write_yaml(root / "demo.yml", {
        "domain": "demo", "resolution": 100, "crs": "EPSG:25832", "timestep": "1h", "timezone": 0,
        "output_data": {"grids": {"format": "geotiff"}, **(output or {})},
    })
    return project, grid, transform


@pytest.mark.parametrize("observable", ["scf", "wet_snow"])
def test_conservative_likelihood_on_offset_partial_pixels(tmp_path, observable):
    project, units, transform = setup_grid(tmp_path)
    optical = observable == "scf"
    key = "snowcover" if optical else "wetsnow"
    classes = (
        {"valid": list(range(101)), "cloud": [205], "water": [], "nodata": [255]} if optical else
        {"valid": [110, 125], "wet": [110], "exclude": [200, 255]}
    )
    write_yaml(project / "demo_project.yml", {
        "obs": {key: {"dir": "obs", "classes": classes, "product_tag": "TEST"}},
        "data_assimilation": {
            "h_of_x": {"method": "depth_threshold", "variable": "hs", "params": {"h0": 0.5}},
            "landcover_mask": {"enabled": True, "classes_to_exclude": [8]},
            "likelihood": {observable: {"obs_sigma": .1, "min_sigma": .01, "sigma_floor": 0.,
                "use_binomial": False, "sigma_cloud_scale": 0., "min_support_coverage_ratio": .4}},
            "uncertainty": {observable: {"enabled": True, "assimilation": {
                "sigma_mode": "uncertainty_layer", "aggregate_metric": "unc_mean",
            }}},
        },
    })
    # The first two 50 m wide source pixels cover [25,75] and [75,125].
    # A forest cell at [300,400] is excluded even where the scene reports snow.
    write_raster(tmp_path / "grids/lc_demo_100.asc", [[1, 1, 1, 8, 1]], transform)
    source_transform = from_origin(25, 100, 50, 100)
    codes = [100, 25.75, 205, 255, 0, 0, 100, 255, 255] if optical else [110, 125, 200, 255, 125, 125, 110, 255, 255]
    write_raster(tmp_path / "obs/scene.tif", [codes], source_transform, dtype="float32" if optical else "uint8")
    write_raster(tmp_path / "obs/scene_uncertainty.tif", [[10, 30, 255, 255, 40, 40, 90, 255, 255]], source_transform)
    step = project / "steps/step_00_init"
    csv = step / "obs/event.csv"
    value_col = "scf" if optical else "wet_snow_fraction"
    write_csv(csv, [{"source": "scene.tif", value_col: .99, "n_valid": 5, "unc_n_valid": 5, "unc_mean": 99}])
    fields = {"open_loop": [1, 0, 0, 1, 1], "member_001": [1, 0, 1, 1, 1], "member_002": [0, 0, 0, 0, 0]}
    for name, grid in fields.items():
        path = step / "ensembles/prior" / name / "results"
        raster = "snowdepth_instantaneous_2024-04-01T0000.tif" if optical else "wet_snow/wet_snow_mask_2024-04-01T0000.tif"
        write_raster(path / raster, [grid], transform)
    kwargs = dict(
        setup_dir=tmp_path, step_dir=step, ensemble="prior", date=datetime(2024, 4, 1),
        aoi=ensure_setup_roi_vector(tmp_path), obs_csv=csv, product="TEST",
    )
    assimilate = assimilate_scf_for_date if optical else assimilate_wet_snow_for_date
    local = assimilate(**kwargs, unit_grid=units)
    local = local.set_index(["unit_id", "member_id"])
    one = local.loc[1, "member_001"]
    assert one["valid_area_m2"] == pytest.approx(10000.)
    assert one["obs_support_coverage_ratio"] == pytest.approx(.5)
    assert one["value_obs"] == pytest.approx((1 + .2575) / 2 if optical else .5)
    assert one["value_model"] == pytest.approx(.75)
    assert one["open_loop_value"] == pytest.approx(.75)
    assert one["sigma"] == pytest.approx(.2)
    assert local.loc[2, "member_002"]["value_obs"] == 0.
    assert local.loc[2, "member_002"]["accepted"]
    assert local.loc[2, "member_002"]["weight"] > local.loc[2, "member_001"]["weight"]
    assert local.loc[2, "member_002"]["eligible_area_m2"] == pytest.approx(10000.)
    assert local.loc[2, "member_002"]["valid_area_m2"] == pytest.approx(7500.)
    assert local.loc[2, "member_002"]["sigma"] == pytest.approx(.4)
    masked = local.loc[3]
    assert masked["log_likelihood"].isna().all()
    assert (~masked["accepted"]).all()
    assert set(masked["reason"]) == {"no_valid_observed_area"}
    assert masked["log_weight"].eq(0.).all()
    domain = assimilate(**kwargs).set_index("member_id").loc["member_001"]
    assert domain["valid_area_m2"] == pytest.approx(17500.)
    assert domain["value_obs"] == pytest.approx(one["value_obs"] / 1.75)
    assert domain["value_model"] == pytest.approx(15000. / 17500.)
    assert domain["sigma"] == pytest.approx((.2 + .75 * .4) / 1.75)

    # Batch smoothing uses the same Gaussian terms and footprint without a dated weight vector.
    for grid in (None, units):
        raw = assimilate(**kwargs, unit_grid=grid, evidence_only=True)
        reference = assimilate(**kwargs, unit_grid=grid)
        assert not {"weight", "log_weight"}.intersection(raw.columns)
        np.testing.assert_array_equal(raw.accepted, reference.accepted)
        pd.testing.assert_series_equal(raw.valid_area_m2, reference.valid_area_m2)
        np.testing.assert_array_equal(raw.log_likelihood, reference.log_weight.where(reference.accepted))

    empty_scene = "empty.tif"
    write_raster(tmp_path / "obs" / empty_scene, np.full((1, len(codes)), 205 if optical else 200), source_transform)
    empty_csv = step / "obs/empty.csv"
    write_csv(empty_csv, [{"source": empty_scene, value_col: np.nan, "n_valid": 0, "unc_n_valid": 0}])
    no_support = assimilate(**dict(kwargs, obs_csv=empty_csv), evidence_only=True)
    assert not no_support.accepted.any()
    assert no_support.log_likelihood.isna().all()
    assert set(no_support.reason) == {"no_valid_observed_area"}

    # Start with a known unequal prior from an earlier update in unit 3.
    members = ["member_001", "member_002"]
    params = dict(unit_ids=[1, 2, 3], member_ids=members, seed=2)
    incoming = local.reset_index()[["unit_id", "member_id"]].copy()
    incoming["accepted"] = True
    incoming["reason"] = "accepted"
    incoming["log_likelihood"] = np.where((incoming.unit_id == 3) & (incoming.member_id == members[0]), np.log(3), 0.)
    earlier = step.parent / "earlier"
    analyze_terrain_event(
        **params, step_dir=earlier, previous_step_dir=None, evidence=incoming, event_key="earlier", ess_threshold=1.,
    )
    analyzed = analyze_terrain_event(
        **params, step_dir=step, previous_step_dir=earlier, evidence=local.reset_index(), event_key="first", ess_threshold=2.,
    )
    assert analyzed.query("unit_id == 1").source_member_id.tolist() == [members[0], members[0]]
    assert analyzed.query("unit_id == 2").source_member_id.tolist() == [members[1], members[1]]
    assert analyzed.query("unit_id == 3").source_member_id.tolist() == members
    np.testing.assert_allclose(analyzed.query("unit_id == 3").next_weight, [.75, .25])

    def checkpoint(field):
        state = statevars.StateVariableManager(*units.shape)
        snow = state.add_category("snow")
        snow.add_variable("cover")
        state.initialize()
        snow.cover[...] = field
        return SimpleNamespace(state=state)

    write_raster(terrain_unit_paths(project)[0], units, transform, nodata=0)
    forcing = {}
    for i, (name, field) in enumerate(fields.items()):
        root = step / "ensembles/prior" / name
        _dump_init_data(checkpoint(field), root / "results/model_state.pickle.gz")
        if name != "open_loop":
            forcing[name] = (float(i), 1., 0., 1.)
            write_unit_forcing(root, {u: forcing[name] for u in (1, 2, 3)})
    second = step.parent / "step_01"
    when = datetime(2024, 4, 2)
    meteo = tmp_path / "meteo"
    write_csv(meteo / "A.csv", [{"date": when, "temp": 270.}])
    da = {"spatial_mode": "semi_distributed", "prior_forcing": {"ensemble_size": 2}}
    inherit_forcing_particles(step, second, meteo, da, when, when, model_timestep=pd.Timedelta(hours=1))
    model_path = raster.replace("2024-04-01", "2024-04-02")
    write_raster(second / "ensembles/prior/open_loop/results" / model_path, [fields["open_loop"]], transform)
    for name in members:
        child = second / "ensembles/prior" / name
        model = checkpoint(np.full(units.shape, np.nan))
        restore_terrain_restart(model, units, state_pointer_path(child), _resolve_state_file(child / "results"))
        # Identity forecast isolates the starting state delivered to the next window.
        np.testing.assert_array_equal(model.state.snow.cover, [[1, 0, 0, 0, fields[name][-1]]])
        assert read_unit_forcing(child, [1, 2, 3]) == {1: forcing[members[0]], 2: forcing[members[1]], 3: forcing[name]}
        write_raster(child / "results" / model_path, model.state.snow.cover, transform)
    for suffix in [".tif", "_uncertainty.tif"]:
        shutil.copyfile(tmp_path / f"obs/scene{suffix}", tmp_path / f"obs/second{suffix}")
    second_csv = second / "obs/event.csv"
    observed = pd.read_csv(csv).assign(source="second.tif")
    second_csv.parent.mkdir(parents=True)
    observed.to_csv(second_csv, index=False)
    next_kwargs = dict(kwargs, step_dir=second, date=when, obs_csv=second_csv, unit_grid=units)
    evidence = assimilate(**next_kwargs)
    np.testing.assert_allclose(evidence.query("unit_id == 1").value_model, .75)
    np.testing.assert_allclose(evidence.query("unit_id == 2").value_model, 0.)
    updated = analyze_terrain_event(
        **params, step_dir=second, previous_step_dir=step, evidence=evidence, event_key="second", ess_threshold=2.,
    )
    np.testing.assert_array_equal(updated.query("unit_id == 3").prior_weight, analyzed.query("unit_id == 3").next_weight)
    assert updated.query("unit_id == 3").source_member_id.tolist() == members


@pytest.mark.parametrize(("variable", "floor"), [("station_hs", .4), ("station_swe", 4.)])
def test_local_station_posterior_uses_assigned_floor_and_is_independent(tmp_path, variable, floor):
    project, units, _ = setup_grid(tmp_path, output={"timeseries": {
        "add_default_points": False, "points": [{"name": "a", "x": 50, "y": 50}, {"name": "b", "x": 250, "y": 50}],
    }})
    write_yaml(project / "demo_project.yml", {
        "obs": {"stations": {"dir": "obs/stations"}},
        "data_assimilation": {"station": {"default_station_uncertainty_pct": 10, "min_station_uncertainty_pct": 10,
                                          "single_station_factor": 2.}},
    })
    obs = tmp_path / "obs/stations"
    write_csv(obs / "stations_da_metadata.csv", [
        {"station_id": s, "station_uncertainty_pct": 10, "hs_sigma_abs_min": .4, "swe_sigma_abs_min": 4.} for s in ("a", "b")
    ])
    step = project / "steps/step_00_init"
    now = datetime(2024, 4, 1)
    for station in ["a", "b"]:
        write_csv(obs / f"{station}.csv", [{"time": now, "snow_depth": 0., "swe": 0.}])
        for member in [1, 2]:
            value = float((station == "a") == (member == 2))
            write_csv(step / "ensembles/prior" / f"member_{member:03d}/results/point_{station}.csv",
                      [{"time": now, "snow_depth": value, "swe": value * 10}])
    kwargs = dict(setup_dir=tmp_path, step_dir=step, ensemble="prior", date=now, variable=variable, unit_grid=units)
    both = assimilate_station_for_date(**kwargs)
    separate = assimilate_station_for_date(**kwargs, station_ids=("a",))
    raw = assimilate_station_for_date(**kwargs, evidence_only=True)
    assert not {"weight", "log_weight"}.intersection(raw.weights.columns)
    assert not {"final_weight", "final_log_weight"}.intersection(raw.diagnostics.columns)
    pd.testing.assert_series_equal(raw.diagnostics.log_likelihood, both.diagnostics.log_likelihood)
    pd.testing.assert_series_equal(raw.weights.log_likelihood, both.weights.log_likelihood)
    before = both.weights.query("unit_id == 1")
    pd.testing.assert_frame_equal(before, separate.weights.query("unit_id == 1"))
    assert set(both.diagnostics["sigma"]) == {floor}
    assert (~both.diagnostics["single_station_inflated"]).all()
    assert tuple(before["log_likelihood"] - before.iloc[0]["log_likelihood"]) == pytest.approx((0, -.5 / .4**2))
    assert before.iloc[0]["weight"] > before.iloc[1]["weight"]
    assert both.weights.query("unit_id == 2").iloc[1]["weight"] > .5
    assert separate.weights.query("unit_id != 1")["log_likelihood"].isna().all()
    members = ["member_001", "member_002"]
    params = dict(unit_ids=[1, 2, 3], member_ids=members, seed=2, ess_threshold=1.)
    prior = both.weights[["unit_id", "member_id"]].assign(accepted=True, reason="accepted")
    prior["log_likelihood"] = np.where(prior.member_id == members[0], np.log(3), 0.)
    previous = step.parent / "previous"
    analyze_terrain_event(**params, step_dir=previous, previous_step_dir=None, evidence=prior, event_key="prior")
    analysis = analyze_terrain_event(
        **params, step_dir=step, previous_step_dir=previous, evidence=both.weights, event_key=variable,
    )
    posterior = np.array([.75, .25 * np.exp(-.5 / .4**2)])
    np.testing.assert_allclose(analysis.query("unit_id == 1").weight, posterior / posterior.sum())



def test_overlapping_tiles_count_shared_support_once_and_prefer_valid_data():
    from openamundsen_da.methods.pf.pixel_overlap import PixelOverlap

    # Pixel 1 covers [0,.5] and pixel 2 covers [.25,.75]. The final
    # cloud covers [.5,1]. Earlier valid data wins in their overlap.
    crs = "EPSG:25832"
    one = np.array([0])
    model = from_origin(0, 1, 1, 1)
    overlap = PixelOverlap(np.ones((1, 1), dtype=bool), model, crs, mosaic=True)
    overlap.add(one, one, from_origin(0, 1, .5, 1), crs, np.array([1.]), np.array([10.]), cloud=False)
    overlap.add(one, one, from_origin(.25, 1, .5, 1), crs, np.array([0.]), np.array([40.]), cloud=False)
    overlap.add(one, one, from_origin(.5, 1, .5, 1), crs, None, None, cloud=True)
    data = overlap.footprint
    assert data.valid_area.item() == pytest.approx(.75)
    assert data.positive_area.item() == pytest.approx(.5)
    assert data.pixel_equivalents.item() == pytest.approx(1.5)
    assert data.cloud_area.item() == pytest.approx(.25)
    assert data.uncertainty_sum.item() / data.valid_area.item() == pytest.approx(20.)
