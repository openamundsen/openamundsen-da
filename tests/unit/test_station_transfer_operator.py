"""Exercise station transfer through its normal point and gridded output readers."""

from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import rasterio
import xarray as xr
from pyproj import CRS
from rasterio.transform import from_origin
from ruamel.yaml import YAML

from openamundsen_da.benchmark.pipeline.core import run_project_benchmark
from openamundsen_da.methods.pf.assimilate_station import (
    assimilate_station_hs_for_date,
    assimilate_station_swe_for_date,
)
from openamundsen_da.methods.pf.terrain_analysis import analyze_terrain_event
from openamundsen_da.terrain_units import terrain_unit_paths
from openamundsen_da.util.da_events import load_assimilation_events
from openamundsen_da.util.stats import effective_sample_size, normalize_log_weights


DATE = datetime(2024, 2, 1, 3)
MEMBERS = [f"member_{number:03d}" for number in range(1, 5)]
UNITS = np.array([[1, 2, 0, 2], [0, 3, 3, 4]])
AFFINE = from_origin(0, 2000, 1000, 1000)


def _tif(path: Path, data: np.ndarray, *, transform=AFFINE) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with rasterio.open(
        path,
        "w",
        driver="GTiff",
        count=1,
        height=2,
        width=4,
        dtype="float32",
        crs="EPSG:25832",
        transform=transform,
        nodata=9999,
    ) as dst:
        dst.write(data.astype("float32"), 1)


def _netcdf(path: Path, values: np.ndarray) -> None:
    ds = xr.Dataset(
        {
            "snowdepth_instantaneous": (("time", "y", "x"), [np.zeros_like(values), values]),
            "crs": ((), 0, CRS.from_epsg(25832).to_cf()),
        },
        coords={"time": [datetime(2024, 2, 1), DATE], "x": [500, 1500, 2500, 3500], "y": [1500, 500]},
    )
    for key in ("x", "y"):
        ds[key].attrs.update(standard_name=f"projection_{key}_coordinate", units="m")
    ds["snowdepth_instantaneous"].attrs["grid_mapping"] = "crs"
    ds.to_netcdf(path, encoding={"snowdepth_instantaneous": {"_FillValue": 9999}})


def _project(root: Path, *, grid_format="geotiff", transfer=True, radius=3):
    project = root / "projects" / "project_test"
    step = project / "steps" / "step_00_init"
    obs = root / "obs" / "stations"
    obs.mkdir(parents=True)
    project.mkdir(parents=True)
    station = {
        "default_station_uncertainty_pct": 10,
        "min_station_uncertainty_pct": 5,
        "single_station_factor": 2,
    }
    if transfer:
        station["transfer"] = {
            "selection": "background_correlation",
            "min_abs_correlation": 0.30,
            "localization_radius_km": radius,
        }
    with (project / "project_test.yml").open("w") as f:
        YAML().dump(
            {
                "obs": {"stations": {"dir": "obs/stations"}},
                "data_assimilation": {"spatial_mode": "semi_distributed", "station": station},
            },
            f,
        )
    with (root / "demo.yml").open("w") as f:
        YAML().dump(
            {
                "domain": "demo",
                "resolution": 1000,
                "timestep": "3h",
                "timezone": 1,
                "crs": "EPSG:25832",
                "output_data": {
                    "grids": {"format": grid_format},
                    "timeseries": {
                        "add_default_points": False,
                        "points": [{"name": "station_a", "x": 500, "y": 1500}],
                    },
                },
            },
            f,
        )
    _tif(root / "grids" / "dem_demo_1000.tif", np.ones_like(UNITS))
    pd.DataFrame(
        [
            {
                "station_id": "station_a",
                "station_uncertainty_pct": 10,
                "hs_sigma_abs_min": 1.0,
                "swe_sigma_abs_min": 10.0,
            }
        ]
    ).to_csv(obs / "stations_da_metadata.csv", index=False)
    pd.DataFrame([{"time": DATE, "snow_depth": 0.0, "swe": 0.0}]).to_csv(obs / "station_a.csv", index=False)
    for i, member in enumerate(MEMBERS):
        results = step / "ensembles" / "prior" / member / "results"
        results.mkdir(parents=True)
        pd.DataFrame([{"time": DATE, "snow_depth": float(i), "swe": i * 10}]).to_csv(
            results / "point_station_a.csv", index=False
        )
        # Unit 2 has two disconnected patches. Their snow-depth means are [3, 2, 1, 0].
        values = np.array([[i, 0, np.nan, 6 - 2 * i], [np.nan, 9999 if i == 0 else i, i, 2]])
        if transfer and grid_format == "netcdf":
            _netcdf(results / "output_grids.nc", values)
        elif transfer:
            _tif(results / "snowdepth_instantaneous_2024-02-01T0300.tif", values)
    idx = pd.MultiIndex.from_product([[1, 2, 3, 4], MEMBERS], names=["unit_id", "member_id"])
    weights = np.tile([0.1, 0.2, 0.3, 0.4], 4)
    prior = pd.DataFrame({"next_weight": weights, "next_log_weight": np.log(weights)}, index=idx).iloc[::-1]
    return dict(setup_dir=root, step_dir=step, ensemble="prior", date=DATE, unit_grid=UNITS), prior


@pytest.mark.parametrize("grid_format", ["geotiff", "netcdf"])
def test_transfer_pairs_exact_time_and_member_ids_and_keeps_fixed_footprints(tmp_path, grid_format):
    args, prior = _project(tmp_path, grid_format=grid_format)
    result = assimilate_station_hs_for_date(**args, terrain_prior=prior)
    pairs = result.transfer_diagnostics.set_index("unit_id")
    evidence = result.weights.set_index(["unit_id", "member_id"])
    assert pairs.at[1, "correlation"] == pytest.approx(1)
    assert pairs.at[2, "correlation"] == pytest.approx(-1)
    assert pairs.at[2, "distance_km"] == pytest.approx(3)
    assert pairs.at[2, "used"]  # Center of the farthest patch lies exactly on the radius.
    assert pairs.at[3, "reason"] == "invalid_unit_forecast"
    assert pairs.at[3, "invalid_unit_members"] == MEMBERS[0]
    assert pairs.at[4, "reason"] == "outside_radius"
    assert evidence.loc[3, "log_likelihood"].isna().all()
    assert evidence.loc[4, "log_likelihood"].isna().all()
    assert result.diagnostics["unit_id"].eq(1).all()
    assert len(result.diagnostics) == len(MEMBERS)
    point_ll = result.diagnostics.set_index("member_id").loc[MEMBERS, "log_likelihood"]
    np.testing.assert_array_equal(evidence.loc[2, "log_likelihood"], point_ll)
    post = normalize_log_weights(
        prior.loc[2, "next_log_weight"].loc[MEMBERS].to_numpy() + point_ll.to_numpy()
    )
    assert pairs.at[2, "final_ess"] == pytest.approx(effective_sample_size(post))


@pytest.mark.parametrize("role", ["withheld", "unused"])
def test_scored_station_role_when_its_unit_receives_only_neighboring_evidence(tmp_path, role):
    args, prior = _project(tmp_path)
    step = args["step_dir"]
    project = step.parent.parent
    project_yaml = project / "project_test.yml"
    yaml = YAML()
    config = yaml.load(project_yaml)
    config.update(start_date="2024-01-31 03:00", end_date="2024-02-03 03:00")
    event = {"date": "2024-02-01", "variable": "station_hs"}
    da = config["data_assimilation"]
    if role == "withheld":
        da["assimilation_events"] = [dict(event, station_ids="station_a")]
        da["observation_planner"] = {"withheld": [dict(event, station_ids="station_b")]}
    else:
        da["assimilation_events"] = [dict(event, station_ids="station_a|station_b")]
    yaml.dump(config, project_yaml)
    yaml.dump({"start_date": config["start_date"], "end_date": "2024-02-02 00:00"}, step / "step_00.yml")
    setup_yaml = tmp_path / "demo.yml"
    setup = yaml.load(setup_yaml)
    setup["output_data"]["timeseries"]["points"].append({"name": "station_b", "x": 1500, "y": 1500})
    yaml.dump(setup, setup_yaml)

    terrain_map, _ = terrain_unit_paths(project)
    terrain_map.parent.mkdir(parents=True)
    with rasterio.open(terrain_map, "w", driver="GTiff", width=4, height=2, count=1,
                       dtype="int32", crs="EPSG:25832", transform=AFFINE, nodata=0) as dst:
        dst.write(UNITS.astype("int32"), 1)
    stations_dir = tmp_path / "obs/stations"
    metadata = pd.read_csv(stations_dir / "stations_da_metadata.csv")
    pd.concat([metadata, metadata.assign(station_id="station_b")]).to_csv(
        stations_dir / "stations_da_metadata.csv", index=False,
    )
    pd.DataFrame([{"time": DATE, "snow_depth": 2.0}]).to_csv(stations_dir / "station_b.csv", index=False)
    open_loop = step / "ensembles/prior/open_loop/results"
    open_loop.mkdir(parents=True)
    pd.DataFrame([{"time": DATE, "snow_depth": 1.0}]).to_csv(open_loop / "point_station_a.csv", index=False)
    # Station B's flat ensemble fails the correlation gate whenever B is offered.
    for member in [*MEMBERS, "open_loop"]:
        results = step / "ensembles/prior" / member / "results"
        pd.DataFrame([{"time": DATE, "snow_depth": 1.0}]).to_csv(results / "point_station_b.csv", index=False)

    (selected,) = load_assimilation_events(project)
    prior.loc[:, "next_weight"] = 1 / len(MEMBERS)
    prior.loc[:, "next_log_weight"] = -np.log(len(MEMBERS))
    result = assimilate_station_hs_for_date(**args, station_ids=selected.station_ids, terrain_prior=prior)
    assert set(result.diagnostics.station_id) == set(selected.station_ids)
    evidence = result.weights.query("unit_id == 2")
    assert evidence.accepted.all() and set(evidence.source) == {"station_a"}
    analyze_terrain_event(
        step_dir=step, previous_step_dir=None, unit_ids=[1, 2, 3, 4], member_ids=MEMBERS,
        evidence=result.weights, event_key="2024-02-01:station_hs", seed=1, ess_threshold=1,
    )
    result.diagnostics.to_csv(step / "assim/station_diagnostics_station_hs_20240201.csv", index=False)

    outputs = run_project_benchmark(project_dir=project, variables=["station_hs"], plots=False)
    for key in ["analysis_cases", "continuous_cases"]:
        cases = pd.read_csv(outputs[key])[["obs_id", "stream"]].drop_duplicates()
        assert cases.set_index("obs_id").stream.to_dict() == {"station_a": "assimilation_fit", "station_b": role}
    summary = pd.read_csv(outputs["update_summary"]).set_index("stream")
    assert summary.n_crps_pairs.to_dict() == {"assimilation_fit": 1, role: 1}


def test_farthest_patch_excludes_whole_unit_at_shorter_radius(tmp_path):
    args, prior = _project(tmp_path, radius=2.99)
    result = assimilate_station_hs_for_date(**args, terrain_prior=prior)
    pairs = result.transfer_diagnostics.set_index("unit_id")
    assert pairs.at[1, "used"]
    assert pairs.at[2, "reason"] == "outside_radius"
    assert not result.weights.loc[result.weights.unit_id == 2, "accepted"].any()


def test_transfer_off_and_swe_use_host_likelihood_without_grids_or_prior(tmp_path):
    args, _ = _project(tmp_path, transfer=False)
    for assimilate in (assimilate_station_hs_for_date, assimilate_station_swe_for_date):
        result = assimilate(**args)
        assert result.transfer_diagnostics is None
        assert result.weights.loc[result.weights.accepted, "unit_id"].unique().tolist() == [1]
        assert result.weights.loc[~result.weights.accepted, "reason"].eq("no_active_station").all()


def test_transfer_requires_matching_prior_exact_grid_time_and_geometry(tmp_path):
    args, prior = _project(tmp_path)
    with pytest.raises(ValueError, match="incoming prior"):
        assimilate_station_hs_for_date(**args)
    with pytest.raises(ValueError, match="forecast members"):
        assimilate_station_hs_for_date(**args, terrain_prior=prior.iloc[1:])
    results = args["step_dir"] / "ensembles" / "prior" / MEMBERS[1] / "results"
    path = results / "snowdepth_instantaneous_2024-02-01T0300.tif"
    path.rename(results / "snowdepth_instantaneous_2024-02-01T0000.tif")
    with pytest.raises(FileNotFoundError, match="2024-02-01T03:00"):
        assimilate_station_hs_for_date(**args, terrain_prior=prior)
    _tif(path, np.ones_like(UNITS), transform=from_origin(1, 2000, 1000, 1000))
    with pytest.raises(ValueError, match="grid does not match"):
        assimilate_station_hs_for_date(**args, terrain_prior=prior)
    # The transfer configuration applies only to snow depth.
    assert assimilate_station_swe_for_date(**args).transfer_diagnostics is None


def test_no_active_station_records_no_evidence_for_every_unit(tmp_path):
    args, prior = _project(tmp_path)
    pd.DataFrame([{"time": datetime(2023, 1, 1), "snow_depth": 0}]).to_csv(
        tmp_path / "obs/stations/station_a.csv", index=False
    )
    result = assimilate_station_hs_for_date(**args, terrain_prior=prior)
    assert result.diagnostics.empty
    assert not result.weights["accepted"].any()
    assert result.weights["log_likelihood"].isna().all()
    assert result.transfer_diagnostics["unit_id"].tolist() == [1, 2, 3, 4]
    assert result.transfer_diagnostics["reason"].eq("no_active_station").all()


def _set_selection(root, **settings):
    path = root / "projects/project_test/project_test.yml"
    yaml = YAML()
    config = yaml.load(path)
    config["data_assimilation"]["station"]["transfer"].update(settings)
    with path.open("w") as f:
        yaml.dump(config, f)


def test_ess_inflated_evidence_and_effective_sigma_reach_the_unit(tmp_path):
    args, prior = _project(tmp_path)
    _set_selection(tmp_path, selection="local_first", ess_target_ratio=0.8)
    result = assimilate_station_hs_for_date(**args, terrain_prior=prior)
    pairs = result.transfer_diagnostics.set_index("unit_id")
    ext = pairs.loc[2]
    assert ext["reason"] == "ess_inflated"
    assert 0 < ext["likelihood_strength"] < 1
    assert ext["final_ess"] == pytest.approx(3.2)
    assert pairs.at[1, "used"]  # Protected host stays at nominal strength even below selection ESS.
    assert pairs.at[1, "likelihood_strength"] == 1
    evidence = result.weights.set_index(["unit_id", "member_id"])
    np.testing.assert_allclose(
        evidence.loc[2, "log_likelihood"], result.diagnostics["log_likelihood"] * ext["likelihood_strength"]
    )
    np.testing.assert_allclose(
        evidence.loc[2, "sigma"], result.diagnostics["sigma"] * np.sqrt(ext["ess_variance_multiplier"])
    )
    assert result.diagnostics["sigma"].eq(1).all()
    uniform = prior.assign(next_weight=0.25, next_log_weight=np.log(0.25))
    repeated = assimilate_station_hs_for_date(**args, terrain_prior=uniform)
    other = repeated.transfer_diagnostics.set_index("unit_id").loc[2]
    assert other["correlation"] == ext["correlation"]
    assert other["initial_ess"] != ext["initial_ess"]
    assert other["likelihood_strength"] != ext["likelihood_strength"]


def test_missing_first_member_station_is_still_an_error_with_other_points_present(tmp_path):
    args, prior = _project(tmp_path)
    first = args["step_dir"] / "ensembles/prior" / MEMBERS[0] / "results"
    (first / "point_station_a.csv").rename(first / "point_other.csv")
    with pytest.raises(FileNotFoundError, match="Missing model point output for station station_a"):
        assimilate_station_hs_for_date(**args, terrain_prior=prior)


def test_runtime_cap_counts_only_accepted_stations_in_the_same_unit(tmp_path):
    args, prior = _project(tmp_path)
    _set_selection(tmp_path, selection="local_first", max_stations=1)
    setup = tmp_path / "demo.yml"
    yaml = YAML()
    cfg = yaml.load(setup)
    cfg["output_data"]["timeseries"]["points"].append({"name": "station_b", "x": 520, "y": 1520})
    with setup.open("w") as f:
        yaml.dump(cfg, f)
    obs = tmp_path / "obs/stations"
    metadata_path = obs / "stations_da_metadata.csv"
    metadata = pd.read_csv(metadata_path)
    pd.concat([metadata, metadata.assign(station_id="station_b")]).to_csv(metadata_path, index=False)
    for member in MEMBERS:
        results = args["step_dir"] / "ensembles/prior" / member / "results"
        (results / "point_station_b.csv").write_bytes((results / "point_station_a.csv").read_bytes())
    pd.DataFrame([{"time": datetime(2023, 1, 1), "snow_depth": 1}]).to_csv(obs / "station_b.csv", index=False)
    assert assimilate_station_hs_for_date(**args, terrain_prior=prior).weights.n_stations.max() == 1
    (obs / "station_b.csv").write_bytes((obs / "station_a.csv").read_bytes())
    with pytest.raises(
        ValueError, match="unit 1 at 2024-02-01 03:00:00.*station_a, station_b.*max_stations=1"
    ):
        assimilate_station_hs_for_date(**args, terrain_prior=prior)
