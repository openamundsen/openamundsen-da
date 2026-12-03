from hashlib import sha256
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import rasterio
import xarray as xr
from pyproj import CRS
from rasterio.transform import from_origin

from openamundsen_da.methods.pbs.grids import validate_summary_grids
from openamundsen_da.methods.pbs.plots import render_window_plots
from openamundsen_da.methods.pbs.summaries import write_window_summaries
from openamundsen_da.terrain_units import terrain_unit_paths

TRANSFORM = from_origin(600000, 5200000, 100, 100)
DATES = pd.date_range("2022-10-01", periods=2)
UNITS = np.array([[1, 1, 2], [2, 3, 0]], dtype="int32")


def _raster(path, data, *, nodata):
    path.parent.mkdir(exist_ok=True, parents=True)
    with rasterio.open(path, "w", driver="AAIGrid" if path.suffix == ".asc" else "GTiff",
                       count=1, height=2, width=3, dtype=data.dtype, crs="EPSG:25832",
                       transform=TRANSFORM, nodata=nodata) as dst:
        dst.write(data, 1)


def _window(tmp_path: Path, fmt: str, terrain: bool):
    setup = tmp_path / "alpine"
    project = setup / "projects" / "winter"
    step = project / "steps" / "step_00"
    step.mkdir(parents=True)
    (setup / "alpine.yml").write_text(f"""
domain: alpine
resolution: 100
crs: EPSG:25832
output_data:
  grids:
    format: {fmt}
  timeseries:
    add_default_points: false
    points: [{{name: '002', x: 600050, y: 5199950}}]
""")
    (project / "winter.yml").write_text("data_assimilation: {}")
    (step / "step_00.yml").write_text("start_date: '2022-10-01'\nend_date: '2022-10-02 21:00'")
    _raster(setup / "grids/dem_alpine_100.tif", np.full((2, 3), 1000, dtype="float32"), nodata=-9999)
    _raster(setup / "grids/roi_alpine_100.asc", (UNITS > 0).astype("int16"), nodata=0)
    if terrain:
        _raster(terrain_unit_paths(project)[0], UNITS, nodata=0)
    members = ["member_001", "member_002"]
    snow = ([[10, 30, 100], [0, 20, np.nan]], [[30, 10, 40], [0, 40, np.nan]])
    for member, initial in zip(members, snow):
        directory = step / "ensembles/prior" / member / "results"
        directory.mkdir(parents=True)
        swe = np.stack((initial, np.asarray(initial) * 2)).astype("float32")
        fields = {"swe_daily": swe, "snowdepth_daily": swe / 300}
        if fmt == "netcdf":
            ds = xr.Dataset({var: (("time1", "y", "x"), val) for var, val in fields.items()},
                            coords={"time1": DATES, "x": [600050, 600150, 600250], "y": [5199950, 5199850]})
            ds["crs"] = xr.DataArray(0, attrs=CRS.from_epsg(25832).to_cf())
            ds.to_netcdf(directory / "output_grids.nc")
        else:
            for var, val in fields.items():
                for i, dt in enumerate(DATES):
                    _raster(directory / f"{var}_{dt:%Y-%m-%dT%H%M}.tif", val[i], nodata=np.nan)
    weights = []
    for unit, major in ([(1, 0.9), (2, 0.05), (3, 0.5)] if terrain else [(0, 0.9)]):
        for member, weight in zip(members, [major, 1-major]):
            weights.append({"unit_id": unit, "member_id": member, "weight": weight,
                            "ess": 1 / (major**2 + (1-major)**2), "accepted_dates": int(major != 0.5),
                            "ess_ratio": 0.5 / (major**2 + (1-major)**2)})
    out = tmp_path / "results"
    out.mkdir()
    (out / "evidence.csv").write_text("date,variable,accepted,source\n")
    return dict(setup_dir=setup, project_dir=project, step_dir=step,
                weights=pd.DataFrame(weights[::-1]), output_dir=tmp_path / "results")


@pytest.mark.parametrize(("fmt", "terrain"), [("netcdf", True), ("geotiff", False)])
def test_daily_trajectories_and_storage(tmp_path: Path, fmt: str, terrain: bool):
    kwargs = _window(tmp_path, fmt, terrain)
    out = kwargs["output_dir"]
    write_window_summaries(**kwargs, plots=False)
    with xr.open_dataset(out / "daily_grids.nc") as ds:
        posterior = [[12, 28, 43], [0, 30, np.nan]] if terrain else [[12, 28, 94], [0, 22, np.nan]]
        np.testing.assert_allclose(ds.swe_posterior_mean[0], posterior)
        np.testing.assert_allclose(ds.swe_posterior_mean[1], np.asarray(posterior) * 2)
        np.testing.assert_allclose(ds.swe_prior_mean[0], [[20, 20, 70], [0, 30, np.nan]])
        np.testing.assert_allclose(ds.hs_posterior_mean[0], np.asarray(posterior)/300)
        np.testing.assert_array_equal(ds.time.values, DATES.values)
        assert ds.swe_prior_mean.attrs["units"] == "mm"
    daily = pd.read_csv(out / "daily_summaries.csv", dtype={"id": str}).query("variable == 'swe'")
    station = daily[daily.id == "002"].iloc[0]
    assert station.posterior_mean == pytest.approx(12)
    assert (station.prior_q05, station.prior_q95) == (10, 30)
    basin = pd.read_csv(out / "catchment_swe.csv")
    assert basin.cell_count.tolist() == [5, 5]
    assert basin.area_m2.tolist() == [50000, 50000]
    avg = np.nanmean(posterior)
    np.testing.assert_allclose(basin.posterior_mean_mm, [avg, 2*avg])
    np.testing.assert_allclose(basin.posterior_storage_m3, [50*avg, 100*avg])
    if terrain:
        same_mean = daily[(daily.support == "terrain_unit") & (daily.id == "1")].iloc[0]
        assert (same_mean.posterior_q05, same_mean.posterior_q95) == (20, 20)
        assert "posterior_q95_mm" not in basin.columns
    else:
        assert basin.posterior_q95_mm.iloc[0] == pytest.approx(32)


def test_pdf_and_plots_rerender_from_numerical_outputs(tmp_path):
    kwargs = _window(tmp_path, "netcdf", True)
    write_window_summaries(**kwargs)
    plots = kwargs["output_dir"] / "plots"
    pdf = plots / "summary.pdf"
    first = sha256(pdf.read_bytes()).digest()
    assert render_window_plots(**kwargs) == pdf
    assert sha256(pdf.read_bytes()).digest() == first
    assert all((plots / name).stat().st_size > 1000 for name in ("catchment_swe.png", "ess_ratio.png"))


def test_invalid_or_incomplete_trajectories_fail_before_publication(tmp_path):
    kwargs = _window(tmp_path, "geotiff", False)
    first = kwargs["step_dir"] / "ensembles/prior/member_001/results/swe_daily_2022-10-01T0000.tif"
    _raster(first, np.full((2, 3), np.nan, dtype="float32"), nodata=np.nan)
    with pytest.raises(ValueError, match="fixed catchment mask"):
        write_window_summaries(**kwargs, plots=False)
    assert not (kwargs["output_dir"] / "daily_grids.nc").exists()


def test_daily_source_preflight():
    fields = [{"name": "swe_daily", "var": "snow.swe", "freq": "D"},
              {"name": "snowdepth_daily", "var": "snow.depth", "freq": "24h"}]
    config = {"output_data": {"grids": {"variables": fields}}}
    validate_summary_grids(config)
    fields[0]["agg"] = "mean"
    with pytest.raises(ValueError, match="swe_daily"):
        validate_summary_grids(config)


def test_station_overlay_uses_only_accepted_records_and_excludes_interpolation_inputs(tmp_path):
    from openamundsen_da.methods.pbs.station_observations import window_station_observations

    kwargs = _window(tmp_path, "netcdf", True)
    project, step = kwargs["project_dir"], kwargs["step_dir"]
    setup, out = kwargs["setup_dir"], kwargs["output_dir"]
    (project / "winter.yml").write_text("""
obs: {stations: {dir: obs}}
data_assimilation:
  benchmark: {independent_variables: [station_hs, station_swe]}
  station: {default_station_uncertainty_pct: 25, min_station_uncertainty_pct: 10, single_station_factor: 2}
""")
    (setup / "obs").mkdir()
    (setup / "obs/002.csv").write_text(
        "time,snow_depth,swe\n2022-10-01 11:00,0.2,12\n2022-10-01 13:00,0.4,19\n2022-10-02 12:00,0.5,23\n"
    )
    evidence = out / "evidence.csv"
    evidence.write_text("date,variable,accepted,source\n2022-10-01,station_hs,True,002\n"
                        "2022-10-02,station_hs,False,\n")
    folder = step / "assim"
    folder.mkdir()
    (folder / "station_diagnostics_station_hs_20221001.csv").write_text(
        "station_id,matched_obs_time,obs_value,obs_source_times\n"
        "002,2022-10-01 12:00,0.3,2022-10-01T11:00|2022-10-01T13:00\n"
        "345,2022-10-01 12:00,9.0,2022-10-01T12:00\n"
    )
    (folder / "station_diagnostics_station_hs_20221002.csv").write_text("stale diagnostics")
    data = window_station_observations(setup, project, step, evidence)
    assert data.query("role == 'Assimilated'").value.tolist() == [0.3]
    assert data.query("role == 'Withheld' and variable == 'station_hs'").value.tolist() == [0.5]
    assert data.query("role == 'Withheld' and variable == 'station_swe'").value.tolist() == [12, 19, 23]
    assert set(data.station_id) == {"002"}
