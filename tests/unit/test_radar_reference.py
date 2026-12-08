"""Withheld radar classifications, masks, grid sampling and acquisition identity."""

import numpy as np
import pandas as pd
import pytest
import rasterio
import xarray as xr
import yaml
from pyproj import CRS
from rasterio.transform import from_origin

from openamundsen_da.benchmark.radar_reference import radar_reference_scenes
from openamundsen_da.benchmark.withheld_inputs import Request
from openamundsen_da.manifests import sha256_file

TIME = pd.Timestamp("2022-05-04T06:12:34Z")
CRS_NAME = "EPSG:25832"


def _raster(path, data, transform, *, nodata=255, stamp=None, mask=None):
    data = np.asarray(data, dtype="uint8")
    with rasterio.open(path, "w", driver="GTiff", count=1, width=data.shape[1], height=data.shape[0],
                       dtype=data.dtype, transform=transform, crs=CRS_NAME, nodata=nodata) as dst:
        dst.write(data, 1)
        if stamp is not None:
            dst.update_tags(acquisition_time=stamp.isoformat())
        if mask is not None:
            dst.write_mask(np.asarray(mask, dtype="uint8") * 255)


@pytest.fixture
def project(tmp_path):
    setup = tmp_path / "alpine"
    project_dir = setup / "projects" / "da"
    project_dir.mkdir(parents=True)
    (setup / "grids").mkdir()
    (setup / "radar").mkdir()
    (setup / "alpine.yml").write_text(yaml.safe_dump(dict(domain="alpine", resolution=10, crs=CRS_NAME,
                                                          input_data={"grids": {"dir": "grids"}})))
    project_cfg = {
        "obs": {"wetsnow": {"dir": "radar", "product_tag": "WSM",
                            "classes": {"wet": [110], "valid": [110, 125, 200], "exclude": [200]}}},
        "data_assimilation": {},
    }
    (project_dir / "da.yml").write_text(yaml.safe_dump(project_cfg))
    shape = (2, 6)
    _raster(setup / "grids" / "dem_alpine_10.tif", np.ones(shape), from_origin(0, 20, 10, 10))
    roi = np.ones(shape)
    roi[1, 2] = 0
    _raster(setup / "grids" / "roi_alpine_10.asc", roi, from_origin(0, 20, 10, 10))
    return project_dir


def _read(project, source, stamp=TIME, *, inventory=None):
    setup = project.parent.parent
    if inventory is None:
        inventory = {p.relative_to(setup).as_posix(): sha256_file(p) for p in setup.rglob("*") if p.is_file()}
    request = Request(source, stamp, stamp.tz_convert(None), stamp, None)
    return radar_reference_scenes(project, [request], inputs=inventory)


def test_coarse_shifted_radar_border_masks_and_eligible_grid(project):
    path = project.parent.parent / "radar" / "scene.tif"
    # The first model column falls outside the source. Its 20 m cells cover pairs of model centers.
    _raster(path, [[110, 125, 200], [125, 110, 255]], from_origin(7, 20, 20, 10), stamp=TIME,
            mask=[[1, 0, 1], [1, 1, 0]])
    ref = _read(project, path.name)
    expected = [[np.nan, 1, 1, np.nan, np.nan, np.nan], [np.nan, 0, np.nan, 1, 1, np.nan]]
    np.testing.assert_equal(ref.wet_snow.values[0], expected)
    np.testing.assert_equal(ref.valid.values[0], np.isfinite(expected))
    assert ref.eligible.values[1, 2] == 0
    assert ref.x.values.tolist() == [5, 15, 25, 35, 45, 55]
    assert ref.y.values.tolist() == [15, 5]
    assert ref.reference_sha256.item() == sha256_file(path)
    assert ref.time.attrs["timezone"] == "UTC"
    assert CRS.from_cf(ref.crs.attrs) == CRS.from_epsg(25832)
    with pytest.raises(ValueError, match="acquisition time mismatch"):
        _read(project, path.name, TIME + pd.Timedelta(seconds=1))
    setup = project.parent.parent
    inputs = {p.relative_to(setup).as_posix(): sha256_file(p) for p in setup.rglob("*") if p.is_file()}
    inputs["radar/scene.tif"] = "0" * 64
    with pytest.raises(ValueError, match=r"completed run inventory: .*scene.tif"):
        _read(project, path.name, inventory=inputs)


def test_netcdf_uses_requested_slice_and_rejects_date_only_match(project):
    path = project.parent.parent / "radar" / "daily.nc"
    times = [TIME.tz_convert(None), TIME.tz_convert(None) + pd.Timedelta(hours=10)]
    ds = xr.Dataset({"wet_snow": (("time", "y", "x"), [[[110, 110], [110, 110]], [[110, 200], [125, 255]]],
                                  {"grid_mapping": "crs"}),
                     "crs": ((), 0, CRS.from_epsg(25832).to_cf())},
                    coords={"time": times, "x": [5, 15], "y": [15, 5]})
    ds.to_netcdf(path)
    second = times[1].tz_localize("UTC")
    token = path.name + "@" + second.isoformat()
    result = _read(project, token, second)
    np.testing.assert_equal(result.wet_snow.values[0, :, :2], [[1, np.nan], [0, np.nan]])
    with pytest.raises(ValueError, match="source token"):
        _read(project, token, TIME)
    with pytest.raises(ValueError, match="multi-acquisition"):
        _read(project, path.name)
    with pytest.raises(ValueError, match="time mismatch"):
        _read(project, token, TIME + pd.Timedelta(seconds=1))


def test_mosaic_refuses_contradictory_valid_labels(project):
    root = project.parent.parent / "radar"
    for name, value in [("tile1.tif", 110), ("tile2.tif", 125)]:
        _raster(root / name, [[value]], from_origin(0, 20, 10, 10), stamp=TIME)
    with pytest.raises(ValueError, match="Conflicting"):
        _read(project, "tile1.tif;tile2.tif")


def test_explicit_nodata_is_excluded_even_with_a_dataset_mask(project):
    path = project.parent.parent / "radar" / "scene.tif"
    _raster(path, [[110, 125]], from_origin(0, 20, 10, 10), nodata=125, mask=[[1, 1]], stamp=TIME)
    np.testing.assert_equal(_read(project, path.name).wet_snow.values[0, 0, :2], [1, np.nan])


def test_netcdf_rejects_irregular_coordinates(project):
    path = project.parent.parent / "radar" / "irregular.nc"
    ds = xr.Dataset({"wet_snow": (("time", "y", "x"), [[[110, 125, 125], [125, 110, 125]]], {"grid_mapping": "crs"}),
                     "crs": ((), 0, CRS.from_epsg(25832).to_cf())},
                    coords={"time": [TIME.tz_convert(None)], "x": [5, 15, 35], "y": [15, 5]})
    ds.to_netcdf(path)
    with pytest.raises(ValueError, match="uniform, nonzero spacing"):
        _read(project, path.name)
