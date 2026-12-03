"""Read instantaneous physical snow states through actual member output layouts."""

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

from openamundsen_da.io.paths import default_results_dir
from openamundsen_da.methods.pf.terrain_state_means import read_terrain_state_means
from openamundsen_da.util.runtime_generation import ensure_runtime_generation


TIME = datetime(2024, 3, 5, 11)
OTHER_TIME = datetime(2024, 3, 5, 23)
GRID = np.array([[7, 0, 7], [2, 2, 0]], dtype="int32")
TRANSFORM = from_origin(0, 200, 100, 100)
MEMBERS = ["member_001", "member_002"]


def _tif(path, values, *, transform=TRANSFORM):
    with rasterio.open(
        path, "w", driver="GTiff", width=3, height=2, count=1, dtype="float32",
        crs="EPSG:32632", transform=transform, nodata=-9999,
    ) as src:
        src.write(values.astype("float32"), 1)


def _netcdf(path, fields):
    dataset = xr.Dataset(
        {
            name: (("time", "y", "x"), [data, np.full_like(data, 99)])
            for name, data in fields.items()
        },
        coords={"time": [TIME, OTHER_TIME], "x": [50, 150, 250], "y": [150, 50]},
    )
    dataset["crs"] = ((), 0, CRS.from_epsg(32632).to_cf())
    for name in fields:
        dataset[name].attrs["grid_mapping"] = "crs"
    for axis in ("x", "y"):
        dataset[axis].attrs.update(standard_name=f"projection_{axis}_coordinate", units="m")
    dataset.to_netcdf(path, encoding={name: {"_FillValue": -9999} for name in fields})


def _fixture(root: Path, fmt: str):
    project = root / "projects" / "winter"
    project.mkdir(parents=True)
    (project / "winter.yml").write_text("run_mode: single\n")
    setup_cfg = {"domain": "demo", "resolution": 100, "output_data": {"grids": {
        "format": fmt, "variables": [
            {"var": "snow.swe", "name": "swe_instantaneous"},
            {"var": "snow.depth", "name": "snowdepth_instantaneous"},
        ],
    }}}
    YAML().dump(setup_cfg, root / "demo.yml")
    (root / "grids").mkdir()
    _tif(root / "grids" / "dem.tif", np.ones_like(GRID))
    ensure_runtime_generation(project)
    step = project / "steps" / "step_00_init"
    step.mkdir(parents=True)
    (step / "step.yml").write_text("start_date: '2024-03-01'\nend_date: '2024-03-05 23:00'\n")
    for number, name in enumerate(MEMBERS):
        member = step / "ensembles" / "prior" / name
        member.mkdir(parents=True)
        results = default_results_dir(member)
        results.mkdir(parents=True)
        depth = np.array([[0, -9999, 2], [4, 6, np.nan]], dtype=float) + number
        fields = {"snowdepth_instantaneous": depth, "swe_instantaneous": 100 * depth}
        if fmt == "netcdf":
            _netcdf(results / "output_grids.nc", fields)
        else:
            for field, data in fields.items():
                _tif(results / f"{field}_{TIME:%Y-%m-%dT%H%M}.tif", data)
    ids = pd.MultiIndex.from_product([[2, 7], MEMBERS], names=["unit_id", "member_id"])
    analysis = ids.to_frame(index=False).iloc[::-1]
    analysis["source_member_id"] = MEMBERS[1]
    return step, analysis


@pytest.mark.parametrize("fmt", ["geotiff", "netcdf"])
def test_original_members_at_operator_time_include_all_unit_cells(tmp_path, fmt):
    # Exercise setup discovery from inside a regional subdomain setup.
    step, analysis = _fixture(tmp_path / "subdomains" / "north", fmt)
    result = read_terrain_state_means(step, analysis, unit_grid=GRID, analysis_time=TIME)
    assert list(result.columns) == ["unit_id", "member_id", "swe_mm", "snow_depth_m"]
    for row in result.itertuples():
        depth = {2: 5, 7: 1}[row.unit_id] + MEMBERS.index(row.member_id)
        assert row.snow_depth_m == depth
        assert row.swe_mm == 100 * depth


@pytest.mark.parametrize("bad_value", [-9999, -1, np.nan, np.inf])
def test_invalid_active_state_preserves_fixed_support(tmp_path, bad_value):
    step, analysis = _fixture(tmp_path, "geotiff")
    results = default_results_dir(step / "ensembles" / "prior" / MEMBERS[1])
    values = np.ones_like(GRID, dtype=float)
    values[0, 2] = bad_value
    _tif(results / "swe_instantaneous_2024-03-05T1100.tif", values)
    with pytest.raises(ValueError, match="swe_instantaneous.*unit 7, member_002"):
        read_terrain_state_means(step, analysis, analysis_time=TIME, unit_grid=GRID)


def test_checks_original_member_unit_coverage_timestamp_and_grid_alignment(tmp_path):
    step, analysis = _fixture(tmp_path, "geotiff")
    with pytest.raises(ValueError, match="one row per active unit"):
        read_terrain_state_means(step, analysis.iloc[1:], analysis_time=TIME, unit_grid=GRID)
    with pytest.raises(FileNotFoundError, match="2024-03-05T23:00"):
        read_terrain_state_means(step, analysis, analysis_time=OTHER_TIME, unit_grid=GRID)
    results = default_results_dir(step / "ensembles" / "prior" / MEMBERS[0])
    _tif(results / "snowdepth_instantaneous_2024-03-05T1100.tif", GRID, transform=from_origin(1, 200, 100, 100))
    with pytest.raises(ValueError, match="grid does not match"):
        read_terrain_state_means(step, analysis, analysis_time=TIME, unit_grid=GRID)


@pytest.mark.parametrize("field", [
    {"name": "swe_instantaneous", "var": "snow.depth"},
    {"name": "swe_instantaneous", "var": "snow.swe", "agg": "mean"},
])
def test_step_override_must_still_identify_instantaneous_swe(tmp_path, field):
    step, analysis = _fixture(tmp_path, "geotiff")
    YAML().dump({"output_data": {"grids": {"format": "geotiff", "variables": [field]}}}, step / "step.yml")
    with pytest.raises(ValueError, match="snow.swe.*swe_instantaneous"):
        read_terrain_state_means(step, analysis, analysis_time=TIME, unit_grid=GRID)
