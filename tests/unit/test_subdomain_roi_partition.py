from __future__ import annotations

from pathlib import Path

import geopandas as gpd
import numpy as np
import pandas as pd
import pytest
import rasterio
import yaml
from rasterio import windows
from rasterio.transform import from_origin
from shapely.geometry import box

from openamundsen_da.subdomain.prepare import (
    _union_windows,
    _window_for_mask,
    prepare_subdomains,
)


def _write_setup_yaml(setup_dir: Path) -> None:
    (setup_dir / "demo.yml").write_text(
        "\n".join(
            [
                'domain: "demo"',
                "resolution: 100",
                'crs: "EPSG:25832"',
                "input_data:",
                "  grids:",
                "    dir: grids",
                "  meteo:",
                "    dir: meteo",
                "",
            ]
        ),
        encoding="utf-8",
    )


def _write_project_yaml(project_dir: Path) -> None:
    project_dir.mkdir(parents=True, exist_ok=True)
    (project_dir / "project_2022_2023.yml").write_text(
        "\n".join(
            [
                "run_mode: subdomain",
                "start_date: '2022-10-01'",
                "end_date: '2022-10-02'",
                "data_assimilation: {}",
                "",
            ]
        ),
        encoding="utf-8",
    )


def _write_dem(path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    arr = np.ones((4, 4), dtype=np.float32)
    with rasterio.open(
        path,
        "w",
        driver="AAIGrid",
        dtype="float32",
        nodata=-9999.0,
        width=arr.shape[1],
        height=arr.shape[0],
        count=1,
        crs="EPSG:25832",
        transform=from_origin(0.0, 400.0, 100.0, 100.0),
    ) as ds:
        ds.write(arr, 1)


@pytest.mark.parametrize(
    ("region_ids", "roi_buffer", "error"),
    [
        (["a", "b"], 80, "Rasterized sub-domain overlap detected"),
        (["region A", "region_A"], 0, "Duplicate sub-domain id after sanitization"),
    ],
)
def test_prepare_subdomains_rejects_ambiguous_leaf_partitions(
    tmp_path: Path, region_ids: list[str], roi_buffer: int, error: str,
) -> None:
    setup_dir = tmp_path / "setup"
    project_dir = setup_dir / "projects" / "project_2022_2023"
    env_dir = setup_dir / "env"
    meteo_dir = setup_dir / "meteo"
    env_dir.mkdir(parents=True, exist_ok=True)
    meteo_dir.mkdir(parents=True, exist_ok=True)
    _write_setup_yaml(setup_dir)
    _write_project_yaml(project_dir)
    _write_dem(setup_dir / "grids" / "dem_demo_100.asc")

    gpd.GeoDataFrame(
        {"id": pd.Series(["roi"], dtype="object")},
        geometry=[box(0, 0, 400, 400)],
        crs="EPSG:25832",
    ).to_file(env_dir / "roi.gpkg", driver="GPKG")

    gpd.GeoDataFrame(
        {"id": pd.Series(region_ids, dtype="object")},
        geometry=[box(0, 0, 200, 400), box(200, 0, 400, 400)],
        crs="EPSG:25832",
    ).to_file(env_dir / "subdomains.gpkg", driver="GPKG")

    previous_result = project_dir / "results" / "existing.csv"
    previous_result.parent.mkdir()
    previous_result.write_text("existing output")
    with pytest.raises(ValueError, match=error):
        prepare_subdomains(
            setup_dir=setup_dir,
            project_dir=project_dir,
            regions_path=env_dir / "subdomains.gpkg",
            roi_buffer_m=roi_buffer,
            overwrite=True,
        )
    assert previous_result.is_file()


def test_window_union_covers_owner_pixels_outside_geometry_window() -> None:
    owner_mask = np.zeros((8, 8), dtype=bool)
    owner_mask[2:7, 2:4] = True
    owner_mask[7, 3] = True

    geom_window = windows.Window(col_off=2, row_off=2, width=2, height=5)
    owner_window = _window_for_mask(owner_mask)
    merged_window = _union_windows(geom_window, owner_window, owner_mask.shape)

    covered = np.zeros_like(owner_mask, dtype=bool)
    r0 = int(merged_window.row_off)
    c0 = int(merged_window.col_off)
    r1 = r0 + int(merged_window.height)
    c1 = c0 + int(merged_window.width)
    covered[r0:r1, c0:c1] = True

    assert int(np.count_nonzero(owner_mask & (~covered))) == 0


@pytest.mark.parametrize("clip_mode", ["window", "roi-symlink"])
@pytest.mark.parametrize("forcing_mode", [None, "random_walk", "forcing_persistence"])
def test_leaf_terrain_units_use_parent_slope_and_independent_ids(
    tmp_path: Path, clip_mode: str, forcing_mode: str | None,
) -> None:
    setup = tmp_path / "setup"
    project = setup / "projects" / "project_2022_2023"
    regions = setup / "env" / "subdomains.gpkg"
    regions.parent.mkdir(parents=True)
    (setup / "meteo").mkdir()
    _write_setup_yaml(setup)
    _write_project_yaml(project)
    project_yaml = project / "project_2022_2023.yml"
    project_yaml.write_text(project_yaml.read_text().replace(
        "data_assimilation: {}",
        "data_assimilation:\n  terrain_units: {elevation_band_m: 200, aspect_sectors: 4, slope_classes: true}",
    ))
    if forcing_mode:
        forcing = {
            "interval": "model",
            "air_temperature": {"std_24h": 0.1},
            "dew_point": {"std_24h": 0},
            "precipitation": {"std_24h": 0},
            "shortwave": {"std_24h": 0},
        }
        if forcing_mode == "forcing_persistence":
            forcing = {"precipitation": {"decorrelation_hours": 24}}
        parent = yaml.safe_load(project_yaml.read_text())
        parent["data_assimilation"][forcing_mode] = forcing
        project_yaml.write_text(yaml.safe_dump(parent))
    dem = setup / "grids" / "dem_demo_100.asc"
    _write_dem(dem)
    with rasterio.open(dem, "r+") as src:
        src.write(np.tile(np.array([50, 150, 250, 350], dtype=np.float32), (4, 1)), 1)
    (setup / "meteo" / "stations.csv").write_text("id,x,y,alt\na,50,250,100\nb,350,250,300\n")
    gpd.GeoDataFrame(
        {"id": ["west", "east"]}, geometry=[box(0, 0, 200, 400), box(200, 0, 400, 400)], crs="EPSG:25832",
    ).to_file(regions)
    manifest = prepare_subdomains(setup_dir=setup, project_dir=project, regions_path=regions, clip_mode=clip_mode)
    for sid, lower in [("west", 0), ("east", 200)]:
        leaf = manifest.subdomains[sid]
        leaf_da = yaml.safe_load(leaf.project_yaml.read_text())["data_assimilation"]
        if forcing_mode:
            assert leaf_da["forcing_region_id"] == sid
            assert leaf_da[forcing_mode] == forcing
        else:
            assert "forcing_region_id" not in leaf_da
        folder = leaf.project_dir / "results" / "terrain_units"
        table = pd.read_csv(folder / "terrain_units.csv")
        assert table.unit_id.tolist() == [1, 2]
        assert set(table.elevation_min_m) == {lower}
        assert set(table.slope_class) == {"10to30", "ge30"}
        assert set(table.aspect_sector) == {"W"}
        assert table.cell_count.sum() == 8
        with rasterio.open(folder / "terrain_units.tif") as ids, rasterio.open(leaf.roi_raster_path) as roi:
            assert ids.shape == roi.shape and ids.transform == roi.transform
            assert ids.crs == roi.crs and ids.nodata == 0
            np.testing.assert_array_equal(ids.read(1) > 0, roi.read(1) > 0)
        assert (leaf.project_dir / "results" / "maps" / "terrain_units.png").is_file()
    assert not (project / "results" / "terrain_units").exists()
