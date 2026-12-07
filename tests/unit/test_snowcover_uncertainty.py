from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

import geopandas as gpd
import numpy as np
import pytest
import xarray as xr
from pyproj import CRS
from ruamel.yaml import YAML
from shapely.geometry import box

from openamundsen_da.observer.snowcover import (
    SnowcoverClasses,
    _build_stats_row,
    _load_uncertainty_ingest_config,
    _normalize_netcdf_times,
    summarize_snowcover_directory,
)
from openamundsen_da.util.landcover_mask import LandcoverMaskConfig


def _write_project_yaml(project_dir: Path, payload: dict) -> None:
    project_dir.mkdir(parents=True, exist_ok=True)
    yml = project_dir / f"{project_dir.name}.yml"
    y = YAML()
    with yml.open("w", encoding="utf-8") as f:
        y.dump(payload, f)


def _write_eurac_style_scf_netcdf(path: Path) -> None:
    ds = xr.Dataset(
        {
            "fsc": (
                ("band", "y", "x"),
                np.array([[[0, 100, 50, 24.75, 50 + 2**-20, 99.75], [205, 210, 255, np.nan, -0.25, 100 + 2**-20]]]),
            ),
            "uncertainty": (
                ("band", "y", "x"),
                np.array(
                    [[[10.12345, 40.98765, 20.0, 35.0, 23.0, 45.0], [99.0] * 6]],
                    dtype=np.float32,
                ),
            ),
        },
        coords={
            "band": [1],
            "x": np.arange(6) + 0.5,
            "y": np.array([1.5, 0.5], dtype=np.float32),
            "time": [np.datetime64("2024-04-01T00:00:00")],
        },
    )
    ds["spatial_ref"] = xr.DataArray(0)
    ds["spatial_ref"].attrs["crs_wkt"] = CRS.from_epsg(4326).to_wkt()
    ds["spatial_ref"].attrs["spatial_ref"] = CRS.from_epsg(4326).to_wkt()
    path.parent.mkdir(parents=True, exist_ok=True)
    # The stored fill code of 50 also occurs as a valid decoded percentage.
    ds.to_netcdf(path, encoding={"fsc": {
        "dtype": "int32", "scale_factor": 2.0**-20, "add_offset": 100.0, "_FillValue": 50,
    }})


class SnowcoverUncertaintyTests(unittest.TestCase):
    def test_ingest_config_requires_netcdf_variables(self):
        with tempfile.TemporaryDirectory() as tmp:
            project_dir = Path(tmp) / "setup" / "projects" / "project_2024_2025"
            _write_project_yaml(
                project_dir,
                {
                    "data_assimilation": {
                        "uncertainty": {
                            "scf": {
                                "enabled": True,
                                "ingest": {"uncertainty_variable": "uncertainty", "time_variable": "time"},
                            }
                        }
                    }
                },
            )
            with self.assertRaises(ValueError) as ctx:
                _load_uncertainty_ingest_config(project_dir)
            self.assertIn("scf_variable", str(ctx.exception))

    def test_ingest_config_reads_variable_names(self):
        with tempfile.TemporaryDirectory() as tmp:
            project_dir = Path(tmp) / "setup" / "projects" / "project_2024_2025"
            _write_project_yaml(
                project_dir,
                {
                    "data_assimilation": {
                        "uncertainty": {
                            "scf": {
                                "enabled": True,
                                "ingest": {
                                    "scf_variable": "fsc",
                                    "uncertainty_variable": "uncertainty",
                                    "time_variable": "time",
                                },
                            }
                        }
                    }
                },
            )
            cfg = _load_uncertainty_ingest_config(project_dir)
            self.assertTrue(cfg.enabled)
            self.assertEqual(cfg.scf_variable, "fsc")
            self.assertEqual(cfg.uncertainty_variable, "uncertainty")
            self.assertEqual(cfg.time_variable, "time")
            self.assertEqual(cfg.uncertainty_source, "product")
            self.assertIsNone(cfg.internal_config)

    def test_ingest_config_reads_internal_uncertainty_source(self):
        with tempfile.TemporaryDirectory() as tmp:
            project_dir = Path(tmp) / "setup" / "projects" / "project_2024_2025"
            _write_project_yaml(
                project_dir,
                {
                    "obs": {
                        "snowcover": {
                            "dir": "obs/snowcover",
                            "product_tag": "SNOWCOVER",
                            "classes": {
                                "valid": [0, 50, 100],
                                "cloud": [205],
                                "water": [210],
                                "nodata": [255],
                            },
                        }
                    },
                    "data_assimilation": {
                        "uncertainty": {
                            "scf": {
                                "enabled": True,
                                "ingest": {
                                    "scf_variable": "fsc",
                                    "time_variable": "time",
                                    "uncertainty_source": "internal",
                                },
                                "u_min": 5.0,
                                "u_max": 20.0,
                                "penalties": [
                                    {
                                        "name": "forest",
                                        "source": "landcover",
                                        "classes": [8, 9, 10, 11, 12],
                                        "penalty": 20.0,
                                    }
                                ],
                            }
                        }
                    },
                },
            )

            cfg = _load_uncertainty_ingest_config(project_dir)

            self.assertTrue(cfg.enabled)
            self.assertEqual(cfg.scf_variable, "fsc")
            self.assertIsNone(cfg.uncertainty_variable)
            self.assertEqual(cfg.time_variable, "time")
            self.assertEqual(cfg.uncertainty_source, "internal")
            self.assertIsNotNone(cfg.internal_config)
            assert cfg.internal_config is not None
            self.assertAlmostEqual(cfg.internal_config.u_min, 5.0, places=6)
            self.assertAlmostEqual(cfg.internal_config.u_max, 20.0, places=6)
            self.assertEqual(cfg.internal_config.penalties[0].classes, (8, 9, 10, 11, 12))

    def test_ingest_config_internal_rejects_product_uncertainty_variable(self):
        with tempfile.TemporaryDirectory() as tmp:
            project_dir = Path(tmp) / "setup" / "projects" / "project_2024_2025"
            _write_project_yaml(
                project_dir,
                {
                    "obs": {
                        "snowcover": {
                            "dir": "obs/snowcover",
                            "classes": {
                                "valid": [0, 50, 100],
                                "cloud": [205],
                                "water": [],
                                "nodata": [],
                            },
                        }
                    },
                    "data_assimilation": {
                        "uncertainty": {
                            "scf": {
                                "enabled": True,
                                "ingest": {
                                    "scf_variable": "fsc",
                                    "uncertainty_variable": "uncertainty",
                                    "time_variable": "time",
                                    "uncertainty_source": "internal",
                                },
                                "u_min": 5.0,
                                "u_max": 20.0,
                                "penalties": [
                                    {"source": "fsc", "classes": [50], "penalty": 20.0},
                                ],
                            }
                        }
                    },
                },
            )

            with self.assertRaises(ValueError) as ctx:
                _load_uncertainty_ingest_config(project_dir)
            self.assertIn("uncertainty_variable must not be set", str(ctx.exception))

    def test_duplicate_netcdf_days_raise(self):
        with self.assertRaises(ValueError) as ctx:
            _normalize_netcdf_times(
                ["2024-04-01T01:00:00Z", "2024-04-01T23:00:00Z"],
                source_name="obs.nc",
            )
        self.assertIn("multiple timesteps map to the same day", str(ctx.exception))

    def test_cloud_pixels_are_excluded_from_uncertainty_aggregation(self):
        classes = SnowcoverClasses(
            valid=[0, 50, 100],
            cloud=[205],
            water=[],
            nodata=[],
        )
        data = np.array([[50, 205], [0, 100]], dtype=np.float32)
        mask = np.zeros_like(data, dtype=bool)
        unc = np.array([[60, 99], [10, 20]], dtype=np.float32)
        unc_mask = np.zeros_like(data, dtype=bool)

        row = _build_stats_row(
            date_key="2024-04-01",
            region_id="roi",
            tile="UNKNOWN",
            source_name="test",
            data=data,
            mask=mask,
            nodata=None,
            roi_mask=np.ones_like(data, dtype=bool),
            source_mask=np.zeros_like(data, dtype=bool),
            classes=classes,
            unc_data=unc,
            unc_mask=unc_mask,
            unc_nodata=None,
            require_uncertainty=True,
        )
        self.assertIsNotNone(row)
        assert row is not None
        self.assertEqual(row["n_valid"], 3)
        self.assertEqual(row["n_cloud"], 1)
        self.assertEqual(row["n_invalid"], 1)
        self.assertAlmostEqual(float(row["invalid_fraction"]), 0.25, places=6)
        self.assertAlmostEqual(float(row["unc_mean"]), 30.0, places=6)
        self.assertEqual(int(row["unc_n_valid"]), 3)

    def test_invalid_fraction_counts_nan_nodata_pixels(self):
        classes = SnowcoverClasses(
            valid=[0, 50, 100],
            cloud=[205],
            water=[210],
            nodata=[255],
        )
        data = np.array([[50, np.nan], [255, 100]], dtype=np.float32)
        mask = np.zeros_like(data, dtype=bool)

        row = _build_stats_row(
            date_key="2024-04-01",
            region_id="roi",
            tile="UNKNOWN",
            source_name="test",
            data=data,
            mask=mask,
            nodata=np.nan,
            roi_mask=np.ones_like(data, dtype=bool),
            source_mask=np.zeros_like(data, dtype=bool),
            classes=classes,
            require_uncertainty=False,
        )

        self.assertIsNotNone(row)
        assert row is not None
        self.assertEqual(row["n_valid"], 2)
        self.assertEqual(row["n_cloud"], 0)
        self.assertEqual(row["n_invalid"], 2)
        self.assertAlmostEqual(float(row["cloud_fraction"]), 0.0, places=6)
        self.assertAlmostEqual(float(row["invalid_fraction"]), 0.5, places=6)

    def test_out_of_range_uncertainty_raises(self):
        classes = SnowcoverClasses(
            valid=[0, 50, 100],
            cloud=[205],
            water=[],
            nodata=[],
        )
        data = np.array([[50, 205], [0, 100]], dtype=np.float32)
        mask = np.zeros_like(data, dtype=bool)
        unc = np.array([[120, 99], [10, 20]], dtype=np.float32)
        unc_mask = np.zeros_like(data, dtype=bool)

        with self.assertRaises(ValueError) as ctx:
            _build_stats_row(
                date_key="2024-04-01",
                region_id="roi",
                tile="UNKNOWN",
                source_name="test",
                data=data,
                mask=mask,
                nodata=None,
                roi_mask=np.ones_like(data, dtype=bool),
                source_mask=np.zeros_like(data, dtype=bool),
                classes=classes,
                unc_data=unc,
                unc_mask=unc_mask,
                unc_nodata=None,
                require_uncertainty=True,
            )
        self.assertIn("out of [0,100]", str(ctx.exception))


@pytest.mark.parametrize(
    ("valid_classes", "source", "valid_fsc", "valid_uncertainties"),
    [
        (list(range(101)), "product", [0, 100, 50, 24.75, 50 + 2**-20, 99.75],
         [10.12345, 40.98765, 20, 35, 23, 45]),
        ([0, 50, 100], "product", [0, 100, 50], [10.12345, 40.98765, 20]),
        (list(range(101)), "internal", [0, 100, 50, 24.75, 50 + 2**-20, 99.75],
         [0, 0, 57, 24.75, 50 - 2**-20, 0.25]),
    ],
    ids=["continuous-product", "discrete-product", "continuous-internal"],
)
def test_summarize_packed_scf_and_uncertainty(tmp_path, valid_classes, source, valid_fsc, valid_uncertainties):
    project = tmp_path / "projects" / "project_2024_2025"
    input_dir = tmp_path / "obs" / "snowcover"
    ingest = {"scf_variable": "fsc", "time_variable": "time", "uncertainty_source": source}
    uncertainty = {"enabled": True, "ingest": ingest}
    if source == "product":
        ingest["uncertainty_variable"] = "uncertainty"
    else:
        uncertainty.update(u_min=0, u_max=50, penalties=[{"source": "fsc", "classes": [50], "penalty": 7}])
    _write_project_yaml(project, {
        "obs": {"snowcover": {
            "dir": "obs/snowcover", "product_tag": "SNOWCOVER",
            "classes": {"valid": valid_classes, "cloud": [205], "water": [210], "nodata": [255]},
        }},
        "data_assimilation": {"uncertainty": {"scf": uncertainty}},
    })
    roi = tmp_path / "roi.gpkg"
    gpd.GeoDataFrame({"id": [1]}, geometry=[box(0, 0, 6, 2)], crs="EPSG:4326").to_file(roi)
    scene = input_dir / "SnowFLAKES_20240401_v3_eurac.nc"
    _write_eurac_style_scf_netcdf(scene)
    summaries = tmp_path / "obs" / "summaries"
    outputs = summarize_snowcover_directory(
        setup_dir=tmp_path, input_dir=input_dir, aoi=roi, project_label=project.name, output_root=summaries,
        landcover_cfg=LandcoverMaskConfig(enabled=False, path=None, classes=(), project_crs=CRS.from_epsg(4326)),
    )

    assert outputs == [scene]
    row = np.genfromtxt(summaries / project.name / "scf_summary.csv", delimiter=",", names=True,
                        dtype=None, encoding="utf-8")
    valid_count = len(valid_fsc)
    assert row["n_valid"] == row["unc_n_valid"] == valid_count
    assert row["n_cloud"] == 1
    assert row["n_invalid"] == 12 - valid_count
    assert row["cloud_fraction"] == pytest.approx(1 / (valid_count + 1))
    assert row["invalid_fraction"] == pytest.approx(1 - valid_count / 12)
    assert row["scf"] == pytest.approx(np.mean(valid_fsc) / 100)
    assert row["unc_mean"] == pytest.approx(np.mean(valid_uncertainties), abs=1e-6)
    assert row["unc_min"] == round(min(valid_uncertainties), 3)
    assert row["unc_max"] == round(max(valid_uncertainties), 3)
    assert row["source"] == f"{scene.name}@2024-04-01T00:00:00Z"


def test_packed_netcdf_tiles_without_uncertainty_keep_fractional_snow_area(tmp_path):
    project = tmp_path / "projects" / "demo"
    _write_project_yaml(project, {
        "obs": {"snowcover": {"product_tag": "TEST", "classes": {
            "valid": list(range(101)), "cloud": [205], "water": [210], "nodata": [255],
        }}},
        "data_assimilation": {},
    })
    obs = tmp_path / "obs"
    obs.mkdir()
    roi = tmp_path / "roi.gpkg"
    crs = CRS.from_epsg(25832)
    gpd.GeoDataFrame({"id": [1]}, geometry=[box(0, 0, 4, 2)], crs=crs).to_file(roi)
    # The first tile's out-of-range value would round to 100 in float32.
    tiles = [("T32TPT", 0, [[100 + 2**-20, 66.25], [0.25, 50.25]]),
             ("T32TQT", 2, [[40.25, 205], [np.nan, 210]])]
    for tile, left, values in tiles:
        ds = xr.Dataset({"fsc": (("y", "x"), values)}, coords={"x": [left + 0.5, left + 1.5], "y": [1.5, 0.5]})
        ds["crs"] = xr.DataArray(0, attrs={"spatial_ref": crs.to_wkt(), "GeoTransform": f"{left} 1 0 2 0 -1"})
        ds["fsc"].attrs["grid_mapping"] = "crs"
        ds.to_netcdf(obs / f"{tile}_20240401.nc", encoding={"fsc": {
            "dtype": "int32", "scale_factor": 2.0**-20, "add_offset": 100.0, "_FillValue": 50,
        }})

    summaries = tmp_path / "summaries"
    outputs = summarize_snowcover_directory(
        setup_dir=tmp_path, input_dir=obs, aoi=roi, project_label=project.name, output_root=summaries,
        landcover_cfg=LandcoverMaskConfig(enabled=False, path=None, classes=(), project_crs=crs),
    )

    assert len(outputs) == 2
    row = np.genfromtxt(summaries / project.name / "scf_summary.csv", delimiter=",", names=True,
                        dtype=None, encoding="utf-8")
    assert row["n_valid"] == 4
    assert row["n_invalid"] == 4
    assert row["n_cloud"] == 1
    assert row["scf"] == pytest.approx((66.25 + 0.25 + 50.25 + 40.25) / 400)
    assert row["n_snow"] == 2


if __name__ == "__main__":
    unittest.main()
