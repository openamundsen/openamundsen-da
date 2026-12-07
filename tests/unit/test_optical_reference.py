"""Model-cell FSC, valid-area coverage, and optical reference classification."""

import numpy as np
import pytest
import rasterio
from rasterio.transform import from_origin
from ruamel.yaml import YAML

from openamundsen_da.benchmark.optical_reference import (
    classify_reference,
    optical_reference_fields,
    parse_optical_reference,
    read_optical_reference,
)


def test_optical_reference_project_configuration(tmp_path):
    project = tmp_path / "projects" / "winter"
    project.mkdir(parents=True)
    path = project / "winter.yml"
    for document in ("{}", "data_assimilation: null", "data_assimilation: {benchmark: null}",
                     "data_assimilation: {benchmark: {plots: true}}"):
        path.write_text(document)
        assert read_optical_reference(project) is None
    reference = {
        "primary_fsc_percent": 12.5, "sensitivity_fsc_percent": [90, 50],
        "min_valid_area_percent": 75, "sensitivity_valid_area_percent": [100],
    }
    YAML().dump({"data_assimilation": {"benchmark": {"optical_reference": reference}}}, path)
    settings = read_optical_reference(project)
    assert settings.fsc_thresholds == (12.5, 90, 50)
    assert settings.coverage_thresholds == (75, 100)
    for key in ("sensitivity_fsc_percent", "sensitivity_valid_area_percent"):
        del reference[key]
    primary_only = parse_optical_reference({"optical_reference": reference})
    assert primary_only.fsc_thresholds == (12.5,)
    assert primary_only.coverage_thresholds == (75,)


@pytest.mark.parametrize(("key", "value"), [
    ("primary_fsc_percent", None), ("primary_fsc_percent", True),
    ("primary_fsc_percent", -1), ("min_valid_area_percent", 101),
    ("min_valid_area_percent", float("nan")), ("sensitivity_fsc_percent", 50),
    ("sensitivity_fsc_percent", [float("inf")]), ("sensitivity_fsc_percent", [10]),
    ("sensitivity_valid_area_percent", [90, 90]), ("sensitivity_valid_percent", [100]),
])
def test_optical_reference_rejects_invalid_settings(key, value):
    reference = {"primary_fsc_percent": 10, "min_valid_area_percent": 75, key: value}
    with pytest.raises(ValueError, match=key):
        parse_optical_reference({"optical_reference": reference})


def test_classification_includes_threshold_and_roundoff_but_excludes_real_coverage_gap():
    fsc = np.array([10, 9.99, 90, np.nan, 50, 50, 50, 50])
    coverage = np.array([100, 100, 100 - 5e-13, 100, 99.99999, 75, 0, np.nan])
    full = classify_reference(fsc, coverage, fsc_threshold=10, coverage_threshold=100)
    np.testing.assert_equal(full, [1, 0, 1, np.nan, np.nan, np.nan, np.nan, np.nan])
    partial = classify_reference(fsc, coverage, fsc_threshold=50, coverage_threshold=75)
    np.testing.assert_equal(partial, [0, 0, 1, np.nan, 1, 1, np.nan, np.nan])
    no_minimum = classify_reference(fsc, coverage, fsc_threshold=0, coverage_threshold=0)
    assert np.isnan(no_minimum[-2])
    with pytest.raises(ValueError, match="same shape"):
        classify_reference(fsc, coverage[:-1], fsc_threshold=10, coverage_threshold=75)


def _raster(path, row, transform):
    data = np.array([row], dtype="uint8")
    with rasterio.open(
        path, "w", driver="AAIGrid" if path.suffix == ".asc" else "GTiff",
        width=data.shape[1], height=1, count=1, dtype=data.dtype,
        transform=transform, crs="EPSG:25832", nodata=255,
    ) as dst:
        dst.write(data, 1)


def test_reference_fields_use_valid_overlap_area_and_exclude_masked_cells(tmp_path):
    project = tmp_path / "projects" / "winter"
    project.mkdir(parents=True)
    YAML().dump({"domain": "demo", "resolution": 100, "crs": "EPSG:25832"}, tmp_path / "demo.yml")
    YAML().dump({
        "obs": {"snowcover": {"dir": "obs", "classes": {
            "valid": list(range(101)), "cloud": [205], "water": [210], "nodata": [255],
        }}},
        "data_assimilation": {"landcover_mask": {"enabled": True, "classes_to_exclude": [8]}},
    }, project / "winter.yml")
    grids = tmp_path / "grids"
    grids.mkdir()
    transform = from_origin(0, 100, 100, 100)
    _raster(grids / "dem_demo_100.tif", [1, 1, 1, 1, 1, 255], transform)
    _raster(grids / "roi_demo_100.asc", [1, 1, 1, 1, 0, 1], transform)
    _raster(grids / "lc_demo_100.asc", [1, 1, 1, 8, 1, 1], transform)
    obs = tmp_path / "obs"
    obs.mkdir()
    # Pixel widths in the first model cell are 50 m for FSC 10 and 25 m for FSC 70.
    _raster(obs / "scene.tif", [10, 70, 205, 210, 255, 205, 100, 100, 100, 100, 100, 100],
            from_origin(25, 100, 50, 100))
    fsc, coverage = optical_reference_fields(setup_dir=tmp_path, project_dir=project, source="scene.tif")
    np.testing.assert_allclose(fsc, [[30, 70, np.nan, np.nan, np.nan, np.nan]])
    np.testing.assert_allclose(coverage, [[75, 25, np.nan, np.nan, np.nan, np.nan]])
    # FSC is 30% in the only cell that meets the 75% coverage requirement.
    reference = classify_reference(fsc, coverage, fsc_threshold=50, coverage_threshold=75)
    np.testing.assert_equal(reference, [[0, np.nan, np.nan, np.nan, np.nan, np.nan]])
