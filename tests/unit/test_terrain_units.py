import numpy as np
import pytest

from openamundsen_da.terrain_units import TerrainUnitConfig, classify_terrain_units, terrain_unit_config


def test_terrain_units_group_disconnected_patches_and_include_boundaries() -> None:
    heights = np.array([[199, 199, 199, 200], [200, 200, 200, 200], [-1, -1, 200, 200]])
    slopes = np.array([[9.9, 30, 0, 10], [10, 29.9, 30, 30], [9, 9, 10, 10]])
    aspects = np.array([[0, 0, np.nan, 45], [315, 314.9, 135, 225], [180, 270, 44.9, 360]])
    roi = np.ones(heights.shape, dtype=bool)
    roi[0, 1] = False
    ids, table = classify_terrain_units(heights, slopes, aspects, roi, TerrainUnitConfig(200, 4, True))
    np.testing.assert_array_equal(ids, [[2, 0, 2, 4], [3, 5, 6, 7], [1, 1, 3, 3]])
    assert table.unit_id.tolist() == list(range(1, 8))
    assert table.elevation_min_m.tolist() == [-200, 0, 200, 200, 200, 200, 200]
    assert table.elevation_max_m.tolist() == [0, 200, 400, 400, 400, 400, 400]
    assert table.slope_class.tolist() == ["lt10", "lt10", "10to30", "10to30", "10to30", "ge30", "ge30"]
    assert table.aspect_sector.tolist() == ["all", "all", "N", "E", "W", "S", "W"]
    np.testing.assert_array_equal(table.cell_count, np.bincount(ids[roi])[1:])


def test_terrain_units_without_slope_classes_use_eight_centered_sectors() -> None:
    slopes = np.array([[0, 5, 15, 35, 5]])
    aspects = np.array([[np.nan, 22.5, 67.49, 67.5, 337.5]])
    ids, table = classify_terrain_units(
        np.full_like(slopes, 100), slopes, aspects, np.ones_like(slopes, dtype=bool), TerrainUnitConfig(100, 8, False),
    )
    assert table.aspect_sector.tolist() == ["all", "N", "NE", "E"]
    assert set(table.slope_class) == {"all"}
    np.testing.assert_array_equal(ids, [[1, 3, 3, 4, 2]])


@pytest.mark.parametrize(("key", "value"), [
    ("elevation_band_m", True), ("elevation_band_m", 0), ("elevation_band_m", 10.4),
    ("aspect_sectors", 3), ("aspect_sectors", "4"), ("slope_classes", "false"), ("extra", 1),
])
def test_terrain_units_require_explicit_valid_configuration(key: str, value: object) -> None:
    section = {"elevation_band_m": 200, "aspect_sectors": 4, "slope_classes": True, key: value}
    with pytest.raises(ValueError, match="terrain_units"):
        terrain_unit_config({"terrain_units": section})
    assert terrain_unit_config({}) is None
    with pytest.raises(ValueError, match="requires exactly"):
        terrain_unit_config({"terrain_units": {}})
