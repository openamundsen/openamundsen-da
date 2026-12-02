"""Cell-to-unit mapping on the active openAMUNDSEN grid."""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd
import rasterio

from openamundsen_da.manifests import sha256_file
from openamundsen_da.util.roi_grid import SetupGridSpec, read_setup_roi


@dataclass(frozen=True)
class SlopeClass:
    min_deg: float
    pool_aspects: bool


_DEFAULT_SLOPE_CLASSES = (SlopeClass(0, True), SlopeClass(10, False), SlopeClass(30, False))


@dataclass(frozen=True)
class TerrainUnitConfig:
    elevation_band_m: int
    aspect_sectors: int
    slope_classes: bool | tuple[SlopeClass, ...]

    @property
    def slope_bands(self) -> tuple[SlopeClass, ...]:
        if self.slope_classes is True:
            return _DEFAULT_SLOPE_CLASSES
        if self.slope_classes is False:
            return (SlopeClass(0, False),)
        return self.slope_classes

    def slope_labels(self, *, display: bool = False) -> list[str]:
        bands = self.slope_bands
        labels = []
        for i, band in enumerate(bands):
            low = str(band.min_deg).removesuffix(".0")
            if len(bands) == 1:
                label = "all slopes" if display else "all"
            elif i == len(bands) - 1:
                label = f"≥{low}°" if display else f"ge{low}"
            else:
                high = str(bands[i + 1].min_deg).removesuffix(".0")
                if i == 0:
                    label = f"<{high}°" if display else f"lt{high}"
                else:
                    label = f"{low}–<{high}°" if display else f"{low}to{high}"
            if display and band.pool_aspects:
                label += " (aspects pooled)"
            labels.append(label)
        return labels

    @property
    def compass_sectors(self) -> tuple[str, ...]:
        return ("N", "NE", "E", "SE", "S", "SW", "W", "NW")[::8 // self.aspect_sectors]


def terrain_unit_config(da: dict) -> TerrainUnitConfig | None:
    """Read the optional, fully specified project terrain-unit configuration."""
    if "terrain_units" not in da:
        return None
    section = da["terrain_units"]
    keys = {"elevation_band_m", "aspect_sectors", "slope_classes"}
    if not isinstance(section, dict) or set(section) != keys:
        raise ValueError(
            "data_assimilation.terrain_units requires exactly elevation_band_m, aspect_sectors and slope_classes"
        )
    width = section["elevation_band_m"]
    sectors = section["aspect_sectors"]
    if type(width) is not int or width < 1:
        raise ValueError("terrain_units.elevation_band_m must be a positive integer")
    if type(sectors) is not int or sectors not in (4, 8):
        raise ValueError("terrain_units.aspect_sectors must be 4 or 8")
    return TerrainUnitConfig(width, sectors, _parse_slope_classes(section["slope_classes"]))


def _parse_slope_classes(value: object) -> bool | tuple[SlopeClass, ...]:
    if isinstance(value, bool):
        return value
    key = "terrain_units.slope_classes"
    if not isinstance(value, list) or not value:
        raise ValueError(f"{key} must be a boolean or a nonempty list of slope classes")
    bands = []
    for i, entry in enumerate(value):
        if not isinstance(entry, dict) or set(entry) != {"min_deg", "pool_aspects"}:
            raise ValueError(f"{key}[{i}] requires min_deg and pool_aspects")
        low, pool = entry["min_deg"], entry["pool_aspects"]
        if type(low) not in (int, float) or not 0 <= low < 90:
            raise ValueError(f"{key}[{i}].min_deg must be a number from 0 to less than 90")
        if (i == 0 and low != 0) or (i > 0 and low <= bands[-1].min_deg):
            raise ValueError(f"{key} lower bounds must start at 0 and increase strictly")
        if not isinstance(pool, bool):
            raise ValueError(f"{key}[{i}].pool_aspects must be a boolean")
        bands.append(SlopeClass(low, pool))
    return tuple(bands)


def terrain_unit_paths(project_dir: Path) -> tuple[Path, Path]:
    """Return the cell ID raster and its class lookup for one project."""
    folder = project_dir / "results" / "terrain_units"
    return folder / "terrain_units.tif", folder / "terrain_units.csv"


def read_terrain_unit_grid(project_dir: Path) -> np.ndarray:
    """Load the integer mapping produced during project preparation."""
    path, _ = terrain_unit_paths(project_dir)
    with rasterio.open(path) as src:
        grid = src.read(1)
        if src.count != 1 or grid.dtype.kind not in "iu" or src.nodata != 0:
            raise ValueError(f"Invalid prepared terrain-unit grid: {path}")
    if np.any(grid < 0) or not np.any(grid > 0):
        raise ValueError(f"No valid terrain-unit mapping in {path}")
    return grid


def terrain_input_inventory(setup_dir: Path) -> list[dict]:
    """Fingerprint the DEM, its raster metadata and the effective model ROI."""
    roi, spec = read_setup_roi(setup_dir)
    records = []
    with rasterio.open(spec.dem_path) as src:
        for name in sorted(src.files):
            path = Path(name)
            entry = {
                "path": path.relative_to(setup_dir).as_posix(),
                "size": path.stat().st_size,
                "sha256": sha256_file(path),
            }
            if path == spec.dem_path:
                # A vector and its rasterized equivalent define the same membership.
                entry["active_cell_mask_sha256"] = hashlib.sha256(roi.tobytes()).hexdigest()
            records.append(entry)
    return records


def classify_terrain_units(
    elevation: np.ndarray, slope: np.ndarray, aspect: np.ndarray, roi: np.ndarray, config: TerrainUnitConfig,
) -> tuple[np.ndarray, pd.DataFrame]:
    """Assign positive local IDs to the occupied elevation, slope and aspect classes."""
    heights, angles, directions = elevation[roi], slope[roi], aspect[roi]
    if not heights.size or not np.isfinite(heights).all() or not np.isfinite(angles).all():
        raise ValueError("Terrain units require finite elevation and slope at every active cell")
    bands = config.slope_bands
    inclination = np.digitize(angles, [band.min_deg for band in bands[1:]])
    pooled = (angles == 0) | np.array([band.pool_aspects for band in bands])[inclination]
    if not np.isfinite(directions[~pooled]).all():
        raise ValueError("Terrain units require finite aspect in directional classes")
    band = np.floor(heights / config.elevation_band_m).astype(np.int64) * config.elevation_band_m
    sector = np.full_like(band, -1)
    degrees = 360 / config.aspect_sectors
    sector[~pooled] = np.floor((directions[~pooled] + degrees / 2) / degrees) % config.aspect_sectors
    classes, inverse, counts = np.unique(
        np.column_stack((band, inclination, sector)), axis=0, return_inverse=True, return_counts=True,
    )
    unit_grid = np.zeros(roi.shape, dtype=np.int32)
    unit_grid[roi] = inverse.reshape(-1) + 1
    compass = config.compass_sectors
    slopes = config.slope_labels()
    table = pd.DataFrame({
        "unit_id": np.arange(1, len(classes) + 1),
        "elevation_min_m": classes[:, 0],
        "elevation_max_m": classes[:, 0] + config.elevation_band_m,
        "slope_class": [slopes[s] for s in classes[:, 1]],
        "aspect_sector": ["all" if a == -1 else compass[a] for a in classes[:, 2]],
        "cell_count": counts,
    })
    return unit_grid, table


def terrain_attributes(spec: SetupGridSpec) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Calculate Horn slope and aspect from the full, unmasked model DEM."""
    from openamundsen.terrain import slope_aspect

    with rasterio.open(spec.dem_path) as src:
        elevation = src.read(1, masked=True, out_dtype="float64").filled(np.nan)
        crs = rasterio.crs.CRS.from_user_input(spec.crs) if spec.crs else None
        if crs is None or (src.crs is not None and src.crs != crs):
            raise ValueError("Terrain units require a consistent setup and DEM CRS")
    resolution = float(spec.resolution)
    if resolution <= 0 or not np.allclose(
        (spec.transform.a, spec.transform.b, spec.transform.d, spec.transform.e),
        (resolution, 0, 0, -resolution), rtol=0, atol=1e-7,
    ) or not crs.is_projected or not np.isclose(crs.linear_units_factor[1], 1):
        raise ValueError("Terrain units require a north-up square metre grid matching the setup resolution")
    slope, aspect = slope_aspect(elevation, resolution)
    return elevation, slope, aspect


def prepare_terrain_units(
    setup_dir: Path, project_dir: Path, config: TerrainUnitConfig,
    *, attributes: tuple[np.ndarray, np.ndarray, np.ndarray] | None = None,
) -> tuple[Path, Path, Path]:
    """Write the project-local ID raster, class lookup and preparation map."""
    from openamundsen_da.methods.viz.maps.runner import render_prepared_terrain_map

    roi, spec = read_setup_roi(setup_dir)
    if attributes is None:
        attributes = terrain_attributes(spec)
    # openAMUNDSEN removes cells without a DEM value from the simulation ROI.
    active = roi & np.isfinite(attributes[0])
    cells, table = classify_terrain_units(*attributes, active, config)
    raster, lookup = terrain_unit_paths(project_dir)
    raster.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=raster.parent) as temp:
        staged = Path(temp) / raster.name
        staged_lookup = Path(temp) / lookup.name
        with rasterio.open(
            staged, "w", driver="GTiff", width=spec.cols, height=spec.rows,
            count=1, dtype="int32", nodata=0, crs=spec.crs, transform=spec.transform, compress="deflate",
        ) as dst:
            dst.write(cells, 1)
        table.to_csv(staged_lookup, index=False)
        staged.replace(raster)
        staged_lookup.replace(lookup)
    return raster, lookup, render_prepared_terrain_map(project_dir)
