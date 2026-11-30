"""Display the prepared cell-to-unit mapping."""

from __future__ import annotations

from colorsys import hls_to_rgb

import numpy as np
import pandas as pd
import rasterio
from matplotlib.colors import ListedColormap, NoNorm

from openamundsen_da.methods.viz.maps.data import StaticContext
from openamundsen_da.methods.viz.maps.hillshade import grid_extent
from openamundsen_da.io.paths import find_project_yaml
from openamundsen_da.methods.viz.maps.theme import _COLORBAR_TICK_SIZE
from openamundsen_da.terrain_units import terrain_unit_config, terrain_unit_paths
from openamundsen_da.util.yaml_utils import read_yaml_mapping


def _unit_color(unit_id: int) -> tuple[float, float, float]:
    """Space successive ID hues by the golden angle and vary tone reproducibly."""
    hue = (unit_id * 0.3819660112501051) % 1
    rng = np.random.default_rng(unit_id)
    return hls_to_rgb(hue, rng.uniform(0.37, 0.70), rng.uniform(0.60, 0.88))


def draw_terrain_units(ax, context: StaticContext) -> tuple[object, int]:
    """Draw IDs from the prepared GeoTIFF, checking IDs against the class lookup."""
    raster_path, lookup_path = terrain_unit_paths(context.project_dir)
    with rasterio.open(raster_path) as src:
        if (src.shape != context.roi_mask.shape or src.transform != context.spec.transform
                or src.crs != context.spec.crs):
            raise ValueError(f"Terrain-unit raster does not match the model grid: {raster_path}")
        raster = src.read(1, masked=True)
    unit_ids, inverse = np.unique(raster.compressed(), return_inverse=True)
    if not len(unit_ids):
        raise ValueError(f"Terrain-unit raster contains no active cells: {raster_path}")
    lookup = pd.read_csv(lookup_path).set_index("unit_id", verify_integrity=True)
    missing = set(unit_ids) - set(lookup.index)
    if missing:
        raise ValueError(f"Terrain-unit lookup lacks raster IDs {sorted(missing)}: {lookup_path}")
    colors = [_unit_color(int(unit_id)) for unit_id in unit_ids]
    indices = np.ma.masked_all(raster.shape, dtype=np.int32)
    indices[~np.ma.getmaskarray(raster)] = inverse
    cmap = ListedColormap(colors, name="terrain_units")
    image = ax.imshow(
        indices, cmap=cmap, norm=NoNorm(), extent=grid_extent(context),
        origin="upper", interpolation="nearest", alpha=1.0, zorder=5,
    )
    project = read_yaml_mapping(find_project_yaml(context.project_dir))
    config = terrain_unit_config(project.get("data_assimilation", {}))
    if config is not None:
        slopes = "<10° (aspects pooled), 10–<30°, ≥30°" if config.slope_classes else "none"
        footer = ax.set_xlabel(
            f"Elevation bands: {config.elevation_band_m} m\n"
            f"Slope classes: {slopes}",
            fontsize=_COLORBAR_TICK_SIZE, labelpad=3, loc="left", multialignment="left",
        )
        ax.annotate(
            f"Aspect sectors: {' '.join(config.compass_sectors)}",
            xy=(1, 1), xycoords=("axes fraction", footer),
            ha="right", va="top", fontsize=_COLORBAR_TICK_SIZE, annotation_clip=False,
        )
    return image, len(unit_ids)
