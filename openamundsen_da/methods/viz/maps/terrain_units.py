"""Display the prepared cell-to-unit mapping and its terrain-class color key."""

from __future__ import annotations

from colorsys import hls_to_rgb

import numpy as np
import pandas as pd
import rasterio
from matplotlib.colors import ListedColormap, NoNorm
from matplotlib.patches import Rectangle

from openamundsen_da.methods.viz.maps.data import StaticContext
from openamundsen_da.methods.viz.maps.hillshade import grid_extent
from openamundsen_da.methods.viz.maps.layout import axis_height_inches, register_child_axes
from openamundsen_da.methods.viz.maps.theme import _COLORBAR_TICK_SIZE
from openamundsen_da.terrain_units import terrain_unit_paths


# Clockwise compass order. Each cardinal direction keeps its hue in both schemes.
_ASPECT_HUES = {
    "N": 0.60, "NE": 0.50, "E": 0.095, "SE": 0.015,
    "S": 0.87, "SW": 0.27, "W": 0.43, "NW": 0.71,
}
_SLOPE_SATURATIONS = {"lt10": 0.0, "10to30": 0.33, "ge30": 0.78, "all": 0.70}


def _draw_class_key(ax, classes: pd.DataFrame, colors: list[tuple[float, float, float]]) -> None:
    bands = sorted(set(zip(classes.elevation_min_m, classes.elevation_max_m)), reverse=True)
    # A project may use metre-wide bands. Show representative rows at paper size.
    sampled = len(bands) > 32
    if sampled:
        bands = [bands[index] for index in np.linspace(0, len(bands) - 1, 32, dtype=int)]
    present_aspects = set(classes.aspect_sector)
    aspects = [name for name in ("all", *_ASPECT_HUES) if name in present_aspects]
    split_slopes = set(classes.slope_class) != {"all"}
    row_height_in = 1.35 * _COLORBAR_TICK_SIZE / 72
    footer = "Slope   Left 10–<30°   Right ≥30°" if split_slopes and aspects != ["all"] else ""
    rows = len(bands) + 1 + bool(footer) + sampled
    height = rows * row_height_in / axis_height_inches(ax)
    gap = 0.18 / axis_height_inches(ax)
    key = ax.inset_axes([0.0, -gap - height, 1.0, height])
    register_child_axes(ax, key)
    key.set_axis_off()
    # Use the left portion for metre intervals, the remainder for aspect columns.
    left = 0.34
    col_width = (1 - left) / len(aspects)
    key.set(xlim=(0, 1), ylim=(rows, 0))
    text_style = {"va": "center", "fontsize": _COLORBAR_TICK_SIZE}
    key.text(0, 0.5, "Elevation (m)", **text_style)
    pooled_label = "<10°" if split_slopes else "Flat"
    for index, aspect in enumerate(aspects):
        key.text(left + (index + 0.5) * col_width, 0.5, pooled_label if aspect == "all" else aspect,
                 ha="center", **text_style)
    for index, (bottom, top) in enumerate(bands, start=1):
        key.text(0, index + 0.5, f"{bottom:g}–{top:g}", **text_style)

    for unit, color in zip(classes.itertuples(), colors):
        band = (unit.elevation_min_m, unit.elevation_max_m)
        if band not in bands:
            continue
        width = col_width * 0.90
        pos = left + (aspects.index(unit.aspect_sector) + 0.05) * col_width
        if unit.slope_class in {"10to30", "ge30"}:
            width /= 2
            if unit.slope_class == "ge30":
                pos += width
        key.add_patch(Rectangle((pos, bands.index(band) + 1.08), width, 0.84, color=color, linewidth=0))
    if footer:
        key.text(0, len(bands) + 1.55, footer, **text_style)
    if sampled:
        key.text(0, rows - 0.45, "Selected elevation bands shown", **text_style)


def draw_terrain_units(ax, context: StaticContext) -> tuple[object, int]:
    """Draw IDs from the prepared GeoTIFF, using its class lookup for the color key."""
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
    classes = lookup.loc[unit_ids]
    low, high = classes.elevation_min_m.min(), classes.elevation_min_m.max()
    colors = []
    for unit in classes.itertuples():
        fraction = (unit.elevation_min_m - low) / (high - low) if high > low else 0.5
        hue = 0.0 if unit.aspect_sector == "all" else _ASPECT_HUES[unit.aspect_sector]
        saturation = 0.0 if unit.aspect_sector == "all" else _SLOPE_SATURATIONS[unit.slope_class]
        colors.append(hls_to_rgb(hue, 0.28 + 0.52 * fraction, saturation))
    indices = np.ma.masked_all(raster.shape, dtype=np.int32)
    indices[~np.ma.getmaskarray(raster)] = inverse
    cmap = ListedColormap(colors, name="terrain_units")
    image = ax.imshow(
        indices, cmap=cmap, norm=NoNorm(), extent=grid_extent(context),
        origin="upper", interpolation="nearest", zorder=5,
    )
    # Use the model DEM and the actual classification edges on this map.
    dem = np.ma.masked_invalid(np.ma.array(context.dem, mask=np.ma.getmaskarray(raster)))
    edges = np.union1d(classes.elevation_min_m, classes.elevation_max_m)
    if min(dem.shape) >= 2 and dem.count():
        levels = edges[(edges > dem.min()) & (edges < dem.max())]
        if levels.size:
            ax.contour(dem, levels=levels, origin="upper", extent=grid_extent(context),
                       colors="#242424", linewidths=0.36, alpha=0.82, linestyles="solid",
                       corner_mask=False, zorder=6)
    _draw_class_key(ax, classes, colors)
    return image, len(unit_ids)
