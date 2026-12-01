"""Conservative intersection of satellite pixel footprints with eligible model cells."""

from dataclasses import dataclass

import numpy as np
from pyproj import CRS, Transformer
import shapely


def _pixel_polygons(rows, cols, transform, transformer=None):
    """Build pixel footprints in model coordinates from the affine pixel corners."""
    corners = np.array([[0, 0], [1, 0], [1, 1], [0, 1], [0, 0]])
    x, y = transform * (cols[:, None] + corners[:, 0], rows[:, None] + corners[:, 1])
    if transformer is not None:
        x, y = transformer.transform(x, y)
    return shapely.polygons(np.stack([x, y], axis=-1))


@dataclass
class FractionFootprint:
    """Area integrals per model cell, measured in the projected model CRS (m²)."""

    cell_area: float
    valid_area: np.ndarray
    positive_area: np.ndarray
    cloud_area: np.ndarray
    pixel_equivalents: np.ndarray
    uncertainty_sum: np.ndarray
    uncertainty_min: np.ndarray
    uncertainty_max: np.ndarray


class PixelOverlap:
    """Accumulate each observed area once, including at the edges of overlapping tiles."""

    def __init__(self, eligible, transform, crs, *, mosaic):
        self.crs = CRS.from_user_input(crs)
        if not self.crs.is_projected:
            raise ValueError("Fraction overlap areas require a projected model grid")
        factor = self.crs.axis_info[0].unit_conversion_factor
        self.area_factor = factor ** 2
        self.eligible = eligible
        self.transform = transform
        self.tree = None
        self.cells = np.flatnonzero(eligible)
        self.footprint = FractionFootprint(
            cell_area=abs(transform.determinant) * self.area_factor,
            valid_area=np.zeros(eligible.shape),
            positive_area=np.zeros(eligible.shape),
            cloud_area=np.zeros(eligible.shape),
            pixel_equivalents=np.zeros(eligible.shape),
            uncertainty_sum=np.zeros(eligible.shape),
            uncertainty_min=np.full(eligible.shape, np.inf),
            uncertainty_max=np.full(eligible.shape, -np.inf),
        )
        self.covered = {} if mosaic else None

    def _rectangular_intersections(self, rows, cols, src):
        # Express source rectangle bounds in model-pixel coordinates. For the
        # common fine-to-coarse case each source rectangle hits at most four cells.
        dst = self.transform
        left = (src.c + cols * src.a - dst.c) / dst.a
        top = (src.f + rows * src.e - dst.f) / dst.e
        right = left + src.a / dst.a
        bottom = top + src.e / dst.e
        height, width = self.eligible.shape
        first_col = np.clip(np.floor(left).astype(int), 0, width)
        first_row = np.clip(np.floor(top).astype(int), 0, height)
        ncol = np.clip(np.ceil(right).astype(int), 0, width) - first_col
        nrow = np.clip(np.ceil(bottom).astype(int), 0, height) - first_row
        for dy in range(nrow.max(initial=0)):
            r = first_row + dy
            for dx in range(ncol.max(initial=0)):
                c = first_col + dx
                px = np.flatnonzero((nrow > dy) & (ncol > dx))
                px = px[self.eligible[r[px], c[px]]]
                if not px.size:
                    continue
                y, x = r[px], c[px]
                h = np.minimum(bottom[px], y + 1) - np.maximum(top[px], y)
                w = np.minimum(right[px], x + 1) - np.maximum(left[px], x)
                yield px, y * width + x, w * h * self.footprint.cell_area

    def _accumulate(self, cell, area, pixel, pixel_area, values, uncertainty, cloud):
        out = self.footprint
        if cloud:
            np.add.at(out.cloud_area.ravel(), cell, area)
            return
        np.add.at(out.valid_area.ravel(), cell, area)
        np.add.at(out.positive_area.ravel(), cell, values[pixel] * area)
        np.add.at(out.pixel_equivalents.ravel(), cell, area / pixel_area)
        if uncertainty is not None:
            u = uncertainty[pixel]
            if not np.all(np.isfinite(u) & (u >= 0) & (u <= 100)):
                raise ValueError("Incomplete or invalid uncertainty on the valid observed footprint")
            np.add.at(out.uncertainty_sum.ravel(), cell, u * area)
            np.minimum.at(out.uncertainty_min.ravel(), cell, u)
            np.maximum.at(out.uncertainty_max.ravel(), cell, u)

    def add(self, rows, cols, transform, crs, values, uncertainty, *, cloud):
        """Intersect selected source pixels. Supply valid tiles before any cloudy tiles."""
        crs = CRS.from_user_input(crs)
        transformer = None if crs == self.crs else Transformer.from_crs(crs, self.crs, always_xy=True)
        if (self.covered is None and transformer is None
                and all(t.b == t.d == 0 and t.a > 0 and t.e < 0 for t in (transform, self.transform))):
            pixel_area = abs(transform.determinant) * self.area_factor
            for pixel, cell, area in self._rectangular_intersections(rows, cols, transform):
                self._accumulate(cell, area, pixel, pixel_area, values, uncertainty, cloud)
            return

        if self.tree is None:
            self.tree = shapely.STRtree(_pixel_polygons(*np.nonzero(self.eligible), self.transform))
        for start in range(0, len(rows), 16384):
            sl = slice(start, start + 16384)
            pixels = _pixel_polygons(rows[sl], cols[sl], transform, transformer)
            pixel, target = self.tree.query(pixels, predicate="intersects")
            cell = self.cells[target]
            parts = shapely.intersection(pixels[pixel], self.tree.geometries[target])
            if self.covered is not None:
                # Earlier valid tiles take precedence where acquisitions overlap.
                # Pixels within one affine tile partition space, including across chunks.
                order = np.argsort(cell)
                for selection in np.split(order, np.flatnonzero(np.diff(cell[order])) + 1):
                    if not selection.size:
                        continue
                    cell_id = cell[selection[0]]
                    previous = self.covered.get(cell_id)
                    polygons = parts[selection]
                    covered = shapely.union_all(polygons)
                    if previous is not None:
                        parts[selection] = shapely.difference(polygons, previous)
                        covered = shapely.union(previous, covered)
                    self.covered[cell_id] = covered
            areas = shapely.area(parts) * self.area_factor
            positive = areas > 0
            area, cell, pixel = areas[positive], cell[positive], pixel[positive]
            pixel_area = shapely.area(pixels)[pixel] * self.area_factor
            self._accumulate(
                cell, area, pixel + start, pixel_area, values, uncertainty, cloud,
            )
