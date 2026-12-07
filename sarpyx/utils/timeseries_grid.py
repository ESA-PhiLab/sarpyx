"""Canonical projected grid policy for WorldSAR timeseries patches.

The policy is deliberately independent of scene extents and publication order.
All transforms use GDAL order ``(x0, dx, rx, y0, ry, dy)``; the affine
property exposes rasterio order ``(a, b, c, d, e, f)``.
"""
from __future__ import annotations

from dataclasses import dataclass
import json
import math
from pathlib import Path

import pyproj


def read_plan_grid(sequence_plan):
    """Read and validate the single resolved grid configuration in a plan."""
    path = Path(sequence_plan)
    payload = json.loads(path.read_text(encoding="utf-8"))
    grid = payload.get("grid")
    required = {
        "height", "width", "resolution_m", "lattice_origin_x_m",
        "lattice_origin_y_m", "affine_convention",
    }
    if not isinstance(grid, dict) or set(grid) != required:
        raise ValueError(f"Sequence plan has an invalid grid definition: {path}")
    height, width = grid["height"], grid["width"]
    resolution = grid["resolution_m"]
    if (isinstance(height, bool) or not isinstance(height, int) or height <= 0
            or isinstance(width, bool) or not isinstance(width, int) or width <= 0):
        raise ValueError("Sequence-plan grid dimensions must be positive integers")
    if not math.isfinite(float(resolution)) or float(resolution) <= 0:
        raise ValueError("Sequence-plan grid resolution must be finite and positive")
    if grid["affine_convention"] != "GDAL pixel-edge, north-up":
        raise ValueError("Unsupported sequence-plan affine convention")
    return payload, grid


def snap_grid_alignment_params(resolution=10.0):
    """Terrain-Correction parameters for the zero-origin lattice."""
    resolution = float(resolution)
    if not math.isfinite(resolution) or resolution <= 0:
        raise ValueError("Grid resolution must be finite and positive")
    return {
        "pixel_spacing_in_meter": resolution,
        "align_to_standard_grid": True,
        "standard_grid_origin_x": 0.0,
        "standard_grid_origin_y": 0.0,
    }


def canonical_bbox(feature, *, resolution=10.0, height=1000, width=1000):
    """Canonical cell bounds in projected coordinates from its retained anchor."""
    grid = CanonicalGrid.from_grid_feature(
        feature, resolution=resolution, height=height, width=width)
    return grid.bounds


def _snap_index(value: float) -> int:
    """Floor a lattice coordinate, treating only floating-point roundoff as exact."""
    nearest = round(value)
    tolerance = 8 * math.ulp(max(abs(value), 1.0))
    if abs(value - nearest) <= tolerance:
        return int(nearest)
    return math.floor(value)


@dataclass(frozen=True)
class CanonicalGrid:
    cell_id: str
    epsg: int
    resolution: float
    height: int
    width: int
    transform: tuple[float, float, float, float, float, float]

    @classmethod
    def from_anchor(cls, cell_id, epsg, anchor_x, anchor_y, *,
                    resolution=10.0, height=1000, width=1000):
        if not math.isfinite(float(resolution)) or resolution <= 0:
            raise ValueError("Grid resolution must be finite and positive")
        if int(height) <= 0 or int(width) <= 0:
            raise ValueError("Grid dimensions must be positive")
        if not math.isfinite(float(anchor_x)) or not math.isfinite(float(anchor_y)):
            raise ValueError("Projected grid anchor must be finite")
        xmin = resolution * _snap_index(anchor_x / resolution)
        ymin = resolution * _snap_index(anchor_y / resolution)
        # GDAL order; north-up pixel-edge transform.
        transform = (xmin, resolution, 0.0, ymin + height * resolution, 0.0, -resolution)
        return cls(
            str(cell_id), int(epsg), float(resolution), int(height), int(width),
            transform,
        )

    @classmethod
    def from_grid_feature(cls, feature, *, resolution=10.0, height=1000,
                          width=1000):
        properties = feature.get("properties") or {}
        geometry = feature.get("geometry") or {}
        coordinates = properties.get("_source_anchor_lonlat") or geometry.get("coordinates")
        if not properties.get("name") or not properties.get("epsg") or not coordinates:
            raise ValueError("Grid feature requires name, EPSG, and lower-left anchor")
        epsg = int(str(properties["epsg"]).split(":")[-1])
        lon, lat = map(float, coordinates[:2])
        x, y = pyproj.Transformer.from_crs(4326, epsg, always_xy=True).transform(lon, lat)
        return cls.from_anchor(properties["name"], epsg, x, y, resolution=resolution,
                                height=height, width=width)

    @property
    def affine(self):
        x0, dx, rx, y0, ry, dy = self.transform
        return (dx, rx, x0, ry, dy, y0)

    @property
    def bounds(self):
        x0, dx, _, y0, _, dy = self.transform
        return x0, y0 + self.height * dy, x0 + self.width * dx, y0

    @property
    def crs_wkt(self):
        return pyproj.CRS.from_epsg(self.epsg).to_wkt()

    def validate(self, *, cell_id, epsg, shape, transform, tolerance=1e-7):
        """Reject wrong CRS/shape, rotation, or any non-integer-pixel displacement."""
        if str(cell_id) != self.cell_id or int(epsg) != self.epsg:
            raise ValueError("Raster cell/EPSG differs from canonical grid")
        if tuple(shape) != (self.height, self.width):
            raise ValueError(f"Raster shape {tuple(shape)} differs from canonical grid")
        actual = tuple(map(float, transform))
        if len(actual) != 6:
            raise ValueError("Raster transform must have six affine coefficients")
        if (actual[0] <= 0 or actual[4] >= 0
                or abs(actual[1]) > tolerance or abs(actual[3]) > tolerance):
            raise ValueError("Rotated or degenerate raster is not on canonical grid")
        expected = self.affine
        # Origin deltas must be integer multiples of pixel spacing, then exactly
        # zero: the canonical patch has no permissible whole-pixel translation.
        if any(abs(a - e) > tolerance for a, e in zip(actual, expected)):
            raise ValueError("Raster transform differs from canonical cell grid")
        return True
