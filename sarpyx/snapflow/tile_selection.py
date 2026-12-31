"""Selection of official Major TOM cells using their complete footprints."""
from __future__ import annotations

from collections.abc import Mapping

from shapely import wkt

from sarpyx.utils.timeseries_grid import (
    OfficialCellGrid, geographic_predicate,
)


def select_intersecting_cells(
    product_wkt: str,
    official_cells: Mapping[str, OfficialCellGrid],
) -> list[OfficialCellGrid]:
    """Return exact official cells intersecting the supplied geographic WKT.

    Cell records are frozen individually and cannot be represented by one global
    width/height/origin setting.
    """
    product_geom = wkt.loads(product_wkt)
    if product_geom.is_empty or not product_geom.is_valid:
        raise ValueError("Product footprint WKT must be a valid nonempty geometry")
    if not isinstance(official_cells, Mapping):
        raise ValueError(
            "Tiling requires decoded official-cell definitions, not a registry path."
        )
    grids = []
    for cell, grid in sorted(official_cells.items()):
        if not isinstance(grid, OfficialCellGrid) or str(cell) != grid.grid_cell:
            raise ValueError("Selection requires decoded official cell objects keyed by cell ID")
        grids.append(grid)
    if not grids:
        raise ValueError("Tiling requires at least one resolved official-cell definition")
    if not grids:
        raise ValueError("Tiling requires at least one resolved official-cell definition")
    grids = [grid for grid in grids
             if grid.geographic_footprint is not None
             and geographic_predicate(product_geom, grid.geographic_footprint)]
    return grids


def fully_covered_official_cells(product_wkt, official_cells):
    """Return IDs whose complete official geographic footprints are covered."""
    geometry = wkt.loads(product_wkt)
    if geometry.is_empty or not geometry.is_valid:
        raise ValueError("Product footprint WKT must be a valid nonempty geometry")
    grids = list(official_cells.values()) if isinstance(official_cells, Mapping) else list(official_cells)
    return {
        grid.grid_cell for grid in grids
        if grid.geographic_footprint is not None
        and geographic_predicate(geometry, grid.geographic_footprint, "covers")
    }


def fully_covered_swath_cells(product, swath, official_cells):
    """Require full cells inside one swath's valid-sample footprint in every pol.

    The annotation's outer geolocation hull includes invalid range/azimuth
    margins. Interpolate the actual first/last valid samples of each burst
    instead. This is footprint selection only, not raster stitching.
    """
    from pathlib import Path
    from datetime import datetime, timezone

    import numpy as np
    from pyproj import Transformer
    from scipy.interpolate import LinearNDInterpolator
    from shapely import intersection_all, union_all
    from shapely.geometry import MultiPoint, Polygon

    from sarpyx.utils.timeseries_metadata import annotation_documents

    grids = list(official_cells.values())
    polygons_by_pol = []
    def seconds(text):
        value = datetime.fromisoformat(text.replace("Z", "+00:00"))
        return value.replace(tzinfo=timezone.utc).timestamp() if value.tzinfo is None else value.timestamp()

    for name, root in annotation_documents(Path(product)):
        if f"-{swath.lower()}-" not in name.lower():
            continue
        points = np.array([
            [seconds(point.findtext("azimuthTime")),
             *[float(point.findtext(field)) for field in ("pixel", "longitude", "latitude")]]
            for point in root.findall(".//geolocationGridPoint")
        ])
        if len(points) < 4 or not np.isfinite(points).all():
            raise ValueError(f"Incomplete swath geolocation grid: {product}/{name}")
        nominal = MultiPoint(points[:, 2:]).convex_hull
        grids = [grid for grid in grids if grid.geographic_footprint is None
                 or geographic_predicate(nominal, grid.geographic_footprint, "covers")]
        if not grids:
            return set()
        if np.ptp(points[:, 2]) > 180:
            points[:, 2] = np.where(points[:, 2] < 0, points[:, 2] + 360, points[:, 2])
        origin = points[0, 0]
        points[:, 0] -= origin
        # TOPS bursts overlap in azimuth time; image line numbers jump at
        # burst boundaries and must not be used for geolocation interpolation.
        interpolate = LinearNDInterpolator(points[:, :2], points[:, 2:], rescale=True)
        lines_per_burst = int(root.findtext(".//linesPerBurst"))
        interval = float(root.findtext(".//azimuthTimeInterval"))
        if interval <= 0:
            raise ValueError(f"Invalid azimuth sampling interval: {product}/{name}")
        bursts = root.findall(".//burst")
        if not bursts:
            raise ValueError(f"Missing burst validity metadata: {product}/{name}")
        boundaries = []
        for burst in bursts:
            first = np.fromstring(burst.findtext("firstValidSample"), sep=" ", dtype=int)
            last = np.fromstring(burst.findtext("lastValidSample"), sep=" ", dtype=int)
            if len(first) != lines_per_burst or len(last) != lines_per_burst:
                raise ValueError(f"Invalid burst sample counts: {product}/{name}")
            valid = (first >= 0) & (last >= first)
            changes = np.diff(np.r_[False, valid, False].astype(int))
            for start, stop in zip(np.flatnonzero(changes == 1), np.flatnonzero(changes == -1)):
                if stop - start < 2:
                    continue
                times = (seconds(burst.findtext("azimuthTime")) - origin
                         + np.arange(start, stop) * interval)
                left = interpolate(np.column_stack((times, first[start:stop])))
                right = interpolate(np.column_stack((times[::-1], last[start:stop][::-1])))
                boundary = np.concatenate((left, right))
                if not np.isfinite(boundary).all():
                    raise ValueError(f"Valid samples exceed geolocation grid: {product}/{name}")
                boundaries.append(boundary)
        polygons_by_pol.append(boundaries)
    if not polygons_by_pol:
        return set()
    covered = set()
    for epsg in {grid.epsg for grid in grids}:
        project = Transformer.from_crs(4326, epsg, always_xy=True)
        polarization_support = []
        for boundaries in polygons_by_pol:
            polygons = []
            for boundary in boundaries:
                x, y = project.transform(boundary[:, 0], boundary[:, 1])
                polygon = Polygon(np.column_stack((x, y)))
                if not polygon.is_valid:
                    raise ValueError(f"Invalid projected swath support: {product}/{swath}")
                polygons.append(polygon)
            polarization_support.append(union_all(polygons))
        support = intersection_all(polarization_support)
        covered.update(grid.grid_cell for grid in grids
                       if grid.epsg == epsg and support.covers(grid.projected_footprint))
    return covered
