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
