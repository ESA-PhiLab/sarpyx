"""Selection of official Major TOM cells using their complete footprints."""
from __future__ import annotations

from collections.abc import Mapping

import pyproj
from shapely import wkt

from sarpyx.utils.timeseries_grid import (
    OfficialCellGrid, geographic_predicate, grid_from_plan_record,
)


def select_intersecting_grid_rectangles(
    product_wkt: str,
    official_cells,
    *,
    timeseries_grid_settings=None,
) -> list[dict]:
    """Return exact official cells intersecting the supplied geographic WKT.

    The historical keyword is rejected: cell records are now frozen individually
    and cannot be represented by one global width/height/origin setting.
    """
    if timeseries_grid_settings is not None:
        raise ValueError(
            "Global timeseries_grid_settings are obsolete; pass a frozen official "
            "cell grid"
        )
    if isinstance(official_cells, (str, bytes)):
        raise ValueError(
            "Tiling requires resolved official-cell definitions; registry paths "
            "are accepted only by automatic task preparation."
        )
    product_geom = wkt.loads(product_wkt)
    if product_geom.is_empty or not product_geom.is_valid:
        raise ValueError("Product footprint WKT must be a valid nonempty geometry")
    if isinstance(official_cells, Mapping):
        grids = []
        for cell, record in sorted(official_cells.items()):
            grid = (
                record if isinstance(record, OfficialCellGrid)
                else grid_from_plan_record(record)
            )
            if str(cell) != grid.grid_cell:
                raise ValueError(
                    "Resolved official-cell mapping key differs from the cell ID"
                )
            grids.append(grid)
    else:
        try:
            records = list(official_cells)
        except TypeError as error:
            raise ValueError(
                "Tiling requires resolved official-cell definitions, not a registry path."
            ) from error
        if not records:
            raise ValueError(
                "Tiling requires at least one resolved official-cell definition"
            )
        grids = [
            record if isinstance(record, OfficialCellGrid)
            else grid_from_plan_record(record)
            for record in records
        ]
    if not grids:
        raise ValueError("Tiling requires at least one resolved official-cell definition")
    grids = [grid for grid in grids
             if grid.geographic_footprint is not None
             and geographic_predicate(product_geom, grid.geographic_footprint)]
    return [_rectangle_from_grid(grid) for grid in grids]


def fully_covered_official_cells(product_wkt, official_cells):
    """Return IDs whose complete official geographic footprints are covered."""
    geometry = wkt.loads(product_wkt)
    if geometry.is_empty or not geometry.is_valid:
        raise ValueError("Product footprint WKT must be a valid nonempty geometry")
    grids = (
        [grid_from_plan_record(record) for record in official_cells.values()]
        if isinstance(official_cells, Mapping)
        else [
            item if hasattr(item, "geographic_footprint")
            else grid_from_plan_record(item)
            for item in official_cells
        ]
    )
    return {
        grid.grid_cell for grid in grids
        if grid.geographic_footprint is not None
        and geographic_predicate(geometry, grid.geographic_footprint, "covers")
    }


def _rectangle_from_grid(grid):
    transformer = pyproj.Transformer.from_crs(grid.crs, 4326, always_xy=True)
    x_min, y_min, x_max, y_max = grid.bounds
    points = {
        "TL": transformer.transform(x_min, y_max),
        "TR": transformer.transform(x_max, y_max),
        "BR": transformer.transform(x_max, y_min),
        "BL": transformer.transform(x_min, y_min),
    }
    properties = {
        "name": grid.grid_cell,
        "epsg": f"EPSG:{grid.epsg}",
        "_official_grid": grid.to_plan_record(),
    }
    return {
        corner: {
            "type": "Feature",
            "properties": dict(properties),
            "geometry": {"type": "Point", "coordinates": list(points[corner])},
        }
        for corner in ("TL", "TR", "BR", "BL")
    }
