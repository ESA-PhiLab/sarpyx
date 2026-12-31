"""Pinned Major TOM pixel-10m cell grids and frozen-plan validation.

Transforms in this module are always stored in GDAL order.  ``affine`` is the
equivalent rasterio ordering.  No grid is inferred from an anchor or snapped to
a global lattice.
"""
from __future__ import annotations

from dataclasses import dataclass
import json
import math
import sqlite3
import tempfile
from pathlib import Path
from typing import Iterable, Mapping

import pyproj
from shapely import wkb, wkt
from shapely.geometry import shape
from shapely.geometry.base import BaseGeometry
from shapely.ops import transform as transform_geometry

GRID_DATASET = "Major-TOM/Spatial-Reference-Grid"
GRID_REVISION = "52668d1b9a6f8eeae3dc14fba13bd825de45ca6c"
GRID_ARTIFACT = "global/MT_grid_10km_global_pixel_10m.parquet"
GRID_SHA256 = "38469aad684afd5fe94a2611625d7882545f670f7541b0f9130aa02afbeacb02"
GRID_BYTES = 627130884
PLAN_SCHEMA_VERSION = 3
AFFINE_CONVENTION = "GDAL pixel-edge"
SNAP_ALIGNMENT_CONVENTION = "pixel-center"


def geographic_predicate(left, right, predicate="intersects"):
    """Evaluate local WGS84 footprints without a false polygon across the globe.

    Official records remain unchanged; only the comparison representation is
    unwrapped when a local footprint crosses the longitude discontinuity.
    """
    if any(geometry.bounds[2] - geometry.bounds[0] > 180 for geometry in (left, right)):
        def unwrap(x, y, z=None):
            import numpy as np

            longitude = np.asarray(x)
            longitude = np.where(longitude < 0, longitude + 360, longitude)
            return (longitude, y) if z is None else (longitude, y, z)

        from shapely.affinity import translate

        def comparison_geometry(item):
            west, _, east, _ = item.bounds
            if east - west > 180:
                return transform_geometry(unwrap, item)
            # Shift a normal polygon as a whole; changing individual negative
            # vertices would turn a Greenwich-crossing polygon into a global one.
            return translate(item, xoff=360) if (west + east) / 2 < 0 else item

        left, right = (comparison_geometry(item) for item in (left, right))
    return getattr(left, predicate)(right)


def _geometry(value) -> BaseGeometry:
    if isinstance(value, BaseGeometry):
        return value
    if isinstance(value, (bytes, bytearray, memoryview)):
        return wkb.loads(bytes(value))
    if isinstance(value, str):
        try:
            return wkt.loads(value)
        except Exception as error:
            raise ValueError("Unsupported geometry text encoding") from error
    if isinstance(value, Mapping) and "type" in value and "coordinates" in value:
        return shape(value)
    raise ValueError(f"Unsupported geometry encoding: {type(value).__name__}")


def _transform(value):
    """Decode the pinned artifact's JSON-list string affine representation."""
    if isinstance(value, str):
        try:
            value = json.loads(value)
        except json.JSONDecodeError as error:
            raise ValueError("Official geotransform is not a JSON list") from error
    if not isinstance(value, (tuple, list)) or len(value) != 6:
        raise ValueError("Official geotransform must contain six coefficients")
    return tuple(float(coefficient) for coefficient in value)


def snap_grid_alignment_params(official_grids):
    """Derive SNAP origins using the measured SNAP Core pixel-center policy."""
    if official_grids is None:
        raise ValueError("Timeseries Terrain Correction requires frozen official cell grids")
    records = list(official_grids.values()) if isinstance(official_grids, Mapping) else list(official_grids)
    if not records:
        raise ValueError("SNAP grid alignment requires at least one frozen official cell")
    phases = set()
    for record in records:
        raw_transform = (
            record["transform_gdal"] if isinstance(record, Mapping)
            else record.transform
        )
        transform = _transform(raw_transform)
        if not all(math.isfinite(value) for value in transform):
            raise ValueError("SNAP alignment requires finite official cell affines")
        x0, dx, rx, y0, ry, dy = transform
        if abs(dx - 10.0) > 1e-9 or abs(dy + 10.0) > 1e-9 or abs(rx) > 1e-12 or abs(ry) > 1e-12:
            raise ValueError("SNAP alignment requires north-up 10m official cell affines")
        phases.add((x0 % 10.0, y0 % 10.0))
    if len(phases) != 1:
        raise ValueError(
            "Official cells have incompatible SNAP lattice phases; process "
            "compatible phases separately"
        )
    phase_x, phase_y = next(iter(phases))
    shift = 5.0 if SNAP_ALIGNMENT_CONVENTION == "pixel-center" else 0.0
    return {
        "pixel_spacing_in_meter": 10.0,
        "align_to_standard_grid": True,
        "standard_grid_origin_x": (phase_x - shift) % 10.0,
        "standard_grid_origin_y": (phase_y - shift) % 10.0,
    }


def _geometry_payload(value) -> bytes:
    geometry = _geometry(value)
    if geometry.is_empty or not geometry.is_valid:
        raise ValueError("Official cell footprint must be nonempty and valid")
    return wkb.dumps(geometry, hex=False, output_dimension=2)


@dataclass(frozen=True)
class OfficialCellGrid:
    """One validated, authoritative Major TOM pixel-10m cell record."""

    grid_cell: str
    epsg: int
    width: int
    height: int
    transform: tuple[float, float, float, float, float, float]
    projected_footprint: BaseGeometry
    geographic_footprint: BaseGeometry | None

    @classmethod
    def from_record(cls, record: Mapping, *, tolerance_m: float = 1e-5):
        required = {"grid_cell", "utm_crs", "utm_footprint", "geotransform"}
        missing = required - set(record)
        if missing:
            raise ValueError(f"Official grid record missing fields: {sorted(missing)}")
        name = str(record["grid_cell"])
        if not name or name.strip() != name:
            raise ValueError("Official grid_cell must be a nonempty stable ID")
        crs = pyproj.CRS.from_user_input(record["utm_crs"])
        if not crs.is_projected:
            raise ValueError(f"Official cell {name} has a non-projected UTM CRS")
        epsg = crs.to_epsg()
        if epsg is None:
            raise ValueError(f"Official cell {name} CRS has no EPSG identity")
        if epsg not in {*range(32601, 32661), *range(32701, 32761)}:
            raise ValueError(f"Official cell {name} does not use a UTM EPSG CRS")
        transform = _transform(record["geotransform"])
        if not all(math.isfinite(value) for value in transform):
            raise ValueError(f"Official cell {name} has an invalid affine")
        x0, dx, rx, y0, ry, dy = transform
        if (abs(dx - 10.0) > 1e-9 or abs(dy + 10.0) > 1e-9
                or abs(rx) > 1e-12 or abs(ry) > 1e-12):
            raise ValueError(f"Official cell {name} is not north-up at 10 m")
        footprint = _geometry(record["utm_footprint"])
        if footprint.is_empty or not footprint.is_valid:
            raise ValueError(f"Official cell {name} has invalid projected footprint")
        minx, miny, maxx, maxy = footprint.bounds
        width_float = (maxx - minx) / dx
        height_float = (maxy - miny) / abs(dy)
        width, height = round(width_float), round(height_float)
        if (width <= 0 or height <= 0
                or abs(width_float - width) > tolerance_m / 10
                or abs(height_float - height) > tolerance_m / 10):
            raise ValueError(f"Official cell {name} footprint has nonintegral pixel dimensions")
        affine_bounds = (x0, y0 + height * dy, x0 + width * dx, y0)
        if any(abs(actual - expected) > tolerance_m
               for actual, expected in zip(affine_bounds, (minx, miny, maxx, maxy))):
            raise ValueError(f"Official cell {name} footprint disagrees with geotransform")
        if footprint.geom_type not in {"Polygon", "MultiPolygon"}:
            raise ValueError(f"Official cell {name} footprint is not polygonal")
        expected_footprint = shape({
            "type": "Polygon",
            "coordinates": [[
                (x0, y0), (x0 + width * dx, y0),
                (x0 + width * dx, y0 + height * dy),
                (x0, y0 + height * dy), (x0, y0),
            ]],
        })
        if (footprint.hausdorff_distance(expected_footprint) > tolerance_m
                or footprint.symmetric_difference(expected_footprint).area
                > tolerance_m * max(maxx - minx, maxy - miny) * 4):
            raise ValueError(
                f"Official cell {name} footprint geometry does not match affine rectangle"
            )
        geographic = record.get("geometry")
        if geographic is not None:
            geographic = _geometry(geographic)
            if geographic.is_empty or not geographic.is_valid:
                raise ValueError(f"Official cell {name} has invalid geographic geometry")
            gx0, gy0, gx1, gy1 = geographic.bounds
            if gx0 < -180.000001 or gx1 > 180.000001 or gy0 < -90.000001 or gy1 > 90.000001:
                raise ValueError(f"Official cell {name} geometry is not geographic WGS84")
        return cls(name, int(epsg), width, height, transform, footprint, geographic)

    @property
    def affine(self):
        x0, dx, rx, y0, ry, dy = self.transform
        return (dx, rx, x0, ry, dy, y0)

    @property
    def bounds(self):
        x0, dx, _, y0, _, dy = self.transform
        return x0, y0 + self.height * dy, x0 + self.width * dx, y0

    @property
    def crs(self):
        return pyproj.CRS.from_epsg(self.epsg)

    def matches_crs(self, crs):
        """Accept equivalent SNAP UTM definitions without swapping raster axes."""
        source = pyproj.CRS.from_user_input(crs)
        target = self.crs
        # SNAP Auto UTM can differ in base-geographic axis metadata even when
        # PROJ resolves the same projected CRS. Raster axes/units must still
        # agree: ignoring a projected northing/easting swap would relabel data.
        return source.equals(target, ignore_axis_order=True) and [
            (axis.direction, axis.unit_conversion_factor) for axis in source.axis_info
        ] == [
            (axis.direction, axis.unit_conversion_factor) for axis in target.axis_info
        ]

    @property
    def resolution(self):
        return 10.0

    def to_plan_record(self):
        return {
            "grid_cell": self.grid_cell, "epsg": self.epsg,
            "width": self.width, "height": self.height,
            "transform_gdal": list(self.transform),
            "footprint_wkb_hex": wkb.dumps(
                self.projected_footprint, hex=True, output_dimension=2
            ),
            "geographic_footprint_wkb_hex": (
                wkb.dumps(self.geographic_footprint, hex=True, output_dimension=2)
                if self.geographic_footprint is not None else None
            ),
        }

    def validate_raster(self, *, crs, shape, transform, cell_id=None,
                        tolerance=1e-7):
        if cell_id is not None and str(cell_id) != self.grid_cell:
            raise ValueError("Raster cell ID differs from official grid")
        if not self.matches_crs(crs):
            raise ValueError("Raster CRS differs from official grid")
        if tuple(shape[-2:]) != (self.height, self.width):
            raise ValueError("Raster shape differs from official grid")
        actual = tuple(float(value) for value in transform)
        if len(actual) != 6 or not all(math.isfinite(value) for value in actual) or any(
            abs(a - e) > tolerance for a, e in zip(actual, self.affine)
        ):
            raise ValueError("Raster transform/affine differs from official grid")
        return True


class OfficialGridRegistry:
    """Read-only indexed registry derived from the pinned official Parquet."""

    def __init__(self, path):
        self.path = Path(path)
        if not self.path.is_file():
            raise FileNotFoundError(f"Official Major TOM grid registry not found: {self.path}")
        uri = f"file:{self.path.resolve()}?mode=ro"
        self._db = sqlite3.connect(uri, uri=True)
        try:
            metadata = dict(self._db.execute("SELECT key, value FROM metadata"))
        except sqlite3.Error as error:
            self._db.close()
            raise ValueError(f"Invalid official grid registry: {self.path}") from error
        for key, expected in (("dataset", GRID_DATASET), ("revision", GRID_REVISION),
                              ("artifact", GRID_ARTIFACT), ("sha256", GRID_SHA256)):
            if metadata.get(key) != expected:
                self._db.close()
                raise ValueError(f"Official grid registry provenance mismatch: {key}")
        required_metadata = {"license"}
        missing = required_metadata - set(metadata)
        if missing:
            self._db.close()
            raise ValueError(f"Official grid registry lacks source metadata: {sorted(missing)}")
        if metadata["license"] != "CC-BY-SA-4.0":
            self._db.close()
            raise ValueError("Official grid registry attribution/license is invalid")
        try:
            columns = {
                row[1] for row in self._db.execute("PRAGMA table_info(cells)")
            }
        except sqlite3.Error as error:
            self._db.close()
            raise ValueError(f"Invalid official grid registry: {self.path}") from error
        required_columns = {
            "grid_cell", "epsg", "width", "height", "transform",
            "projected_wkb", "geographic_wkb",
        }
        if not required_columns <= columns:
            self._db.close()
            raise ValueError(
                f"Official grid registry lacks cell columns: {sorted(required_columns - columns)}"
            )
        self.provenance = metadata

    def lookup(self, cell_ids: Iterable[str]) -> dict[str, OfficialCellGrid]:
        requested = sorted(set(map(str, cell_ids)))
        result = {}
        for cell in requested:
            rows = self._db.execute(
                "SELECT epsg,width,height,transform,projected_wkb,geographic_wkb "
                "FROM cells WHERE grid_cell=?", (cell,)
            ).fetchall()
            if not rows:
                raise ValueError(f"Official Major TOM cell not found: {cell}")
            if len(rows) != 1:
                raise ValueError(f"Duplicate official Major TOM cell: {cell}")
            epsg, width, height, encoded, projected, geographic = rows[0]
            transform = tuple(json.loads(encoded))
            checked = OfficialCellGrid.from_record({
                "grid_cell": cell, "utm_crs": epsg,
                "utm_footprint": wkb.loads(projected),
                "geometry": wkb.loads(geographic) if geographic else None,
                "geotransform": transform,
            })
            if (checked.epsg, checked.width, checked.height) != (epsg, width, height):
                raise ValueError(f"Corrupt official grid registry record: {cell}")
            result[cell] = checked
        return result

    def close(self):
        self._db.close()

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc_value, traceback):
        self.close()


def read_plan_grid(sequence_plan):
    """Load a frozen official-grid plan, rejecting anchor-era plans explicitly."""
    path = Path(sequence_plan)
    payload = json.loads(path.read_text(encoding="utf-8"))
    if payload.get("schema_version") != PLAN_SCHEMA_VERSION:
        raise ValueError(
            f"Unsupported sequence-plan schema in {path}; regenerate it with "
            "the pinned Major TOM pixel-10m registry"
        )
    provenance = payload.get("grid_source")
    if not isinstance(provenance, dict) or any(
        provenance.get(key) != expected
        for key, expected in (
            ("dataset", GRID_DATASET), ("revision", GRID_REVISION),
            ("artifact", GRID_ARTIFACT), ("sha256", GRID_SHA256),
        )
    ):
        raise ValueError("Sequence plan does not pin the official Major TOM pixel-10m grid")
    if provenance.get("license") != "CC-BY-SA-4.0":
        raise ValueError("Sequence plan lacks official grid source attribution")
    cells = payload.get("grids")
    if not isinstance(cells, dict) or not cells:
        raise ValueError("Sequence plan contains no frozen official cell grids")
    decoded_cells = {}
    for cell, record in cells.items():
        grid = grid_from_plan_record(record)
        if str(cell) != grid.grid_cell:
            raise ValueError("Frozen plan grid key differs from its official cell ID")
        decoded_cells[grid.grid_cell] = grid
    plans = payload.get("plans")
    if not isinstance(plans, list) or not plans:
        raise ValueError("Sequence plan contains no source-defined plans")
    from sarpyx.utils.timeseries_membership import planned_edges

    sequence_keys, owners = set(), set()
    for plan in plans:
        if not isinstance(plan, dict):
            raise ValueError("Sequence plan entries must be objects")
        cell = str(plan.get("cell_id", ""))
        if cell not in decoded_cells:
            raise ValueError(f"Sequence plan grid identity is missing or conflicting for {cell}")
        key = tuple(str(plan.get(name, "")) for name in
                    ("series_id", "modality_id", "cell_id", "swath"))
        if any(not item for item in key) or key in sequence_keys:
            raise ValueError("Sequence plan has missing or duplicate grouping keys")
        sequence_keys.add(key)
        memberships = plan.get("memberships")
        if memberships is not None:
            if not isinstance(memberships, list) or not memberships:
                raise ValueError("Shared sequence has no source memberships")
            source_keys = []
            for membership in memberships:
                if (not isinstance(membership, dict)
                        or set(membership) != {"series_id", "modality_id"}
                        or any(not isinstance(value, str) or not value
                               for value in membership.values())):
                    raise ValueError("Invalid shared source membership")
                source_keys.append((membership["series_id"], membership["modality_id"]))
            if len(set(source_keys)) != len(source_keys) or key[:2] not in source_keys:
                raise ValueError("Conflicting shared source memberships")
        products = plan.get("products")
        if not isinstance(products, list) or not products:
            raise ValueError(f"Sequence plan {key} has no ordered products")
        names = []
        for index, product in enumerate(products):
            if (not isinstance(product, dict) or product.get("step_index") != index
                    or not product.get("time")
                    or product.get("series_id") != plan["series_id"]
                    or product.get("modality_id") != plan["modality_id"]
                    or product.get("cell_id") != plan["cell_id"]
                    or product.get("swath") != plan["swath"]):
                raise ValueError(f"Sequence plan {key} has incomplete product membership")
            name = str(product.get("product_name", ""))
            owner = (name, cell, str(plan["swath"]))
            if not name or owner in owners:
                raise ValueError(f"Sequence plan has missing or multiply owned product {owner}")
            names.append(name)
            owners.add(owner)
        if len(set(names)) != len(names):
            raise ValueError(f"Sequence plan {key} contains duplicate product identities")
        edges = planned_edges(plan)
        for edge in edges:
            reference = products[edge["reference_step"]]["product_name"]
            secondary = products[edge["secondary_step"]]["product_name"]
            if (edge.get("master_product_name") != reference
                    or edge.get("slave_product_name") != secondary
                    or edge.get("series_id") != plan["series_id"]
                    or edge.get("modality_id") != plan["modality_id"]):
                raise ValueError(f"Sequence plan {key} has conflicting pair membership")
    return payload, decoded_cells


def select_acquisition_tasks(plan_payload, product_path, swath=None):
    """Select every frozen task owned by one acquisition, optionally by swath."""
    from sarpyx.utils.timeseries_metadata import product_id

    selected_id = product_id(product_path)
    representations = {
        product["product_name"]
        for plan in plan_payload["plans"]
        for product in plan["products"]
        if product_id(product["product_name"]) == selected_id
    }
    if len(representations) > 1:
        raise ValueError(
            f"Acquisition selector {selected_id!r} has ambiguous product "
            f"representations in the frozen plan: {sorted(representations)}"
        )
    tasks = [
        plan for plan in plan_payload["plans"]
        if any(
            product_id(product["product_name"]) == selected_id
            for product in plan["products"]
        )
    ]
    if not tasks:
        raise ValueError(
            f"Input acquisition {selected_id!r} is not represented in "
            "the frozen sequence plan"
        )
    if swath is not None:
        tasks = [plan for plan in tasks if plan["swath"] == swath]
        if not tasks:
            raise ValueError(
                f"Requested swath {swath!r} is not planned for acquisition "
                f"{selected_id!r}"
            )
    return tasks


def grid_from_plan_record(record):
    """Reconstruct a grid exclusively from its frozen official plan record."""
    required = {"grid_cell", "epsg", "width", "height", "transform_gdal",
                "footprint_wkb_hex",
                "geographic_footprint_wkb_hex"}
    if not isinstance(record, dict) or set(record) != required:
        raise ValueError("Invalid frozen official cell-grid record")
    footprint = wkb.loads(record["footprint_wkb_hex"], hex=True)
    grid = OfficialCellGrid(
        str(record["grid_cell"]), int(record["epsg"]), int(record["width"]),
        int(record["height"]), tuple(map(float, record["transform_gdal"])),
        footprint,
        (wkb.loads(record["geographic_footprint_wkb_hex"], hex=True)
         if record["geographic_footprint_wkb_hex"] else None),
    )
    # Revalidate dimensions and transform/footprint consistency.
    checked = OfficialCellGrid.from_record({
        "grid_cell": grid.grid_cell, "utm_crs": grid.epsg,
        "utm_footprint": grid.projected_footprint,
        "geometry": grid.geographic_footprint,
        "geotransform": grid.transform,
    })
    if (checked.epsg, checked.width, checked.height, checked.transform) != (
            grid.epsg, grid.width, grid.height, grid.transform):
        raise ValueError("Frozen official cell-grid identity is inconsistent")
    return grid


def read_dataset_grid(path):
    """Load the one authoritative dataset grid definition."""
    document = json.loads(Path(path).read_text(encoding="utf-8"))
    source = document.get("source")
    if not isinstance(source, dict) or any(
        source.get(key) != expected
        for key, expected in (
            ("dataset", GRID_DATASET), ("revision", GRID_REVISION),
            ("artifact", GRID_ARTIFACT), ("sha256", GRID_SHA256),
            ("license", "CC-BY-SA-4.0"),
        )
    ):
        raise ValueError("Dataset official-grid.json has invalid source attribution")
    records = document.get("cells")
    if not isinstance(records, dict) or not records:
        raise ValueError("Dataset official-grid.json contains no cells")
    cells = {}
    for cell_id, record in records.items():
        grid = grid_from_plan_record(record)
        if str(cell_id) != grid.grid_cell:
            raise ValueError("Dataset official-grid.json cell key differs from its record")
        cells[grid.grid_cell] = grid
    return source, cells


def merge_dataset_grid(dataset, source, new_cells):
    """Merge validated cells into official-grid.json; caller holds dataset lock."""
    root = Path(dataset)
    path = root / "official-grid.json"
    if path.exists():
        existing_source, cells = read_dataset_grid(path)
        if existing_source != source:
            raise ValueError("Dataset official grid source differs from the frozen plan")
    else:
        if any((root / item).exists() for item in ("database.parquet", "pairs.parquet", "S1")):
            raise ValueError(
                "Existing dataset has stores/indexes but no official-grid.json; "
                "use a fresh output root"
            )
        cells = {}
    merged = dict(cells)
    for cell_id, grid in new_cells.items():
        if not isinstance(grid, OfficialCellGrid) or grid.grid_cell != str(cell_id):
            raise ValueError("Dataset grid merge requires decoded official cell objects")
        previous = merged.get(grid.grid_cell)
        if previous is not None and previous.to_plan_record() != grid.to_plan_record():
            raise ValueError(f"Dataset official cell definition conflicts: {grid.grid_cell}")
        merged[grid.grid_cell] = grid
    document = {
        "source": dict(source),
        "cells": {
            cell_id: grid.to_plan_record() for cell_id, grid in sorted(merged.items())
        },
    }
    root.mkdir(parents=True, exist_ok=True)
    encoded = json.dumps(document, sort_keys=True, indent=2) + "\n"
    if path.exists() and path.read_text(encoding="utf-8") == encoded:
        return merged
    with tempfile.NamedTemporaryFile(
        mode="w", encoding="utf-8", dir=root, delete=False,
    ) as stage:
        stage.write(encoded)
        temporary = Path(stage.name)
    try:
        (root / "checksums.sha256").unlink(missing_ok=True)
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)
    return merged
