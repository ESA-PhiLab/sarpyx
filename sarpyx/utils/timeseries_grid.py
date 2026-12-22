"""Pinned Major TOM pixel-10m cell grids and frozen-plan validation.

Transforms in this module are always stored in GDAL order.  ``affine`` is the
equivalent rasterio ordering.  No grid is inferred from an anchor or snapped to
a global lattice.
"""
from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
import math
import sqlite3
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
REGISTRY_SCHEMA_VERSION = 2
AFFINE_CONVENTION = "GDAL pixel-edge"
SNAP_ALIGNMENT_CONVENTION = "pixel-center"
REGISTRY_CONVERTER_ID = "prepare-major-tom-grid-v2"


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


def validate_snap_probe(probe):
    """Check that the recorded measurements support the claimed convention.

    This verifies internal evidence consistency, not authenticity. The operator
    must obtain the record from the installed runtime, not fabricate one.
    """
    if (not isinstance(probe, Mapping)
            or probe.get("convention") not in {"pixel-edge", "pixel-center"}
            or not probe.get("snap_version") or not probe.get("commands")
            or not isinstance(probe.get("measured_transforms"), list)):
        raise ValueError("SNAP probe requires version, commands and measured transforms")
    origins = set()
    shift = 0 if probe["convention"] == "pixel-edge" else 5
    for measurement in probe["measured_transforms"]:
        if not isinstance(measurement, Mapping):
            raise ValueError("SNAP probe requires numeric measured transforms, not placeholders")
        try:
            origin = tuple(map(float, measurement["requested_origin"]))
            transform = _transform(measurement["transform_gdal"])
            envi = _transform(measurement["envi_transform_gdal"])
        except (KeyError, TypeError, ValueError) as error:
            raise ValueError("SNAP probe measurement is incomplete") from error
        if len(origin) != 2 or not all(math.isfinite(x) for x in (*origin, *transform, *envi)):
            raise ValueError("SNAP probe measurement contains invalid coordinates")
        if any(abs(a - b) > 1e-7 for a, b in zip(transform, envi)):
            raise ValueError("SNAP probe DIMAP and science-band transforms disagree")
        x0, dx, rx, y0, ry, dy = transform
        if (abs(dx - 10) > 1e-9 or abs(dy + 10) > 1e-9
                or abs(rx) > 1e-12 or abs(ry) > 1e-12):
            raise ValueError("SNAP probe must measure north-up 10m output")
        for actual, requested in zip((x0, y0), origin):
            phase_error = (actual - requested - shift + 5) % 10 - 5
            if abs(phase_error) > 1e-7:
                raise ValueError("SNAP probe measurements contradict the alignment convention")
        origins.add(tuple(value % 10 for value in origin))
    if len(origins) < 2:
        raise ValueError("SNAP probe requires at least two distinct tested origin phases")
    return probe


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
    source_identity: str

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
        identity_data = {
            "grid_cell": name, "epsg": int(epsg), "transform": transform,
            "width": width, "height": height,
            "utm_footprint_wkb": wkb.dumps(
                footprint.normalize(), hex=True, output_dimension=2,
            ),
            "geographic_footprint_wkb": (
                wkb.dumps(geographic.normalize(), hex=True, output_dimension=2)
                if geographic is not None else None
            ),
        }
        identity = hashlib.sha256(json.dumps(
            identity_data, sort_keys=True, separators=(",", ":")
        ).encode()).hexdigest()
        return cls(name, int(epsg), width, height, transform, footprint,
                   geographic, identity)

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

    @property
    def resolution(self):
        return 10.0

    def to_plan_record(self):
        return {
            "grid_cell": self.grid_cell, "epsg": self.epsg,
            "width": self.width, "height": self.height,
            "transform_gdal": list(self.transform),
            "source_identity": self.source_identity,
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
        if pyproj.CRS.from_user_input(crs) != self.crs:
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
        if metadata.get("registry_schema_version") != str(REGISTRY_SCHEMA_VERSION):
            self._db.close()
            raise ValueError("Unsupported official grid registry schema")
        for key, expected in (("dataset", GRID_DATASET), ("revision", GRID_REVISION),
                              ("artifact", GRID_ARTIFACT), ("sha256", GRID_SHA256)):
            if metadata.get(key) != expected:
                self._db.close()
                raise ValueError(f"Official grid registry provenance mismatch: {key}")
        required_metadata = {
            "license", "converter_identity", "record_count",
            "shape_distribution", "lattice_phase_distribution",
            "record_identity_algorithm",
        }
        missing = required_metadata - set(metadata)
        if missing:
            self._db.close()
            raise ValueError(
                f"Official grid registry lacks required audit metadata: {sorted(missing)}"
            )
        if metadata["converter_identity"] != REGISTRY_CONVERTER_ID:
            self._db.close()
            raise ValueError("Unsupported official grid registry converter identity")
        if metadata["license"] != "CC-BY-SA-4.0":
            self._db.close()
            raise ValueError("Official grid registry attribution/license is invalid")
        try:
            check = self._db.execute("PRAGMA quick_check").fetchone()[0]
            actual_count = self._db.execute("SELECT COUNT(*) FROM cells").fetchone()[0]
        except sqlite3.Error as error:
            self._db.close()
            raise ValueError(f"Invalid official grid registry: {self.path}") from error
        if check != "ok" or str(actual_count) != metadata["record_count"]:
            self._db.close()
            raise ValueError("Official grid registry integrity/count check failed")
        self.provenance = metadata

    def lookup(self, cell_ids: Iterable[str]) -> dict[str, OfficialCellGrid]:
        requested = sorted(set(map(str, cell_ids)))
        result = {}
        for cell in requested:
            rows = self._db.execute(
                "SELECT epsg,width,height,transform,projected_wkb,geographic_wkb,identity "
                "FROM cells WHERE grid_cell=?", (cell,)
            ).fetchall()
            if not rows:
                raise ValueError(f"Official Major TOM cell not found: {cell}")
            if len(rows) != 1:
                raise ValueError(f"Duplicate official Major TOM cell: {cell}")
            epsg, width, height, encoded, projected, geographic, identity = rows[0]
            transform = tuple(json.loads(encoded))
            checked = OfficialCellGrid.from_record({
                "grid_cell": cell, "utm_crs": epsg,
                "utm_footprint": wkb.loads(projected),
                "geometry": wkb.loads(geographic) if geographic else None,
                "geotransform": transform,
            })
            if (checked.epsg, checked.width, checked.height, checked.source_identity) != (
                    epsg, width, height, identity):
                raise ValueError(f"Corrupt official grid registry record: {cell}")
            result[cell] = checked
        return result

    def query_scene(self, geographic_geometry: BaseGeometry) -> list[OfficialCellGrid]:
        """Find exact WGS84 footprint intersections from a geographic R-tree."""
        if geographic_geometry.is_empty or not geographic_geometry.is_valid:
            raise ValueError("Scene/AOI geometry must be valid and nonempty")
        minx, miny, maxx, maxy = geographic_geometry.bounds
        if not (-180 <= minx <= 180 and -180 <= maxx <= 180
                and -90 <= miny <= 90 and -90 <= maxy <= 90):
            raise ValueError("Scene/AOI geometry must use EPSG:4326 coordinates")
        longitude_ranges = [(minx, maxx)]
        if maxx - minx > 180:
            from shapely import get_coordinates
            longitudes = get_coordinates(geographic_geometry)[:, 0]
            longitude_ranges = [
                (float(longitudes[longitudes >= 0].min()), 180),
                (-180, float(longitudes[longitudes < 0].max())),
            ]
        candidate_ids = set()
        for west, east in longitude_ranges:
            rows = self._db.execute("""
            SELECT c.grid_cell
               FROM geographic_rtree r
               JOIN cells c ON c.rowid=r.rowid
              WHERE r.minx <= ? AND r.maxx >= ?
                AND r.miny <= ? AND r.maxy >= ?
            """, (east, west, maxy, miny)).fetchall()
            candidate_ids.update(row[0] for row in rows)
        grids = []
        for grid in self.lookup(sorted(candidate_ids)).values():
            footprint = grid.geographic_footprint
            if footprint is None:
                raise ValueError(f"Registry cell {grid.grid_cell} has no official geographic geometry")
            # Exact official polygon intersection; bbox candidates alone are not
            # used to claim coverage.
            if geographic_predicate(geographic_geometry, footprint):
                grids.append(grid)
        return sorted(grids, key=lambda grid: grid.grid_cell)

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
    provenance = payload.get("grid_provenance")
    if not isinstance(provenance, dict) or any(
        provenance.get(key) != expected
        for key, expected in (
            ("dataset", GRID_DATASET), ("revision", GRID_REVISION),
            ("artifact", GRID_ARTIFACT), ("sha256", GRID_SHA256),
        )
    ):
        raise ValueError("Sequence plan does not pin the official Major TOM pixel-10m grid")
    if (provenance.get("license") != "CC-BY-SA-4.0"
            or not provenance.get("registry_uri")
            or not isinstance(provenance.get("registry_sha256"), str)
            or len(provenance["registry_sha256"]) != 64
            or not isinstance(provenance.get("registry_bytes"), int)
            or not provenance.get("registry_manifest_uri")):
        raise ValueError(
            "Sequence plan lacks the versioned official registry artifact identity"
        )
    cells = payload.get("grids")
    if not isinstance(cells, dict) or not cells:
        raise ValueError("Sequence plan contains no frozen official cell grids")
    for cell, record in cells.items():
        grid = grid_from_plan_record(record)
        if str(cell) != grid.grid_cell:
            raise ValueError("Frozen plan grid key differs from its official cell ID")
    plans = payload.get("plans")
    if not isinstance(plans, list) or not plans:
        raise ValueError("Sequence plan contains no source-defined plans")
    for plan in plans:
        cell = str(plan.get("cell_id", ""))
        if cell not in cells or plan.get("grid") != cells[cell]:
            raise ValueError(f"Sequence plan grid identity is missing or conflicting for {cell}")
    return payload, cells


def grid_from_plan_record(record):
    """Reconstruct a grid exclusively from its frozen official plan record."""
    required = {"grid_cell", "epsg", "width", "height", "transform_gdal",
                "source_identity", "footprint_wkb_hex",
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
        str(record["source_identity"]),
    )
    # Revalidate dimensions and transform/footprint consistency.
    checked = OfficialCellGrid.from_record({
        "grid_cell": grid.grid_cell, "utm_crs": grid.epsg,
        "utm_footprint": grid.projected_footprint,
        "geometry": grid.geographic_footprint,
        "geotransform": grid.transform,
    })
    if (checked.width, checked.height, checked.source_identity) != (
            grid.width, grid.height, grid.source_identity):
        raise ValueError("Frozen official cell-grid identity is inconsistent")
    return grid
