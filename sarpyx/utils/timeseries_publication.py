"""Publish freshly validated WorldSAR tiles into a durable timeseries dataset.

Only removes this run's native tiles after indexed, checksummed publication.
Existing scientific assets are never overwritten.

Use ``publish(PublicationOptions(...))`` or ``sarpyx publish-timeseries``.
This module has no dependency on a WorldSAR checkout or PBS.
"""
from __future__ import annotations

import json
import hashlib
import os
import shutil
import tempfile
from contextlib import nullcontext
from dataclasses import dataclass
from pathlib import Path

import zarr
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pyproj

from sarpyx.utils.timeseries_metadata import (
    annotation_documents, metadata_rows, processed_documents, product_id,
)
from sarpyx.utils.timeseries_membership import MembershipIndex, planned_edges, update_dataset_index
from sarpyx.utils.timeseries_integrity import dataset_lock, verify_checksums, write_checksums
from sarpyx.utils.timeseries_metadata import METADATA_SCHEMA, SOURCE_METADATA_SCHEMA, merge_source_metadata
from sarpyx.utils.timeseries_shared import (allocate_sequence, allocate_terrain, consolidate_store, create_shared_store, publish_slot, publish_terrain, register_optional_array, write_optional_slot)
from sarpyx.utils.timeseries import fingerprint, normalized_fields, terrain_track
from sarpyx.utils.timeseries_grid import (
    GRID_REVISION, SNAP_ALIGNMENT_CONVENTION, OfficialCellGrid,
    grid_from_plan_record, read_plan_grid,
)


@dataclass
class PublicationOptions:
    """Inputs/configuration for publishing one validated acquisition or pair.

    ``database`` and ``pairs`` are read-only source membership tables, not the
    output indexes. ``tiles`` must be inside this run's private ``run_dir``.
    Native tiles are removed only after successful indexed/checksummed export.
    """

    tiles: Path
    run_dir: Path
    dataset: Path
    database: Path
    pairs: Path
    kind: str
    product: tuple[Path, ...]
    run_id: str
    swath: str | None = None
    use_esd: bool = True
    pair_aoi_wkt: str | None = None
    pair_map_projection: str | None = None
    snaphu_coherence_floor: float | None = None
    unwrapped_resampling_method: str | None = None
    required_cell: tuple[str, ...] = ()
    discard_intermediates: bool = False
    sequence_plan: Path | None = None

    def __post_init__(self):
        if self.kind not in {"acquisition", "pair"}:
            raise ValueError("kind must be acquisition or pair")
        for name in ("tiles", "run_dir", "dataset", "database", "pairs"):
            setattr(self, name, Path(getattr(self, name)))
        self.product = tuple(Path(path) for path in self.product)
        self.required_cell = tuple(self.required_cell)
        if self.sequence_plan is None:
            raise ValueError("A frozen source sequence plan is required")
        self.sequence_plan = Path(self.sequence_plan)


def _acquisition_recipe(module, swath, grid):
    kwargs = {
        "timeseries_output": True,
        "timeseries_grid_resolution": grid.resolution,
        "official_cells": [grid],
    }
    from sarpyx.pipelines.single_product import s1_tops

    if module is s1_tops:
        kwargs["sentinel_swath"] = swath
    return module.steps(**kwargs)


def _pair_recipe(args, swath, grid):
    from sarpyx.pipelines.double_product import s1_insar

    return s1_insar.steps(
        timeseries_output=True, subswath=swath, use_esd=args.use_esd,
        timeseries_grid_resolution=grid.resolution,
        pixel_spacing_in_meter=grid.resolution,
        official_cells=[grid],
        mask_out_area_without_elevation=False,
        aoi_wkt=args.pair_aoi_wkt,
        map_projection=args.pair_map_projection or "AUTO:42001",
        snaphu_coherence_floor=args.snaphu_coherence_floor,
        unwrapped_resampling_method=args.unwrapped_resampling_method or "BILINEAR_INTERPOLATION",
    )


def _recipe_records(recipe):
    return [{"name": item.name, "params": item.params} for item in recipe]


def _code_digest():
    # Fingerprint the executing package, whether installed or used from source.
    # External compatibility wrappers and task/PBS paths are not dependencies.
    package = Path(__file__).resolve().parents[1]
    digest = hashlib.sha256()
    for path in sorted(package.rglob("*.py")):
        digest.update(path.relative_to(package.parent).as_posix().encode())
        digest.update(path.read_bytes())
    return digest.hexdigest()


def publish(args: PublicationOptions):
    """Publish one run and return its in-memory asset/membership summary.

    Accepts validated native tiles; it does not invoke SNAP, recompute features,
    or resample observations. Concurrent publishers share the dataset lock.
    """
    # One finalizer at a time, including native publication and index replacement.
    # No shared Parquet append from concurrent PBS workers.
    with dataset_lock(args.dataset):
        return _publish_batch(args)


def _publish_batch(args):
    """Validate a native batch and publish its slots to the shared stores."""
    import json
    import zarr

    from sarpyx.utils.timeseries_grid import OfficialCellGrid
    from sarpyx.utils.timeseries import normalized_fields
    from sarpyx.utils.timeseries_metadata import product_id

    dataset = args.dataset.resolve()
    for source_table in (args.database, args.pairs):
        if source_table.resolve().is_relative_to(dataset):
            raise ValueError("Source membership tables must be outside the output dataset")
    run = args.run_dir.resolve(strict=True)
    if dataset.is_relative_to(run) or run.is_relative_to(dataset):
        raise ValueError("Processing scratch and the published dataset must be separate")
    tile_root = args.tiles.resolve(strict=True)
    tile_root.relative_to(run)
    tiles = sorted(tile_root.rglob("*.zarr"))
    if not tiles:
        raise ValueError("No native tiles to publish")
    ids = [product_id(path) for path in args.product]
    if len(ids) != (2 if args.kind == "pair" else 1):
        raise ValueError("Expected one acquisition or two ordered pair products")
    payload, expected_grids = read_plan_grid(args.sequence_plan)
    shapes = {(record["height"], record["width"])
              for record in expected_grids.values()}
    if len(shapes) != 1:
        raise ValueError(
            "Official grid registry has variable cell dimensions; shared stores "
            "cannot represent this without explicit shape partitioning"
        )
    grid_height, grid_width = next(iter(shapes))
    grid_resolution = 10.0
    plans = payload.get("plans")
    if not isinstance(plans, list) or not plans:
        raise ValueError("Sequence plan contains no source-defined plans")
    s1 = dataset / "S1"
    stores_paths = [s1 / name for name in
                 ("acquisitions.zarr", "pairs.zarr", "terrain.zarr")]
    existing_stores = [path.exists() for path in stores_paths]
    if any(existing_stores) and not all(existing_stores):
        raise ValueError("Partial shared stores found; refusing unsafe repair")
    if (dataset / "checksums.sha256").exists():
        verify_checksums(dataset)
    membership_index = MembershipIndex(args.database, args.pairs, ids)
    source_docs = {
        identity: list(annotation_documents(product))
        for product, identity in zip(args.product, ids)
    }
    batch = {"index": [], "acquisition_metadata": [], "pair_metadata": [],
             "terrain_metadata": []}
    prepared = []
    for tile in tiles:
        native = zarr.open_group(str(tile), mode="r")
        cell = str(native.attrs.get("tile", ""))
        if cell not in expected_grids:
            raise ValueError(f"Cell {cell} is absent from the frozen official grid plan")
        # Native batch cuts can include cells outside the read-only source
        # membership subset. Those are not sequence plans and are simply skipped.
        if not membership_index.for_cell(cell):
            continue
        relative = tile.relative_to(tile_root)
        path_swaths = [part for part in relative.parts[:-1]
                       if part in {"IW1", "IW2", "IW3"}]
        swath = args.swath or (path_swaths[-1] if path_swaths else "SM")
        candidates = [
            plan for plan in plans
            if plan.get("cell_id") == cell and plan.get("swath") == swath
            and plan.get("grid") == expected_grids[cell]
            and all(name in [row["product_name"] for row in plan["products"]]
                    for name in ids)
        ]
        if len(candidates) != 1:
            raise ValueError(f"Expected exactly one frozen plan for {cell}/{swath}/{ids}, got {len(candidates)}")
        plan = candidates[0]
        memberships = [
            row for row in membership_index.for_cell(cell)
            if row.get("series_id") == plan["series_id"]
            and row.get("modality_id") == plan["modality_id"]
        ]
        if not memberships:
            raise ValueError(f"No source membership for planned sequence {cell}/{swath}")
        grid = grid_from_plan_record(expected_grids[cell])
        bands = native["bands"]
        band_names = list(bands.array_keys())
        native_shape = tuple(bands[band_names[0]].shape)
        grid.validate_raster(
            cell_id=cell, crs=native.attrs.get("epsg"), shape=native_shape,
            transform=native.attrs.get("transform"),
        )
        normalized, _, _ = normalized_fields(native, args.kind)
        if args.kind == "pair" and not {
            "unwrapped_phase_topo", "unwrapped_phase_defo",
        } <= set(normalized):
            raise ValueError("Pair publication requires both validated unwrapping outputs")
        if args.kind == "pair" and "interferogram" not in normalized:
            raise ValueError("Timeseries pairs require complex interferogram outputs")
        metadata, original_documents = [], []
        for index, (product, identity) in enumerate(zip(args.product, ids)):
            documents = source_docs[identity]
            original_documents.append((identity, documents))
            role = ("acquisition" if args.kind == "acquisition" else
                    "reference" if index == 0 else "secondary")
        processed = list(processed_documents(run))
        if args.kind == "pair" and not processed:
            raise ValueError("Missing processed pair metadata")
        if processed:
            metadata.extend(metadata_rows(
                "__".join(ids), processed, role=f"{args.kind}_processing",
                geometry_documents=() if args.kind == "pair" else
                [document for _, docs in original_documents for document in docs],
            ))
        processing = {
            "source_code_sha256": _code_digest(),
            "pipeline": "s1_insar" if args.kind == "pair" else "s1_tops/s1_strip",
            "use_esd": args.use_esd if args.kind == "pair" else None,
            "sentinel_swath": swath if args.kind == "acquisition" else None,
            "snap_version": os.environ.get("SNAP_VERSION", "not recorded"),
            "snap_alignment_convention": SNAP_ALIGNMENT_CONVENTION,
            "snap_grid_origin_policy": "derived from frozen official GDAL affine",
        }
        if args.kind == "pair":
            topo_attrs = normalized["unwrapped_phase_topo"][2]
            defo_attrs = normalized["unwrapped_phase_defo"][2]
            processing["unwrapping"] = {
                "topo": topo_attrs,
                "defo": defo_attrs,
            }
        from sarpyx.pipelines.single_product import s1_strip, s1_tops
        if args.kind == "pair":
            recipe = _pair_recipe(
                args, swath, grid,
            )
        else:
            module = s1_tops if "_IW_" in ids[0] else s1_strip
            processing["pipeline"] = "s1_tops" if module is s1_tops else "s1_strip"
            recipe = _acquisition_recipe(
                module, swath, grid,
            )
        processing["recipe"] = _recipe_records(recipe)
        prepared.append((tile, cell, swath, plan, grid, memberships, metadata,
                         original_documents, processing))

    dataset.mkdir(parents=True, exist_ok=True)
    grid_copy = dataset / "grid-provenance.json"
    grid_bytes = json.dumps(payload["grid_provenance"], sort_keys=True,
                            indent=2).encode() + b"\n"
    if grid_copy.exists() and grid_copy.read_bytes() != grid_bytes:
        raise ValueError("Dataset official grid provenance differs; use a separate output root")
    store_grid_records = {
        cell: {
            key: record[key] for key in (
                "grid_cell", "epsg", "height", "width", "transform_gdal",
                "source_identity",
            )
        }
        for cell, record in expected_grids.items()
    }
    store_groups = _open_or_create(
        dataset, grid_height, grid_width, grid_resolution,
        grid_provenance=payload["grid_provenance"],
        grid_records=store_grid_records,
    )
    if not grid_copy.exists():
        temporary = grid_copy.with_name(f".{grid_copy.name}.writing")
        temporary.write_bytes(grid_bytes)
        temporary.replace(grid_copy)
    _register_grid_records(store_groups, store_grid_records)
    for product_name, documents in source_docs.items():
        merge_source_metadata(dataset / "S1" / "source_metadata.parquet",
                              product_name, documents)
    records = []
    skipped_cells = set()
    for tile, cell, swath, plan, grid, memberships, metadata, source_docs, processing in prepared:
        for membership in memberships:
            record = publish_shared_tile(
                tile, dataset, plan=plan, kind=args.kind, product_ids=ids,
                grid=grid, membership=membership, metadata=metadata,
                    original_documents=source_docs, processing=processing,
                run_dir=run, lock_held=True, batch=batch, stores=store_groups,
            )
            records.append(record)
    if not records:
        raise ValueError(f"No processed {args.kind} cells match source memberships")
    missing = set(args.required_cell) - {row["cell_id"] for row in records}
    if missing:
        raise ValueError(f"Required cells absent from source-assigned outputs: {sorted(missing)}")
    update_dataset_index(dataset, args.kind, batch["index"])
    other_kind = "pair" if args.kind == "acquisition" else "acquisition"
    update_dataset_index(dataset, other_kind, [])
    for kind in ("acquisition", "pair"):
        _merge_flat_table(dataset / "S1" / f"{kind}_metadata.parquet",
                          batch[f"{kind}_metadata"])
    _merge_flat_table(dataset / "S1" / "terrain_metadata.parquet",
                      batch["terrain_metadata"])
    for store in stores_paths:
        consolidate_store(store)
    write_checksums(dataset)
    for tile, *_ in prepared:
        if tile.exists():
            import shutil
            shutil.rmtree(tile)
    if args.discard_intermediates:
        for dim in sorted(run.rglob("*.dim")):
            data = dim.with_suffix(".data")
            if data.is_symlink():
                data.unlink()
            elif data.is_dir():
                import shutil
                shutil.rmtree(data)
            dim.unlink()
    print(f"Published {len(records)} shared-array slots to {dataset}")
    return {
        "kind": args.kind, "assets": records,
        "tiles": sorted({row["cell_id"] for row in records}),
    }

def _merge_flat_table(path, rows):
    """Atomically merge scalar metadata rows and reject semantic conflicts."""
    previous = pq.read_table(path).to_pylist() if path.exists() else []
    records = {}
    key_fields = (
        "role", "observation_id", "sequence_index", "step_index",
        "edge_index", "terrain_sample_index", "cell_id", "swath", "section",
        "source", "record_index", "path", "unit", "field",
    )
    for row in [*previous, *rows]:
        value = {field.name: row.get(field.name) for field in METADATA_SCHEMA}
        key = tuple(value.get(name) for name in key_fields)
        if key in records and records[key] != value:
            raise ValueError(f"Conflicting scalar metadata: {key}")
        records[key] = value
    table = pa.Table.from_pylist(
        [records[key] for key in sorted(records, key=lambda x: tuple("" if v is None else str(v) for v in x))],
        schema=METADATA_SCHEMA,
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.writing")
    pq.write_table(table, temporary, compression="zstd")
    temporary.replace(path)


def _open_or_create(dataset, height, width, resolution, *,
                    grid_provenance, grid_records):
    s1 = dataset / "S1"
    s1.mkdir(parents=True, exist_ok=True)
    paths = {
        "acquisition": s1 / "acquisitions.zarr",
        "pair": s1 / "pairs.zarr",
        "terrain": s1 / "terrain.zarr",
    }
    exists = {key: path.exists() for key, path in paths.items()}
    created = not any(exists.values())
    if any(exists.values()) and not all(exists.values()):
        raise ValueError("Partial shared stores found; refusing unsafe repair")
    if created and (
        any((dataset / name).exists() for name in (
            "grid.geojson", "database.parquet", "pairs.parquet",
        )) or any(s1.iterdir())
    ):
        raise ValueError(
            "Existing dataset does not contain official shared stores; "
            "use a fresh output root"
        )
    if not created and (
        not (dataset / "database.parquet").exists()
        or not (dataset / "pairs.parquet").exists()
    ):
        raise ValueError("Existing dataset is missing a required top-level index")
    if created:
        for key in ("acquisition", "pair", "terrain"):
            role = {"acquisition": "acquisitions", "pair": "pairs"}.get(key, key)
            create_shared_store(
                paths[key], role, height, width, resolution=resolution,
                grid_provenance=grid_provenance, grid_records=grid_records,
            )
    for name, schema in (
        ("source_metadata.parquet", SOURCE_METADATA_SCHEMA),
        ("acquisition_metadata.parquet", METADATA_SCHEMA),
        ("pair_metadata.parquet", METADATA_SCHEMA),
        ("terrain_metadata.parquet", METADATA_SCHEMA),
    ):
        path = s1 / name
        if created and not path.exists():
            temporary = path.with_name(f".{path.name}.writing")
            pq.write_table(pa.Table.from_pylist([], schema=schema), temporary,
                           compression="zstd")
            temporary.replace(path)
        elif not path.exists():
            raise ValueError(f"Existing dataset is missing required metadata table: {path}")
    groups = {}
    existing_grid_records = {}
    for key, path in paths.items():
        group = zarr.open_group(str(path), mode="r" if not created else "a",
                                use_consolidated=False)
        if not created:
            if group.attrs.get("grid_authority") != "Major-TOM/Spatial-Reference-Grid":
                raise ValueError("Existing shared store uses an unsupported legacy grid")
            if group.attrs.get("grid_provenance") != grid_provenance:
                raise ValueError("Existing shared store pins a different official grid artifact")
            for cell, record in group.attrs.get("grid_records", {}).items():
                previous = existing_grid_records.setdefault(cell, record)
                if previous != record:
                    raise ValueError(f"Existing stores conflict on official cell {cell}")
                if cell in grid_records and grid_records[cell] != record:
                    raise ValueError(f"Existing store official grid identity differs for {cell}")
        groups[key] = group
    if ("step_count" not in groups["acquisition"]
            or "edge_count" not in groups["pair"]
            or "step_count" not in groups["pair"]
            or groups["pair"]["reference_step"].ndim != 2):
        raise ValueError("Existing stores lack per-sequence lengths; use a fresh output root")
    for group in groups.values():
        expected = (int(height), int(width), float(resolution))
        actual = (int(group.attrs.get("height", -1)),
                  int(group.attrs.get("width", -1)),
                  float(group.attrs.get("resolution_m", float("nan"))))
        if actual != expected:
            raise ValueError(
                f"Existing store grid settings {actual} differ from requested {expected}"
            )
    if not created:
        groups = {
            key: zarr.open_group(str(path), mode="a", use_consolidated=False)
            for key, path in paths.items()
        }
    return groups


def _register_grid_records(groups, grid_records):
    merged = {}
    for group in groups.values():
        for cell, record in group.attrs.get("grid_records", {}).items():
            previous = merged.setdefault(cell, record)
            if previous != record:
                raise ValueError(f"Existing stores conflict on official cell {cell}")
    for cell, record in grid_records.items():
        if cell in merged and merged[cell] != record:
            raise ValueError(f"Existing store official grid identity differs for {cell}")
        merged[cell] = record
    for group in groups.values():
        group.attrs["grid_records"] = merged


def _table_rows(metadata, *, role, observation_id, sequence_index,
                step_index=None, edge_index=None, terrain_sample_index=None,
                cell_id, swath):
    rows = []
    for row in metadata:
        rows.append({
            **row, "role": row.get("role") or role,
            "observation_id": row.get("observation_id") or observation_id,
            "sequence_index": sequence_index,
            "step_index": step_index, "edge_index": edge_index,
            "terrain_sample_index": terrain_sample_index,
            "cell_id": cell_id, "swath": swath,
        })
    return rows


def publish_shared_tile(source, dataset, *, plan, kind, product_ids, grid,
                        membership, metadata=(), original_documents=(),
                        processing=None, run_dir=None, lock_held=False, batch=None,
                        stores=None):
    """Write one validated native tile into the shared arrays.

    The caller supplies resolved ordered products/pair endpoints and canonical grid.
    No data is published when the plan, tile geometry, or pair unwrap outputs
    fail validation.
    """
    source, dataset = Path(source), Path(dataset)
    if not isinstance(grid, OfficialCellGrid):
        raise TypeError("grid must be an OfficialCellGrid")
    if kind not in {"acquisition", "pair"}:
        raise ValueError("kind must be acquisition or pair")
    ids = [product_id(value) for value in product_ids]
    if len(ids) != (1 if kind == "acquisition" else 2):
        raise ValueError("Expected one acquisition product or two ordered pair products")
    if plan.get("cell_id") != grid.grid_cell or not plan.get("products"):
        raise ValueError("A nonempty ordered sequence for this cell is required")
    if plan.get("grid") != grid.to_plan_record():
        raise ValueError("Frozen plan cell grid differs from the publication grid")
    products = [row["product_name"] for row in plan["products"]]
    if len(set(products)) != len(products):
        raise ValueError("Sequence plan products must be unique")
    edges = planned_edges(plan)
    if kind == "acquisition":
        if ids[0] not in products:
            raise ValueError(f"Product is not assigned to this sequence: {ids[0]}")
        step = products.index(ids[0])
        edge = None
        observation_id = ids[0]
    else:
        if ids[0] not in products or ids[1] not in products:
            raise ValueError("Pair endpoints must belong to the same frozen sequence")
        reference, secondary = products.index(ids[0]), products.index(ids[1])
        edge_row = next((row for row in edges
                         if (row["reference_step"], row["secondary_step"])
                         == (reference, secondary)), None)
        if edge_row is None:
            raise ValueError("Pair endpoints are not an edge in this sequence")
        step, edge = None, edge_row["edge_index"]
        observation_id = f"{ids[0]}__{ids[1]}"

    native = zarr.open_group(str(source), mode="r")
    attrs = dict(native.attrs)
    cell = str(attrs.get("tile", ""))
    band_group = native["bands"]
    band_names = list(band_group.array_keys())
    shape = tuple(band_group[band_names[0]].shape)
    grid.validate_raster(cell_id=cell, crs=attrs.get("epsg"), shape=shape,
                  transform=attrs.get("transform"))
    fields, elevation, _ = normalized_fields(native, kind)
    if kind == "pair" and not {
        "unwrapped_phase_topo", "unwrapped_phase_defo",
    } <= set(fields):
        raise ValueError("Pair publication requires validated TOPO and DEFO unwrapped phases")
    if kind == "pair":
        for name in ("unwrapped_phase_topo", "unwrapped_phase_defo"):
            if not np.isfinite(fields[name][0]).any():
                raise ValueError(f"Pair output {name} is unavailable or contains no real values")
    pols = [str(value) for value in fields["pol"][0].tolist()]
    fixed_pol = {name: index for index, name in enumerate(("HH", "HV", "VH", "VV"))}
    if not set(pols) <= set(fixed_pol):
        raise ValueError(f"Unsupported polarization labels: {pols}")
    processing = dict(processing or {})
    processing["grid"] = grid.to_plan_record()
    processing_fingerprint = fingerprint(processing)
    asset_arrays = {name: value[0] for name, value in fields.items()
                    if name != "pol"}
    asset_id = fingerprint({
        "kind": kind, "cell_id": cell,
        "swath": plan["swath"], "observation_id": observation_id,
        "field_schema": {name: {"dims": dims, "attrs": attrs}
                         for name, (_, dims, attrs) in fields.items()},
        "processing_fingerprint": processing_fingerprint,
    }, asset_arrays)
    if run_dir is not None:
        Path(source).resolve().relative_to(Path(run_dir).resolve())

    with (nullcontext() if lock_held else dataset_lock(dataset)):
        dataset.mkdir(parents=True, exist_ok=True)
        if not lock_held and (dataset / "checksums.sha256").exists():
            verify_checksums(dataset)
        if stores is None:
            cell_record = {
                key: value for key, value in grid.to_plan_record().items()
                if key in {"grid_cell", "epsg", "height", "width",
                           "transform_gdal", "source_identity"}
            }
            stores = _open_or_create(
                dataset, grid.height, grid.width, grid.resolution,
                grid_provenance={
                    "dataset": "Major-TOM/Spatial-Reference-Grid",
                    "revision": GRID_REVISION,
                    "artifact": "global/MT_grid_10km_global_pixel_10m.parquet",
                    "sha256": "38469aad684afd5fe94a2611625d7882545f670f7541b0f9130aa02afbeacb02",
                },
                grid_records={cell: cell_record},
            )
            _register_grid_records(stores, {cell: cell_record})
        sequence_index = allocate_sequence(
            stores["acquisition"], stores["pair"], plan, epsg=grid.epsg,
            transform=grid.affine, tracks=plan.get("tracks"),
        )
        terrain_index = None
        if kind == "acquisition":
            source_metadata = next(
                (documents for source_product, documents in original_documents
                 if source_product == ids[0]), ())
            track_records = (metadata_rows(ids[0], source_metadata, role="acquisition")
                             if source_metadata else metadata)
            track = terrain_track(attrs, track_records)
            stores["acquisition"]["track"][sequence_index, step] = track
            if str(stores["acquisition"]["track"][sequence_index, step]) != track:
                raise ValueError("Track coordinate read-back failed")
        if kind == "acquisition" and elevation is not None:
            terrain_data, terrain_attrs = elevation
            terrain_valid = np.isfinite(terrain_data)
            nodata = terrain_attrs.get("nodata")
            if nodata is not None:
                terrain_valid &= terrain_data != nodata
            terrain_provenance = {
                "dem": processing.get("dem", {}),
                "source_band_attributes": terrain_attrs,
                "sampling_policy": "first compatible full-cell sample; valid support must cover later requests",
                "processing": processing.get("recipe", []),
            }
            provenance_text = json.dumps(
                terrain_provenance, sort_keys=True, default=str, separators=(",", ":"))
            terrain_index = allocate_terrain(
                stores["terrain"], cell_id=cell, track=track, swath=plan["swath"],
                source_acquisition_id=ids[0], epsg=grid.epsg,
                transform=grid.affine,
            )
            terrain_meta_path = dataset / "S1" / "terrain_metadata.parquet"
            previous = pq.read_table(
                terrain_meta_path,
                filters=[("terrain_sample_index", "=", terrain_index)],
            ).to_pylist() if terrain_meta_path.exists() else []
            existing_provenance = next(
                (row.get("value") for row in previous
                 if row.get("field") == "terrain_provenance_json"), None)
            if existing_provenance is not None and existing_provenance != provenance_text:
                raise ValueError("Existing terrain DEM/source-band provenance is incompatible")
            written = publish_terrain(
                stores["terrain"], sample_index=terrain_index,
                elevation=terrain_data, valid=terrain_valid)
            if written and existing_provenance is None:
                terrain_row = {
                    "role": "terrain", "observation_id": ids[0],
                    "terrain_sample_index": terrain_index,
                    "cell_id": cell, "swath": plan["swath"],
                    "section": "terrain", "record_index": 0,
                    "field": "terrain_provenance_json", "value": provenance_text,
                }
                if batch is not None:
                    batch["terrain_metadata"].append(terrain_row)
                else:
                    _merge_flat_table(terrain_meta_path, [terrain_row])
        target = stores["acquisition"] if kind == "acquisition" else stores["pair"]
        polar_payload = {}
        science_names = (
            ("gslc", "finite_support") if kind == "acquisition" else
            ("interferogram", "coherence", "finite_support",
             "unwrapped_phase_topo", "unwrapped_phase_defo")
        )
        for name in science_names:
            if name not in fields:
                continue
            value = fields[name][0][0]
            polar_payload[name] = {
                fixed_pol[pol]: value[pols.index(pol)]
                for pol in pols
            }
        required = ({"gslc", "finite_support"} if kind == "acquisition" else
                    {"interferogram", "coherence", "finite_support",
                       "unwrapped_phase_topo", "unwrapped_phase_defo"})
        step_or_edge = step if kind == "acquisition" else edge
        publish_slot(
            target, row=sequence_index, slot=step_or_edge, kind=kind,
            polarization_data=polar_payload, required_arrays=required,
            identity=observation_id if kind == "acquisition"
            else f"{ids[0]}__{ids[1]}",
            terrain_sample_index=terrain_index,
        )
        if kind == "acquisition":
            for name, (value, _, field_attrs) in fields.items():
                if name in {"gslc", "finite_support", "pol"}:
                    continue
                variable = name
                register_optional_array(
                    target, variable, dtype=value.dtype, attributes=field_attrs,
                )
                write_optional_slot(target, variable, row=sequence_index,
                                    slot=step, data=value[0])
        record = {
            **membership,
            "cell_id": cell, "swath": plan["swath"], "kind": kind,
            "observation_id": observation_id,
            "sequence_index": sequence_index,
            "step_index": step, "edge_index": edge,
            "terrain_sample_index": terrain_index,
            "asset_id": asset_id,
            "uri": "S1/acquisitions.zarr" if kind == "acquisition" else "S1/pairs.zarr",
            "metadata_uri": "S1/acquisition_metadata.parquet" if kind == "acquisition"
            else "S1/pair_metadata.parquet",
            "terrain_uri": "S1/terrain.zarr" if terrain_index is not None else None,
            "processing_fingerprint": processing_fingerprint,
            "product_name": ids[0] if kind == "acquisition" else None,
            "master_product_name": ids[0] if kind == "pair" else None,
            "slave_product_name": ids[1] if kind == "pair" else None,
            "height": shape[0], "width": shape[1],
            "grid_source_identity": grid.source_identity,
            "grid_transform_gdal": json.dumps(
                grid.transform, separators=(",", ":")
            ),
            "grid_revision": GRID_REVISION,
            "grid_epsg": grid.epsg, "grid_height": grid.height,
            "grid_width": grid.width,
        }
        table_rows = _table_rows(
            metadata, role=kind, observation_id=observation_id,
            sequence_index=sequence_index,
            step_index=step, edge_index=edge,
            terrain_sample_index=terrain_index, cell_id=cell, swath=plan["swath"],
        )
        table_rows.append({
            "role": kind, "observation_id": observation_id,
            "sequence_index": sequence_index,
            "step_index": step, "edge_index": edge,
            "terrain_sample_index": terrain_index, "cell_id": cell,
            "swath": plan["swath"], "section": "publication",
            "record_index": 0, "field": "asset_id", "value": asset_id,
        })
        table_rows.append({
            "role": kind, "observation_id": observation_id,
            "sequence_index": sequence_index, "step_index": step,
            "edge_index": edge, "terrain_sample_index": terrain_index,
            "cell_id": cell, "swath": plan["swath"],
            "section": "processing", "record_index": 0,
            "field": "processing_recipe_json",
            "value": json.dumps(processing, sort_keys=True, default=str,
                                separators=(",", ":")),
        })
        metadata_path = dataset / record["metadata_uri"]
        if batch is not None:
            batch["index"].append(record)
            batch[f"{kind}_metadata"].extend(table_rows)
        else:
            _merge_flat_table(metadata_path, table_rows)
            update_dataset_index(dataset, kind, [record])
            other = "pair" if kind == "acquisition" else "acquisition"
            other_path = dataset / ("pairs.parquet" if other == "pair" else "database.parquet")
            if not other_path.exists():
                update_dataset_index(dataset, other, [])
        if not lock_held:
            for store_path in (
                dataset / "S1" / "acquisitions.zarr",
                dataset / "S1" / "pairs.zarr",
                dataset / "S1" / "terrain.zarr",
            ):
                consolidate_store(store_path)
            write_checksums(dataset)
    return record
