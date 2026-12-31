"""Publish freshly validated WorldSAR tiles into a durable timeseries dataset.

Only removes this run's native tiles after indexed publication. Finalize the
checksum inventory once all publishers have succeeded, then verify it strictly.
Existing scientific assets are never overwritten.

Use ``publish(PublicationOptions(...))`` or ``sarpyx publish-timeseries``.
This module has no dependency on a WorldSAR checkout or PBS.
"""
from __future__ import annotations

import json
import os
import shutil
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
from sarpyx.utils.timeseries_membership import planned_edges, update_dataset_index
from sarpyx.utils.timeseries_integrity import dataset_lock
from sarpyx.utils.timeseries_metadata import METADATA_SCHEMA, SOURCE_METADATA_SCHEMA, merge_source_metadata
from sarpyx.utils.timeseries_shared import (allocate_sequence, allocate_terrain, consolidate_store, create_shared_store, publish_slot, publish_terrain, register_optional_array, write_optional_slot)
from sarpyx.utils.timeseries import normalized_fields, terrain_track
from sarpyx.utils._parquet import replace_parquet_atomically
from sarpyx.utils.timeseries_grid import (
    SNAP_ALIGNMENT_CONVENTION, OfficialCellGrid,
    merge_dataset_grid, read_plan_grid,
)


@dataclass
class PublicationOptions:
    """Inputs/configuration for publishing one validated acquisition or pair.

    ``tiles`` must be inside this run's private ``run_dir``. Native tiles are
    removed only after successful indexed publication.
    """

    tiles: Path
    run_dir: Path
    dataset: Path
    kind: str
    product: tuple[Path, ...]
    swath: str | None = None
    required_cell: tuple[str, ...] = ()
    discard_intermediates: bool = False
    sequence_plan: Path | None = None

    def __post_init__(self):
        if self.kind not in {"acquisition", "pair"}:
            raise ValueError("kind must be acquisition or pair")
        for name in ("tiles", "run_dir", "dataset"):
            setattr(self, name, Path(getattr(self, name)))
        self.product = tuple(Path(path) for path in self.product)
        self.required_cell = tuple(self.required_cell)
        if self.sequence_plan is None:
            raise ValueError("A frozen source sequence plan is required")
        self.sequence_plan = Path(self.sequence_plan)


def publish(args: PublicationOptions):
    """Publish one run and return its in-memory asset/membership summary.

    Accepts validated native tiles; it does not invoke SNAP, recompute features,
    or resample observations. Concurrent publishers share the dataset lock.
    """
    # One finalizer at a time, including native publication and index replacement.
    # No shared Parquet append from concurrent PBS workers.
    with dataset_lock(args.dataset):
        return _publish_batch(args)


def _validated_native_fields(native, grid, kind):
    """Validate/read one native tile before writes, with memory bounded per tile."""
    attrs = dict(native.attrs)
    bands = native["bands"]
    names = list(bands.array_keys())
    if not names:
        raise ValueError(f"Native tile has no raster bands: {attrs.get('tile')}")
    for name in names:
        array = bands[name]
        if len(array.shape) != 2 or any(int(size) <= 0 for size in array.shape):
            raise ValueError(f"Native band {name} has invalid raster shape {array.shape}")
        chunks = tuple(int(size) for size in array.chunks)
        if len(chunks) != 2 or any(size <= 0 for size in chunks):
            raise ValueError(f"Native band {name} has invalid chunk geometry {chunks}")
        initialized = getattr(array, "nchunks_initialized", None)
        total = getattr(array, "nchunks", None)
        if initialized is None or total is None or int(initialized) != int(total):
            raise ValueError(
                f"Native band {name} has incomplete stored chunks ({initialized}/{total})"
            )
    shape = tuple(bands[names[0]].shape)
    grid.validate_raster(
        cell_id=str(attrs.get("tile", "")), crs=attrs.get("epsg"),
        shape=shape, transform=attrs.get("transform"),
    )
    fields, elevation, _ = normalized_fields(native, kind)
    pols = [str(value) for value in fields["pol"][0].tolist()]
    if not set(pols) <= {"HH", "HV", "VH", "VV"}:
        raise ValueError(f"Unsupported polarization labels: {pols}")
    if kind == "pair":
        required = {
            "interferogram", "coherence", "finite_support",
            "unwrapped_phase_topo", "unwrapped_phase_defo",
        }
        missing = required - set(fields)
        if missing:
            raise ValueError(f"Pair publication is missing required fields: {sorted(missing)}")
        signal = fields["interferogram"][0][0]
        coherence = fields["coherence"][0][0]
        support = fields["finite_support"][0][0]
        if signal.shape != coherence.shape or support.shape != signal.shape:
            raise ValueError("Pair signal, coherence and support shapes differ")
        signal_support = (
            support & (coherence > 0) & (coherence <= 1) & (np.abs(signal) > 0)
        )
        for pol_index in range(signal.shape[0]):
            valid = signal_support[pol_index]
            if not valid.any():
                raise ValueError(
                    f"Pair polarization {pol_index} has no valid IFG/coherence support"
                )
            for name in ("unwrapped_phase_topo", "unwrapped_phase_defo"):
                phase = fields[name][0][0, pol_index]
                if phase.shape != valid.shape or not np.isfinite(phase[valid]).any():
                    raise ValueError(
                        f"Pair output {name} has no valid samples on IFG support "
                        f"for polarization {pol_index}"
                    )
    return fields, elevation, shape


def _publish_batch(args):
    """Validate a native batch and publish its slots to the shared stores."""
    import json
    import zarr

    from sarpyx.utils.timeseries_metadata import product_id

    dataset = args.dataset.resolve()
    run = args.run_dir.resolve(strict=True)
    execution_path = run / "execution.json"
    execution = None
    if execution_path.is_file():
        with execution_path.open(encoding="utf-8") as stream:
            execution = json.load(stream)
        if not isinstance(execution, dict) or not isinstance(
            execution.get("parameters"), dict
        ):
            raise ValueError(f"Invalid executed processing record: {execution_path}")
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
    shapes = {(grid.height, grid.width) for grid in expected_grids.values()}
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
    if all(existing_stores):
        required_tables = [
            dataset / "database.parquet", dataset / "pairs.parquet",
            *[s1 / f"{kind}_metadata.parquet"
              for kind in ("source", "acquisition", "pair", "terrain")],
        ]
        if any(not path.is_file() for path in required_tables):
            raise ValueError("Existing dataset is missing an index or metadata table")
        for path in stores_paths:
            group = zarr.open_group(str(path), mode="r", use_consolidated=False)
            actual = (
                int(group.attrs.get("height", -1)),
                int(group.attrs.get("width", -1)),
                float(group.attrs.get("resolution_m", float("nan"))),
            )
            expected = (grid_height, grid_width, grid_resolution)
            if actual != expected:
                raise ValueError(
                    f"Existing store grid settings {actual} differ from requested {expected}"
                )
    source_docs = {
        identity: list(annotation_documents(product))
        for product, identity in zip(args.product, ids)
    }
    processed = list(processed_documents(run))
    if args.kind == "pair" and not processed:
        raise ValueError("Missing processed pair metadata")
    batch = {"index": [], "acquisition_metadata": [], "pair_metadata": [],
             "terrain_metadata": []}
    prepared = []
    seen_outputs = set()
    for tile in tiles:
        native = zarr.open_group(str(tile), mode="r")
        cell = str(native.attrs.get("tile", ""))
        if cell not in expected_grids:
            raise ValueError(f"Cell {cell} is absent from the frozen official grid plan")
        relative = tile.relative_to(tile_root)
        path_swaths = [part for part in relative.parts[:-1]
                       if part in {"IW1", "IW2", "IW3"}]
        swath = args.swath or (path_swaths[-1] if path_swaths else "SM")
        output_key = (cell, swath)
        if output_key in seen_outputs:
            raise ValueError(f"Duplicate physical tile output for {cell}/{swath}")
        seen_outputs.add(output_key)
        candidates = [
            plan for plan in plans
            if plan.get("cell_id") == cell and plan.get("swath") == swath
            and all(name in [row["product_name"] for row in plan["products"]]
                    for name in ids)
        ]
        if len(candidates) != 1:
            raise ValueError(f"Expected exactly one frozen plan for {cell}/{swath}/{ids}, got {len(candidates)}")
        plan = candidates[0]
        if args.kind == "acquisition":
            membership = next(
                row for row in plan["products"] if row["product_name"] == ids[0]
            )
        else:
            matching_edges = [
                edge for edge in plan["edges"]
                if edge.get("master_product_name") == ids[0]
                and edge.get("slave_product_name") == ids[1]
            ]
            if len(matching_edges) != 1:
                raise ValueError(f"No unique planned pair membership for {cell}/{swath}/{ids}")
            membership = matching_edges[0]
        membership = {
            key: value for key, value in membership.items()
            if key not in {"step_index", "edge_index", "reference_step",
                           "secondary_step", "product_name", "time"}
        }
        grid = expected_grids[cell]
        # Reject malformed native data before creating any shared stores.
        # A failed first publisher must not poison later workers.
        _validated_native_fields(native, grid, args.kind)
        metadata, original_documents = [], []
        for index, (product, identity) in enumerate(zip(args.product, ids)):
            documents = source_docs[identity]
            original_documents.append((identity, documents))
            role = ("acquisition" if args.kind == "acquisition" else
                    "reference" if index == 0 else "secondary")
        if processed:
            metadata.extend(metadata_rows(
                "__".join(ids), processed, role=f"{args.kind}_processing",
                geometry_documents=() if args.kind == "pair" else
                [document for _, docs in original_documents for document in docs],
            ))
        processing = {
            "pipeline": (
                execution["pipeline"] if execution is not None else
                "s1_insar" if args.kind == "pair" else
                "s1_tops" if "_IW_" in ids[0] else "s1_strip"
            ),
            "sentinel_swath": swath if args.kind == "acquisition" else None,
            "snap_alignment_convention": SNAP_ALIGNMENT_CONVENTION,
            "snap_grid_origin_policy": "derived from frozen official GDAL affine",
        }
        if execution is not None:
            processing["executed"] = execution
        elif os.environ.get("SNAP_VERSION"):
            processing["snap_version"] = os.environ["SNAP_VERSION"]
        prepared.append((tile, cell, swath, plan, grid, membership, metadata,
                         original_documents, processing))

    missing = set(args.required_cell) - {item[1] for item in prepared}
    if missing:
        raise ValueError(
            f"Required cells absent from source-assigned outputs: {sorted(missing)}"
        )

    # Validate every sequence and occupied acquisition track against existing
    # stores before changing the official-grid authority, store layout, or
    # checksum inventory. In particular, an expanded frozen plan must not
    # partially publish grid definitions when an older slot rejects the batch.
    if all(existing_stores):
        readonly_stores = {
            "acquisition": zarr.open_group(
                str(s1 / "acquisitions.zarr"), mode="r", use_consolidated=False,
            ),
            "pair": zarr.open_group(
                str(s1 / "pairs.zarr"), mode="r", use_consolidated=False,
            ),
        }
        for (tile, _cell, _swath, plan, grid, _membership, metadata,
             original_documents, _processing) in prepared:
            sequence_index = allocate_sequence(
                readonly_stores["acquisition"], readonly_stores["pair"], plan,
                epsg=grid.epsg, transform=grid.affine,
                tracks=plan.get("tracks"), validate_only=True,
            )
            if args.kind != "acquisition" or sequence_index is None:
                continue
            products_for_plan = [
                row["product_name"] for row in plan["products"]
            ]
            step = products_for_plan.index(ids[0])
            native = zarr.open_group(str(tile), mode="r")
            source_metadata = next(
                (documents for source_product, documents in original_documents
                 if source_product == ids[0]), (),
            )
            track_records = (
                metadata_rows(ids[0], source_metadata, role="acquisition")
                if source_metadata else metadata
            )
            track = terrain_track(dict(native.attrs), track_records)
            _validate_track_coordinate(
                readonly_stores["acquisition"]["track"],
                sequence_index, step, track,
            )

    dataset.mkdir(parents=True, exist_ok=True)
    has_existing_store = any(
        (dataset / item).exists()
        for item in ("database.parquet", "pairs.parquet", "S1")
    )
    if has_existing_store:
        # Existing-store validation is read-only and must precede any authority
        # or checksum-inventory mutation.
        store_groups = _open_or_create(
            dataset, grid_height, grid_width, grid_resolution,
        )
        merge_dataset_grid(dataset, payload["grid_source"], expected_grids)
    else:
        merge_dataset_grid(dataset, payload["grid_source"], expected_grids)
        store_groups = _open_or_create(
            dataset, grid_height, grid_width, grid_resolution,
        )
    records = []
    for tile, cell, swath, plan, grid, membership, metadata, original_docs, processing in prepared:
        record = _publish_tile(
            tile, dataset, plan=plan, kind=args.kind, product_ids=ids,
            grid=grid, membership=membership, metadata=metadata,
            original_documents=original_docs, processing=processing,
            run_dir=run, batch=batch, stores=store_groups,
        )
        records.append(record)
    if not records:
        raise ValueError(f"No processed {args.kind} cells match source memberships")
    for product_name, documents in source_docs.items():
        merge_source_metadata(dataset / "S1" / "source_metadata.parquet",
                              product_name, documents)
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
    replace_parquet_atomically(path, table)


def _open_or_create(dataset, height, width, resolution):
    s1 = dataset / "S1"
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
            "database.parquet", "pairs.parquet",
        )) or (s1.exists() and (
            not s1.is_dir() or any(s1.iterdir())
        ))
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
        s1.mkdir(parents=True, exist_ok=True)
        for key in ("acquisition", "pair", "terrain"):
            role = {"acquisition": "acquisitions", "pair": "pairs"}.get(key, key)
            create_shared_store(
                paths[key], role, height, width, resolution=resolution,
            )
    for name, schema in (
        ("source_metadata.parquet", SOURCE_METADATA_SCHEMA),
        ("acquisition_metadata.parquet", METADATA_SCHEMA),
        ("pair_metadata.parquet", METADATA_SCHEMA),
        ("terrain_metadata.parquet", METADATA_SCHEMA),
    ):
        path = s1 / name
        if created and not path.exists():
            replace_parquet_atomically(
                path, pa.Table.from_pylist([], schema=schema),
            )
        elif not path.exists():
            raise ValueError(f"Existing dataset is missing required metadata table: {path}")
    groups = {}
    for key, path in paths.items():
        group = zarr.open_group(str(path), mode="r" if not created else "a",
                                use_consolidated=False)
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


def _validate_track_coordinate(array, sequence_index, step, track):
    """Reject an occupied track conflict without changing the shared store."""
    existing_track = str(array[sequence_index, step])
    if existing_track and existing_track != track:
        raise ValueError(
            f"Existing acquisition track {existing_track!r} conflicts with {track!r}"
        )


def _set_track_coordinate(array, sequence_index, step, track):
    """Set an empty, already-validated track coordinate."""
    _validate_track_coordinate(array, sequence_index, step, track)
    existing_track = str(array[sequence_index, step])
    if not existing_track:
        array[sequence_index, step] = track
        if str(array[sequence_index, step]) != track:
            raise ValueError("Track coordinate read-back failed")


def _publish_tile(source, dataset, *, plan, kind, product_ids, grid,
                  membership, metadata, original_documents, processing,
                  run_dir, batch, stores):
    """Write one preflighted native tile into already-open shared stores.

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
    fields, elevation, _ = _validated_native_fields(native, grid, kind)
    pols = [str(value) for value in fields["pol"][0].tolist()]
    fixed_pol = {name: index for index, name in enumerate(("HH", "HV", "VH", "VV"))}
    processing = dict(processing)
    processing["grid"] = grid.to_plan_record()
    if kind == "pair":
        processing["unwrapping"] = {
            "topo": fields["unwrapped_phase_topo"][2],
            "defo": fields["unwrapped_phase_defo"][2],
        }
    Path(source).resolve().relative_to(Path(run_dir).resolve())

    sequence_index = allocate_sequence(
        stores["acquisition"], stores["pair"], plan, epsg=grid.epsg,
        transform=grid.affine, tracks=plan.get("tracks"), validate_only=True,
    )
    track = None
    if kind == "acquisition":
        source_metadata = next(
            (documents for source_product, documents in original_documents
             if source_product == ids[0]), ())
        track_records = (metadata_rows(ids[0], source_metadata, role="acquisition")
                         if source_metadata else metadata)
        track = terrain_track(attrs, track_records)
        if sequence_index is not None:
            _validate_track_coordinate(
                stores["acquisition"]["track"], sequence_index, step, track,
            )
    # All sequence and occupied-track conflicts are known before invalidating
    # the checksum inventory. This is the first point at which writes may start.
    (dataset / "checksums.sha256").unlink(missing_ok=True)
    if sequence_index is None:
        sequence_index = allocate_sequence(
            stores["acquisition"], stores["pair"], plan, epsg=grid.epsg,
            transform=grid.affine, tracks=plan.get("tracks"),
        )
    if kind == "acquisition":
        _set_track_coordinate(
            stores["acquisition"]["track"], sequence_index, step, track,
        )
    terrain_index = None
    if kind == "acquisition" and elevation is not None:
        terrain_data, terrain_attrs = elevation
        terrain_valid = np.isfinite(terrain_data)
        nodata = terrain_attrs.get("nodata")
        if nodata is not None:
            terrain_valid &= terrain_data != nodata
        execution = processing.get("executed", {})
        terrain_processing = {
            "dem": processing.get("dem", {}),
            "grid": processing["grid"],
            "snap_version": (
                execution.get("snap_version")
                or processing.get("snap_version")
            ),
        }
        terrain_provenance = {
            "terrain_processing": terrain_processing,
            "source_band_attributes": terrain_attrs,
            "sampling_policy": "first compatible full-cell sample; valid support must cover later requests",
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
            batch["terrain_metadata"].append(terrain_row)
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
    publish_slot(
        target, row=sequence_index, slot=step_or_edge, kind=kind,
        polarization_data=polar_payload, required_arrays=required,
        identity=observation_id if kind == "acquisition"
        else f"{ids[0]}__{ids[1]}",
        terrain_sample_index=terrain_index,
    )
    record = {
        **membership,
        "cell_id": cell, "swath": plan["swath"], "kind": kind,
        "observation_id": observation_id,
        "sequence_index": sequence_index,
        "physical_series_id": str(target["series_id"][sequence_index]),
        "physical_modality_id": str(target["modality_id"][sequence_index]),
        "step_index": step, "edge_index": edge,
        "terrain_sample_index": terrain_index,
        "uri": "S1/acquisitions.zarr" if kind == "acquisition" else "S1/pairs.zarr",
        "metadata_uri": "S1/acquisition_metadata.parquet" if kind == "acquisition"
        else "S1/pair_metadata.parquet",
        "terrain_uri": "S1/terrain.zarr" if terrain_index is not None else None,
        "product_name": ids[0] if kind == "acquisition" else None,
        "master_product_name": ids[0] if kind == "pair" else None,
        "slave_product_name": ids[1] if kind == "pair" else None,
    }
    table_rows = _table_rows(
        metadata, role=kind, observation_id=observation_id,
        sequence_index=sequence_index,
        step_index=step, edge_index=edge,
        terrain_sample_index=terrain_index, cell_id=cell, swath=plan["swath"],
    )
    table_rows.append({
        "role": kind, "observation_id": observation_id,
        "sequence_index": sequence_index, "step_index": step,
        "edge_index": edge, "terrain_sample_index": terrain_index,
        "cell_id": cell, "swath": plan["swath"],
        "section": "processing", "record_index": 0,
        "field": "processing_summary_json",
        "value": json.dumps(processing, sort_keys=True, default=str,
                            separators=(",", ":")),
    })
    for source_membership in plan.get("memberships", [
        {name: membership[name] for name in ("series_id", "modality_id")}
    ]):
        batch["index"].append({**record, **source_membership})
    batch[f"{kind}_metadata"].extend(table_rows)
    return record
