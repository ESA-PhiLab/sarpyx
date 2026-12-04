"""Publish freshly validated WorldSAR tiles into a durable timeseries dataset.

Only removes this run's native tiles after indexed, checksummed publication.
Existing scientific assets are never overwritten.

Use ``publish(PublicationOptions(...))`` or ``sarpyx publish-timeseries``.
This module has no dependency on a WorldSAR checkout or PBS.
"""
from __future__ import annotations

import hashlib
import os
import shutil
import tempfile
from dataclasses import dataclass
from pathlib import Path

import zarr

from sarpyx.utils.timeseries import SCHEMA, publish_tile
from sarpyx.utils.timeseries_metadata import annotation_documents, metadata_rows, processed_documents, product_id
from sarpyx.utils.timeseries_membership import MembershipIndex, update_dataset_index
from sarpyx.utils.timeseries_integrity import dataset_lock, verify_checksums, write_checksums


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
    grid: Path
    kind: str
    product: tuple[Path, ...]
    run_id: str
    swath: str | None = None
    use_esd: bool = True
    required_cell: tuple[str, ...] = ()
    discard_intermediates: bool = False
    pair_aoi_wkt: str | None = None
    pair_map_projection: str | None = None
    snaphu_coherence_floor: float | None = None
    unwrapped_resampling_method: str | None = None

    def __post_init__(self):
        if self.kind not in {"acquisition", "pair"}:
            raise ValueError("kind must be acquisition or pair")
        for name in ("tiles", "run_dir", "dataset", "database", "pairs", "grid"):
            setattr(self, name, Path(getattr(self, name)))
        self.product = tuple(Path(path) for path in self.product)
        self.required_cell = tuple(self.required_cell)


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
        return _publish_locked(args)


def _publish_locked(args):
    dataset = args.dataset.resolve()
    dataset.mkdir(parents=True, exist_ok=True)
    for source_table in (args.database, args.pairs):
        if source_table.resolve().is_relative_to(dataset):
            raise ValueError("Source membership tables must be outside the output dataset")
    if any((dataset / name).exists() for name in ("sar", "data", "catalog", "series", "metadata", "runs")):
        raise ValueError("Legacy dataset layout: use a new dataset root; automatic migration is not supported")
    if (dataset / "checksums.sha256").exists():
        # Never silently re-baseline corrupt existing files when adding data.
        verify_checksums(dataset)
    run = args.run_dir.resolve(strict=True)
    if dataset.is_relative_to(run) or run.is_relative_to(dataset):
        raise ValueError("Processing scratch and the published dataset must be separate")
    tile_root = args.tiles.resolve(strict=True)
    tile_root.relative_to(run)  # Never remove arbitrary inputs outside this run.
    tiles = sorted(tile_root.rglob("*.zarr"))
    if not tiles:
        raise ValueError("No native tiles to publish")
    ids = [product_id(product) for product in args.product]
    if len(ids) != (2 if args.kind == "pair" else 1):
        raise ValueError("Expected one acquisition or two ordered pair products")
    identity = "__".join(ids)
    membership_index = MembershipIndex(args.database, args.pairs, ids)
    grid_id = "majortom-" + hashlib.sha256(args.grid.read_bytes()).hexdigest()[:16]
    grid_copy = dataset / "grid.geojson"
    if grid_copy.exists() and grid_copy.read_bytes() != args.grid.read_bytes():
        raise ValueError("Dataset grid differs; use a separate dataset root")
    if not grid_copy.exists():
        # Preserve the exact grid once; publication is serialized by dataset_lock.
        with tempfile.NamedTemporaryFile(dir=grid_copy.parent, delete=False) as temp:
            temp.write(args.grid.read_bytes())
            temporary = Path(temp.name)
        temporary.replace(grid_copy)
    metadata = []
    source_documents = []
    for index, (product, acquisition_id) in enumerate(zip(args.product, ids)):
        documents = list(annotation_documents(product))
        source_documents.extend(documents)
        role = "acquisition" if args.kind == "acquisition" else ("reference" if index == 0 else "secondary")
        metadata.extend(metadata_rows(acquisition_id, documents, role=role))
    processed = list(processed_documents(run))
    if processed:
        metadata.extend(metadata_rows(
            identity, processed, role=f"{args.kind}_processing",
            # Applied-orbit look vectors at source tie points are exported for
            # acquisitions; pair metadata must not mix two source geometries.
            geometry_documents=source_documents if args.kind == "acquisition" else (),
        ))
    elif args.kind == "pair":
        raise ValueError("Missing processed pair metadata")
    processing = {
        "schema": SCHEMA, "source_code_sha256": _code_digest(),
        "pipeline": "s1_insar" if args.kind == "pair" else "s1_tops/s1_strip",
        "use_esd": args.use_esd if args.kind == "pair" else None,
        "dem": {"name": "Copernicus 30m Global DEM",
                "ocean_policy": "validated source pipeline policy",
                "elevation_datum": "SNAP exported elevation; source metadata retained"},
        "snap_version": os.environ.get("SNAP_VERSION", "not recorded"),
    }
    # Record the actual declared recipe, not just its name.
    from sarpyx.pipelines.double_product import s1_insar
    from sarpyx.pipelines.single_product import s1_tops, s1_strip
    if args.kind == "pair":
        params = {"aoi_wkt": args.pair_aoi_wkt, "snaphu_coherence_floor": args.snaphu_coherence_floor}
        if args.pair_map_projection is not None:
            params["map_projection"] = args.pair_map_projection
        if args.unwrapped_resampling_method is not None:
            params["unwrapped_resampling_method"] = args.unwrapped_resampling_method
        recipe = s1_insar.steps(timeseries_output=True, subswath=args.swath,
                                use_esd=args.use_esd, mask_out_area_without_elevation=False, **params)
    else:
        module = s1_tops if "_IW_" in ids[0] else s1_strip
        processing["pipeline"] = "s1_tops" if module is s1_tops else "s1_strip"
        recipe = module.steps(timeseries_output=True)
    processing["recipe"] = [{"name": step.name, "params": step.params} for step in recipe]
    assets, grouped_assets, skipped_cells = [], [], set()
    for tile in tiles:
        cell = zarr.open_group(str(tile), mode="r").attrs["tile"]
        memberships = membership_index.for_cell(cell)
        if not memberships:
            skipped_cells.add(cell)
            continue
        relative = tile.relative_to(tile_root)
        swaths = [part for part in relative.parts[:-1] if part in {"IW1", "IW2", "IW3"}]
        mode = ids[0].split("_")[1] if "_" in ids[0] else "SM"
        swath = args.swath or (swaths[-1] if swaths else mode)
        if "_IW_" in ids[0] and swath not in {"IW1", "IW2", "IW3"}:
            raise ValueError(f"TOPS tile lost its subswath identity: {tile}")
        asset = publish_tile(
            tile, dataset, kind=args.kind, identity=identity, swath=swath,
            grid_id=grid_id, acquisition_ids=ids, metadata=metadata,
            processing=processing,
        )
        assets.append(asset)
        grouped_assets.extend({**asset, **membership} for membership in memberships)
    if not assets and args.kind == "acquisition":
        raise ValueError("No processed acquisition cells match database.parquet memberships")
    missing = set(getattr(args, "required_cell", [])) - {asset["cell_id"] for asset in assets}
    if missing:
        raise ValueError(f"Required cells absent from source-assigned outputs: {sorted(missing)}")
    manifest = {
        "schema": SCHEMA, "status": "validated", "kind": args.kind,
        "observation_id": identity, "run_id": args.run_id,
        "dataset_root": str(dataset), "grid_id": grid_id,
        "assets": assets,
        "tiles": sorted({asset["cell_id"] for asset in assets}),
        "skipped_unassigned_cells": sorted(skipped_cells),
    }
    update_dataset_index(dataset, args.kind, grouped_assets)
    other_kind = "acquisition" if args.kind == "pair" else "pair"
    other_table = dataset / ("database.parquet" if other_kind == "acquisition" else "pairs.parquet")
    if not other_table.exists():
        update_dataset_index(dataset, other_kind, [])
    write_checksums(dataset)
    for tile in tiles:
        shutil.rmtree(tile)
    if getattr(args, "discard_intermediates", False):
        # Only generated DIMAP files and their paired payloads in this private
        # run. Never delete input products, logs, manifests, or shared caches.
        for dim in sorted(run.rglob("*.dim")):
            data = dim.with_suffix(".data")
            if data.is_symlink():
                data.unlink()
            elif data.is_dir():
                shutil.rmtree(data)
            dim.unlink()
    print(f"Published {len(assets)} normalized assets to {dataset}; removed only this run's native tile copies")
    return manifest
