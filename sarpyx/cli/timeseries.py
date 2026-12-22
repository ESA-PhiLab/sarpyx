"""WorldSAR timeseries publication and verification CLI adapters."""
from __future__ import annotations

import argparse
from datetime import datetime
from dataclasses import fields
import json
from pathlib import Path


def add_publication_arguments(parser):
    parser.add_argument("--tiles", required=True, type=Path)
    parser.add_argument("--run-dir", required=True, type=Path)
    parser.add_argument("--dataset", required=True, type=Path)
    parser.add_argument("--database", required=True, type=Path, help="Read-only source database.parquet")
    parser.add_argument("--pairs", required=True, type=Path, help="Read-only source pairs.parquet")
    parser.add_argument("--required-cell", action="append", default=[])
    parser.add_argument("--grid", type=Path,
                        help="Removed anchor GeoJSON option; use a frozen official-grid plan.")
    parser.add_argument("--kind", required=True, choices=("acquisition", "pair"))
    parser.add_argument("--product", required=True, type=Path, action="append")
    parser.add_argument("--swath")
    parser.add_argument("--use-esd", type=lambda value: value.lower() in {"1", "true", "yes"}, default=True)
    parser.add_argument("--pair-aoi-wkt")
    parser.add_argument("--pair-map-projection")
    parser.add_argument("--snaphu-coherence-floor", type=float)
    parser.add_argument("--unwrapped-resampling-method")
    parser.add_argument("--run-id", required=True)
    parser.add_argument("--discard-intermediates", action="store_true",
                        help="After success, remove generated DIMAPs inside this run only.")
    parser.add_argument("--sequence-plan", required=True, type=Path,
                        help="Frozen source membership plan.")


def run_publication(args):
    from sarpyx.utils.timeseries_publication import PublicationOptions, publish

    if getattr(args, "grid", None) is not None:
        raise ValueError(
            "--grid anchor GeoJSON is unsupported; regenerate the sequence plan "
            "with --grid-registry and omit --grid"
        )
    publish(PublicationOptions(**{
        field.name: getattr(args, field.name) for field in fields(PublicationOptions)
    }))
    return 0


def add_verification_arguments(parser):
    parser.add_argument("dataset", type=Path)


def run_verification(args):
    from sarpyx.utils.timeseries_integrity import dataset_lock, verify_checksums

    with dataset_lock(args.dataset):
        count = verify_checksums(args.dataset)
    print(f"Verified {count} files: checksums match")
    return 0


def add_planning_arguments(parser):
    parser.add_argument("--database", required=True, type=Path,
                        help="Read-only source database.parquet")
    parser.add_argument("--grid-registry", required=True, type=Path,
                        help="Verified pinned Major TOM pixel-10m registry")
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--modality-id")
    group.add_argument("--product", action="append", type=Path,
                       help="Task products; repeat for any nonempty sequence.")
    parser.add_argument("--pairing", choices=("both", "reference", "adjacent"), default="both")
    parser.add_argument("--swath", action="append",
                        help="Plan selected swath(s); repeat as needed.")
    parser.add_argument("--output", required=True, type=Path)


def run_planning(args):
    import hashlib
    from sarpyx.utils.timeseries_grid import (
        GRID_ARTIFACT, GRID_DATASET, GRID_REVISION, GRID_SHA256,
        REGISTRY_CONVERTER_ID, REGISTRY_SCHEMA_VERSION, OfficialGridRegistry,
    )
    from sarpyx.utils.timeseries_membership import (
        plan_products_from_source, plan_source_sequences,
    )

    registry = OfficialGridRegistry(args.grid_registry)
    registry_path = args.grid_registry.expanduser().resolve(strict=True)
    manifest_path = registry_path.parent / "manifest.json"
    if not manifest_path.is_file():
        registry.close()
        raise ValueError(
            f"Official grid registry manifest not found: {manifest_path}; "
            "prepare/publish the versioned registry first"
        )
    registry_manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    registry_digest = hashlib.sha256()
    with registry_path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            registry_digest.update(chunk)
    actual_registry_sha256 = registry_digest.hexdigest()
    if (registry_manifest.get("registry_sha256") != actual_registry_sha256
            or registry_manifest.get("registry_bytes") != registry_path.stat().st_size
            or registry_manifest.get("source_sha256") != GRID_SHA256
            or registry_manifest.get("source_revision") != GRID_REVISION
            or registry_manifest.get("source_dataset") != GRID_DATASET
            or registry_manifest.get("source_artifact") != GRID_ARTIFACT
            or registry_manifest.get("registry_schema_version") != REGISTRY_SCHEMA_VERSION
            or registry_manifest.get("converter_identity") != REGISTRY_CONVERTER_ID
            or registry_manifest.get("license") != "CC-BY-SA-4.0"):
        registry.close()
        raise ValueError("Official grid registry manifest/digest verification failed")
    checksums_path = registry_path.parent / "checksums.sha256"
    attribution_path = registry_path.parent / "ATTRIBUTION.txt"
    if not checksums_path.is_file() or not attribution_path.is_file():
        registry.close()
        raise ValueError("Official grid registry publication is missing checksums or attribution")
    for path in (manifest_path, attribution_path):
        expected = hashlib.sha256(path.read_bytes()).hexdigest()
        if f"{expected}  {path.name}" not in checksums_path.read_text(encoding="ascii"):
            registry.close()
            raise ValueError(f"Official grid registry checksum file is invalid: {path.name}")
    if f"{actual_registry_sha256}  {registry_path.name}" not in checksums_path.read_text(
        encoding="ascii"
    ):
        registry.close()
        raise ValueError("Official grid registry checksum file has an invalid registry digest")
    try:
        if getattr(args, "product", None):
            import pyarrow.parquet as pq
            from sarpyx.utils.timeseries_metadata import product_id
            names = [product_id(value) for value in args.product]
            spellings = [name + suffix for name in names
                         for suffix in ("", ".SAFE", ".zip", ".SAFE.zip")]
            rows = pq.read_table(
                args.database, columns=["major_tom_id", "product_name"],
                filters=[("modality", "=", "S1"),
                         ("product_name", "in", spellings)],
            ).to_pylist()
            wanted = set(names)
            cells = sorted({
                row["major_tom_id"] for row in rows
                if product_id(row["product_name"]) in wanted
            })
        else:
            import pyarrow.parquet as pq
            rows = pq.read_table(
                args.database, columns=["major_tom_id", "modality_id"],
                filters=[("modality", "=", "S1"),
                         ("modality_id", "=", args.modality_id)],
            ).to_pylist()
            cells = sorted({row["major_tom_id"] for row in rows})
        grids = registry.lookup(cells)
        grid = {cell: value.to_plan_record() for cell, value in grids.items()}
        if getattr(args, "product", None):
            plans = plan_products_from_source(
                args.database, args.product, grid=grid,
                swaths=args.swath, pairing=getattr(args, "pairing", "both"),
            )
        else:
            plans = plan_source_sequences(
                args.database, modality_id=args.modality_id,
                grid=grid, swaths=args.swath, pairing=getattr(args, "pairing", "both"),
            )
    finally:
        registry.close()
    payload = {
        "schema_version": 3,
        "grid_provenance": {
            "dataset": GRID_DATASET, "revision": GRID_REVISION,
            "artifact": GRID_ARTIFACT, "sha256": GRID_SHA256,
            "license": "CC-BY-SA-4.0",
            "registry_uri": registry_path.as_uri(),
            "registry_sha256": actual_registry_sha256,
            "registry_bytes": registry_path.stat().st_size,
            "registry_manifest_uri": manifest_path.as_uri(),
        },
        "grids": grid,
        "plans": plans,
    }

    def serialize(value):
        if isinstance(value, (datetime,)):
            return value.isoformat()
        if hasattr(value, "isoformat"):
            return value.isoformat()
        raise TypeError(f"Cannot serialize sequence plan value {type(value).__name__}")

    args.output.parent.mkdir(parents=True, exist_ok=True)
    staged = args.output.with_name(f".{args.output.name}.writing")
    staged.write_text(json.dumps(payload, default=serialize, sort_keys=True, indent=2) + "\n")
    staged.replace(args.output)
    print(f"Wrote {len(plans)} ordered sequence plans to {args.output}")
    return 0


def publication_main(argv=None):
    """Compatibility entry point accepting the original publication flags."""
    parser = argparse.ArgumentParser(description="Publish validated WorldSAR timeseries tiles.")
    add_publication_arguments(parser)
    return run_publication(parser.parse_args(argv))


def verification_main(argv=None):
    """Compatibility entry point accepting the original positional dataset."""
    parser = argparse.ArgumentParser(description="Verify every stored WorldSAR dataset file.")
    add_verification_arguments(parser)
    return run_verification(parser.parse_args(argv))
