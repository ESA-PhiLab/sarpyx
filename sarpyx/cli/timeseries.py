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
    parser.add_argument("--required-cell", action="append", default=[])
    parser.add_argument("--kind", required=True, choices=("acquisition", "pair"))
    parser.add_argument("--product", required=True, type=Path, action="append")
    parser.add_argument("--swath")
    parser.add_argument("--discard-intermediates", action="store_true",
                        help="After success, remove generated DIMAPs inside this run only.")
    parser.add_argument("--sequence-plan", required=True, type=Path,
                        help="Frozen source membership plan.")


def run_publication(args):
    from sarpyx.utils.timeseries_publication import PublicationOptions, publish

    publish(PublicationOptions(**{
        field.name: getattr(args, field.name) for field in fields(PublicationOptions)
    }))
    return 0


def add_verification_arguments(parser):
    parser.add_argument("dataset", type=Path)
    parser.add_argument("--write-checksums", action="store_true",
                        help="Create or refresh the byte inventory instead of verifying it.")


def run_verification(args):
    from sarpyx.utils.timeseries_integrity import (
        dataset_lock, verify_checksums, write_checksums,
    )

    with dataset_lock(args.dataset):
        if args.write_checksums:
            count = write_checksums(args.dataset)
            print(f"Wrote checksums for {count} files")
        else:
            count = verify_checksums(args.dataset)
            print(f"Verified {count} files: checksums match")
    return 0


def add_planning_arguments(parser):
    parser.add_argument("--database", required=True, type=Path,
                        help="Read-only source database.parquet")
    parser.add_argument("--pairs", required=True, type=Path,
                        help="Read-only source pairs.parquet")
    parser.add_argument("--grid-registry", required=True, type=Path,
                        help="Verified pinned Major TOM pixel-10m registry")
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--modality-id")
    group.add_argument("--product", action="append", type=Path,
                       help="Task products; repeat for any nonempty sequence.")
    parser.add_argument("--pairing", choices=("both", "reference", "adjacent"), default="both")
    parser.add_argument("--swath", action="append",
                        help="Plan selected swath(s); repeat as needed.")
    parser.add_argument("--coverage-product", action="append", type=Path,
                        help="Local SAFE input for full single-swath coverage selection; repeat for every product.")
    parser.add_argument("--output", required=True, type=Path)


def run_planning(args):
    from sarpyx.utils.timeseries_grid import (
        GRID_ARTIFACT, GRID_DATASET, GRID_REVISION, GRID_SHA256,
        OfficialGridRegistry,
    )
    from sarpyx.utils.timeseries_membership import (
        full_swath_sequences, plan_products_from_source, plan_source_sequences,
    )

    registry = OfficialGridRegistry(args.grid_registry)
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
        grid = grids
        if getattr(args, "product", None):
            plans = plan_products_from_source(
                args.database, args.pairs, args.product, grid=grid,
                swaths=args.swath, pairing=getattr(args, "pairing", "both"),
            )
        else:
            plans = plan_source_sequences(
                args.database, args.pairs, modality_id=args.modality_id,
                grid=grid, swaths=args.swath, pairing=getattr(args, "pairing", "both"),
            )
    finally:
        registry.close()
    excluded = []
    if getattr(args, "coverage_product", None):
        plans, excluded = full_swath_sequences(plans, args.coverage_product, grid)
        grid = {cell: value for cell, value in grid.items()
                if any(plan["cell_id"] == cell for plan in plans)}
        for cell in excluded:
            print(f"Skipping unsupported cell {cell}: no single swath fully covers every acquisition")
    payload = {
        "schema_version": 3,
        "grid_source": {
            "dataset": GRID_DATASET, "revision": GRID_REVISION,
            "artifact": GRID_ARTIFACT, "sha256": GRID_SHA256,
            "license": "CC-BY-SA-4.0",
        },
        "grids": {cell: value.to_plan_record() for cell, value in grid.items()},
        "plans": plans,
        "excluded_cells": excluded,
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
