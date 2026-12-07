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
    parser.add_argument("--grid", required=True, type=Path)
    parser.add_argument("--kind", required=True, choices=("acquisition", "pair"))
    parser.add_argument("--product", required=True, type=Path, action="append")
    parser.add_argument("--swath")
    parser.add_argument("--use-esd", type=lambda value: value.lower() in {"1", "true", "yes"}, default=True)
    parser.add_argument("--run-id", required=True)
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


def run_verification(args):
    from sarpyx.utils.timeseries_integrity import (
        dataset_lock, verify_checksums, verify_finite_samples,
    )

    with dataset_lock(args.dataset):
        count = verify_checksums(args.dataset)
        arrays = verify_finite_samples(args.dataset)
    print(f"Verified {count} files and {arrays} arrays: checksums match and numeric data are finite")
    return 0


def add_planning_arguments(parser):
    parser.add_argument("--database", required=True, type=Path,
                        help="Read-only source database.parquet")
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--modality-id")
    group.add_argument("--product", action="append", type=Path,
                       help="Ordered task products; repeat exactly 12 times.")
    parser.add_argument("--grid-height", type=int, default=1000)
    parser.add_argument("--grid-width", type=int, default=1000)
    parser.add_argument("--grid-resolution", type=float, default=10.0)
    parser.add_argument("--swath", action="append",
                        help="Plan selected swath(s); repeat as needed.")
    parser.add_argument("--output", required=True, type=Path)


def run_planning(args):
    from sarpyx.utils.timeseries_membership import (
        plan_products_from_source, plan_source_sequences,
    )

    grid = {
        "height": args.grid_height, "width": args.grid_width,
        "resolution_m": args.grid_resolution,
        "lattice_origin_x_m": 0.0, "lattice_origin_y_m": 0.0,
        "affine_convention": "GDAL pixel-edge, north-up",
    }
    if getattr(args, "product", None):
        plans = plan_products_from_source(
            args.database, args.product, grid=grid,
            swaths=args.swath,
        )
    else:
        plans = plan_source_sequences(
            args.database, modality_id=args.modality_id,
            grid=grid, swaths=args.swath,
        )
    payload = {
        "grid": grid,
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
    print(f"Wrote {len(plans)} fixed-12 sequence plans to {args.output}")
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
