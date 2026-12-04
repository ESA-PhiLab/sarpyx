"""WorldSAR timeseries publication and verification CLI adapters."""
from __future__ import annotations

import argparse
from dataclasses import fields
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
    parser.add_argument("--pair-aoi-wkt", help="WGS84 polygon used to subset the wrapped pair before SNAPHU")
    parser.add_argument("--pair-map-projection", help="Projection used for pair terrain correction")
    parser.add_argument("--snaphu-coherence-floor", type=float)
    parser.add_argument("--unwrapped-resampling-method")
    parser.add_argument("--use-esd", type=lambda value: value.lower() in {"1", "true", "yes"}, default=True)
    parser.add_argument("--run-id", required=True)
    parser.add_argument("--discard-intermediates", action="store_true",
                        help="After success, remove generated DIMAPs inside this run only.")


def run_publication(args):
    from sarpyx.utils.timeseries_publication import PublicationOptions, publish

    publish(PublicationOptions(**{
        field.name: getattr(args, field.name) for field in fields(PublicationOptions) if hasattr(args, field.name)
    }))
    return 0


def add_verification_arguments(parser):
    parser.add_argument("dataset", type=Path)


def run_verification(args):
    from sarpyx.utils.timeseries_integrity import dataset_lock, verify_checksums, verify_finite_samples

    with dataset_lock(args.dataset):
        count = verify_checksums(args.dataset)
        arrays = verify_finite_samples(args.dataset)
    print(f"Verified {count} files and {arrays} arrays: checksums match and numeric data are finite")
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
