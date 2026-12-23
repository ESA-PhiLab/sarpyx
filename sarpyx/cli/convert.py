"""Explicit single-file conversion commands."""

from __future__ import annotations

import argparse
import json


def add_h5_to_zarr_arguments(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--input", required=True, help="Input WorldSAR HDF5 tile.")
    parser.add_argument("--output", help="Output Zarr store (default: sibling .zarr path).")
    parser.add_argument(
        "--chunk-size", nargs=2, type=int, default=(32, 32),
        metavar=("ROWS", "COLS"),
    )
    parser.add_argument("--overwrite", action="store_true")


def convert_h5_to_zarr(args) -> int:
    from sarpyx.utils.worldsar_tiles import convert_tile_h5_to_zarr

    converted = convert_tile_h5_to_zarr(
        input_path=args.input, output_path=args.output,
        chunk_size=tuple(args.chunk_size), overwrite=args.overwrite,
    )
    print(json.dumps({
        "input": args.input, "output": str(converted),
        "chunk_size": list(args.chunk_size), "zarr_format": 3,
    }, indent=2))
    return 0
