"""TerraSAR-X/TanDEM-X WorldSAR recipe."""

from __future__ import annotations

from pathlib import Path

from .common import steps as _steps

DEFAULT_MAP_PROJECTION = "AUTO:42001"
INPUT_KIND = "single"
PRODUCT_MODE = "TSX"
DEFAULT_PIXEL_SPACING_M = 5.0


def steps(geocoded: bool = False, output_complex: bool = True, output_file: Path | None = None):
    return _steps(geocoded, output_complex, output_file, DEFAULT_MAP_PROJECTION, DEFAULT_PIXEL_SPACING_M)
