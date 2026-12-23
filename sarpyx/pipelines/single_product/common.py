"""Shared steps for single-product WorldSAR recipes."""

from __future__ import annotations

from pathlib import Path

from sarpyx.snapflow.runtime import PipelineStep


def steps(
    geocoded: bool,
    output_complex: bool,
    output_file: Path | None,
    map_projection: str,
    pixel_spacing_m: float,
) -> list[PipelineStep]:
    if geocoded:
        return [
            PipelineStep("Write", {"output_file": output_file, "format_name": "BEAM-DIMAP"}, "write"),
            PipelineStep("WorldSARTiling", {"intermediate_ref": "write"}, "tiling"),
        ]
    return [
        PipelineStep("Calibration", {"output_complex": output_complex}, "cal"),
        PipelineStep(
            "TerrainCorrection",
            {
                "map_projection": map_projection,
                "pixel_spacing_in_meter": pixel_spacing_m,
                "output_complex": output_complex,
            },
            "tc",
        ),
        PipelineStep("WorldSARTiling", {"intermediate_ref": "tc"}, "tiling"),
    ]
