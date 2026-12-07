"""Sentinel-1 TOPS InSAR recipe."""

from __future__ import annotations

from sarpyx.snapflow.runtime import PipelineStep
from sarpyx.utils.timeseries_grid import snap_grid_alignment_params

DEFAULT_ORBIT_TYPE = "Sentinel Precise (Auto Download)"
INPUT_KIND = "double"
PRODUCT_MODE = "S1INSAR"
DEFAULT_DEM_NAME = "Copernicus 30m Global DEM"
DEFAULT_MAP_PROJECTION = "AUTO:42001"
DEFAULT_PIXEL_SPACING_M = 10.0
DEFAULT_FIRST_BURST = 1
DEFAULT_LAST_BURST = 9999


def steps(
    orbit_type: str = DEFAULT_ORBIT_TYPE,
    orbit_continue_on_fail: bool = False,
    subswath: str | None = None,
    selected_polarisations: list[str] | None = None,
    use_esd: bool = True,
    dem_name: str = DEFAULT_DEM_NAME,
    pixel_spacing_in_meter: float = DEFAULT_PIXEL_SPACING_M,
    map_projection: str = DEFAULT_MAP_PROJECTION,
    mask_out_area_without_elevation: bool = True,
    nodata_value_at_sea: bool = False,
    timeseries_output: bool = False,
    timeseries_grid_resolution: float = DEFAULT_PIXEL_SPACING_M,
):
    """Build the recipe; disabling DEM masking requires land-coverage preflight.

    With verified land tiles, mask_out_area_without_elevation=False permits
    SNAP's EGM sea-level fallback for unpublished ocean cells. It is not itself
    an ocean classifier and must not be used to hide missing land DEM files.
    """
    split_params = {
        "subswath": subswath,
        "selected_polarisations": selected_polarisations,
        "first_burst_index": DEFAULT_FIRST_BURST,
        "last_burst_index": DEFAULT_LAST_BURST,
    }
    orbit_params = {
        "orbit_type": orbit_type,
        "continue_on_fail": orbit_continue_on_fail,
    }
    return [
        PipelineStep(
            "TopsarSplit",
            {"source_ref": "master", "outdir": "master", **split_params},
            "master_split",
        ),
        PipelineStep(
            "ApplyOrbitFile",
            {"source_ref": "master_split", "outdir": "master", **orbit_params},
            "master_orbit",
        ),
        PipelineStep(
            "TopsarSplit",
            {"source_ref": "slave", "outdir": "slave", **split_params},
            "slave_split",
        ),
        PipelineStep(
            "ApplyOrbitFile",
            {"source_ref": "slave_split", "outdir": "slave", **orbit_params},
            "slave_orbit",
        ),
        PipelineStep(
            "TopsarCoregistration",
            {
                "master_ref": "master_orbit",
                "slave_ref": "slave_orbit",
                "outdir": "pair",
                "use_esd": use_esd,
                "dem_name": dem_name,
                "mask_out_area_without_elevation": mask_out_area_without_elevation,
            },
            "coreg",
        ),
        PipelineStep("Deburst", {"source_ref": "coreg", "outdir": "pair"}, "coreg_deb"),
        PipelineStep(
            "Interferogram",
            {
                "source_ref": "coreg_deb",
                "outdir": "pair",
                "subtract_flat_earth_phase": True,
            },
            "ifg",
        ),
        PipelineStep(
            "TopoPhaseRemoval",
            {"source_ref": "ifg", "outdir": "pair", "dem_name": dem_name},
            "topo",
        ),
        PipelineStep(
            "TerrainCorrection",
            {
                "source_ref": "topo",
                "outdir": "pair",
                "dem_name": dem_name,
                "map_projection": map_projection,
                "pixel_spacing_in_meter": pixel_spacing_in_meter,
                **(snap_grid_alignment_params(timeseries_grid_resolution)
                   if timeseries_output else {}),
                "nodata_value_at_sea": nodata_value_at_sea,
                **({"pair_bands_only": True, "save_dem": False,
                    "save_local_incidence_angle": False} if timeseries_output else {}),
            },
            "terrain_corrected",
        ),
        PipelineStep(
            "WorldSARTiling", {"intermediate_ref": "terrain_corrected"}, "tiling"
        ),
    ]
