"""Sentinel-1 TOPS WorldSAR recipe."""

from __future__ import annotations

from sarpyx.snapflow.runtime import PipelineStep
from sarpyx.utils.timeseries_grid import snap_grid_alignment_params

####################################### DEBUG MODE                      #################################
DEBUG=False
#########################################################################################################
DEFAULT_ORBIT_TYPE = "Sentinel Precise (Auto Download)"
INPUT_KIND = "single"
PRODUCT_MODE = "S1TOPS"
DEFAULT_SWATH = "IW1" if DEBUG else None
DEFAULT_SWATHS = ("IW1", "IW2", "IW3")
DEFAULT_FIRST_BURST = 1
DEFAULT_LAST_BURST = 3 if DEBUG else 9999
DEFAULT_SUBAP_DECOMPOSITIONS = [3]
DEFAULT_MAP_PROJECTION = "AUTO:42001"
DEFAULT_PIXEL_SPACING_M = 10.0

TOPS_SPLIT_PARAMS = {
    "subswath": DEFAULT_SWATH or "IW*",
    "first_burst_index": DEFAULT_FIRST_BURST,
    "last_burst_index": DEFAULT_LAST_BURST,
}

TOPS_SUBAP_PARAMS = {
    "byte_order": 1,
    "VERBOSE": False,
    "update_dim": False,
    "tops_iw_mode": True,
    "iw_apply_spectrum_normalization": False,
    "iw_energy_compensation": True,
    "iw_flip_output": True,
    "iw_row_equalization": False,
    "iw_doppler_centroid_correction": True,
    "iw_dc_smooth_win": 129,
    "iw_equal_energy_split": True,
    "iw_crosslook_row_balance": True,
    "iw_crosslook_row_balance_smooth_win": 257,
    "iw_crosslook_row_balance_clip": 1.5,
}
PDEC_PARAMS = {"decomposition": "H-Alpha Dual Pol Decomposition", "window_size": 5}





def steps(
    orbit_type: str = DEFAULT_ORBIT_TYPE,
    orbit_continue_on_fail: bool = False,
    sentinel_tc_source_band: str | None = None,
    sentinel_subap_decompositions: list[int] | None = None,
    timeseries_output: bool = False,
    timeseries_grid_resolution: float = DEFAULT_PIXEL_SPACING_M,
    official_cells=None,
    sentinel_pdec_window_size: int = PDEC_PARAMS["window_size"],
    sentinel_swath: str | None = None,
    sentinel_first_burst: int | None = None,
    sentinel_last_burst: int | None = None,
    aoi_wkt: str | None = None,
):
    split_params = {
        "subswath": sentinel_swath or TOPS_SPLIT_PARAMS["subswath"],
        "first_burst_index": sentinel_first_burst or DEFAULT_FIRST_BURST,
        "last_burst_index": sentinel_last_burst or DEFAULT_LAST_BURST,
    }
    subap_params = dict(TOPS_SUBAP_PARAMS)
    subap_params["n_decompositions"] = sentinel_subap_decompositions or DEFAULT_SUBAP_DECOMPOSITIONS
    tc_params = {
        "map_projection": DEFAULT_MAP_PROJECTION,
        "pixel_spacing_in_meter": DEFAULT_PIXEL_SPACING_M,
        **(snap_grid_alignment_params(official_cells)
           if timeseries_output else {}),
        "source_bands": [sentinel_tc_source_band] if sentinel_tc_source_band else None,
        "ordered_tops_bands": True,
        "split_polarimetric_resampling": True,
        "save_selected_source_band": True,
    }
    if timeseries_output:
        tc_params["radar_coverage"] = True
    recipe = [
        PipelineStep("TopsarSplit", split_params, "split"),
        PipelineStep("ApplyOrbitFile", {"orbit_type": orbit_type, "orbit_continue_on_fail": orbit_continue_on_fail}, "orbit"),
        PipelineStep("Calibration", {"output_complex": True}, "cal"),
        PipelineStep("TopsarDerampDemod", {}, "deramp"),
        PipelineStep("Deburst", {}, "deb"),
        PipelineStep("do_subaps", subap_params, "subaps"),
        PipelineStep("polarimetric_decomposition", {**PDEC_PARAMS, "window_size": sentinel_pdec_window_size}, "pdec"),
        PipelineStep(
            "merge_iq_into_pdec",
            {"src_ref": "subaps", "pdec_ref": "pdec", "is_tops": True, "overwrite_copied_files": False, "backup": False},
            "merged",
        ),
    ]
    if aoi_wkt is not None:
        from shapely import wkt

        aoi = wkt.loads(aoi_wkt)
        if aoi.geom_type != "Polygon" or aoi.is_empty or not aoi.is_valid:
            raise ValueError("aoi_wkt must be a valid, non-empty WGS84 polygon")
        # Features were computed on the full selected radar aperture. Crop only
        # the materialized raster passed to expensive terrain correction.
        recipe.append(PipelineStep(
            "Subset", {"geo_region": aoi.wkt, "copy_metadata": True}, "merged_aoi",
        ))
    return recipe + [
        PipelineStep("TerrainCorrection", tc_params, "tc"),
        PipelineStep("WorldSARTiling", {"intermediate_ref": "tc", "collect": True}, "tiling"),
    ]
