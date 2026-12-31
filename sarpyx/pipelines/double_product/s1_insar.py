"""Sentinel-1 TOPS InSAR recipe."""

from __future__ import annotations

from sarpyx.snapflow.runtime import PipelineStep
from sarpyx.snapflow.snaphu import MAX_SINGLE_TILE_PIXELS, SOLVER_MIN_REGION_SIZE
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
    aoi_wkt: str | None = None,
    snaphu_filter_alpha: float | None = None,
    snaphu_coherence_floor: float | None = None,
    snaphu_single_tile: bool = False,
    snaphu_tile_overlap: int = 160,
    snaphu_tile_size: int = 3000,
    snaphu_max_single_tile_pixels: int = MAX_SINGLE_TILE_PIXELS,
    snaphu_min_region_size: int = SOLVER_MIN_REGION_SIZE,
    img_resampling_method: str = "BILINEAR_INTERPOLATION",
    unwrapped_resampling_method: str = "BILINEAR_INTERPOLATION",
    timeseries_grid_resolution: float = DEFAULT_PIXEL_SPACING_M,
    official_cells=None,
    first_burst_index: int = DEFAULT_FIRST_BURST,
    last_burst_index: int = DEFAULT_LAST_BURST,
):
    """Build the recipe; disabling DEM masking requires land-coverage preflight.

    With verified land tiles, mask_out_area_without_elevation=False permits
    SNAP's EGM sea-level fallback for unpublished ocean cells. It is not itself
    an ocean classifier and must not be used to hide missing land DEM files.

    Phase unwrapping requires SNAP's SnaphuExport operator and the SNAPHU
    executable on PATH or configured via SNAPHU_EXECUTABLE.
    For a cell time series, aoi_wkt can restrict unwrapping and terrain
    correction to a buffered WGS84 polygon without changing radar sampling.
    An optional Goldstein filter conditions the SNAPHU inputs only; published
    wrapped interferograms and coherence still come from the original pair.
    snaphu_single_tile solves the full window without internal solver boundaries.
    By default SNAPHU solves the window in one tile up to 6 million radar
    pixels. Larger windows use overlapping tiles, up to snaphu_tile_size per
    axis and the same pixel budget per tile. The budget is configurable;
    zero disables the preference for one tile and the per-tile pixel limit.
    For tiled assembly, snaphu_min_region_size sets SNAPHU's MINREGIONSIZE
    (default 1000 pixels) to limit secondary-network fragmentation. This
    merges assembly regions without resampling the input or dropping pixels.
    img_resampling_method selects the kernel for regular SAR bands;
    unwrapped_resampling_method selects the phase kernel. With a SNAPHU
    coherence floor, all bands use that kernel in ordinary terrain correction.
    The floor changes solver weights only, and missing wrapped phase becomes
    zero radians. Measured coherence and wrapped interferograms are preserved.
    """
    if timeseries_output and (
        float(pixel_spacing_in_meter) != 10.0
        or float(timeseries_grid_resolution) != 10.0
    ):
        raise ValueError("Official Major TOM timeseries output requires 10 m pixels")
    if snaphu_filter_alpha is not None and not 0 < snaphu_filter_alpha <= 1:
        raise ValueError("snaphu_filter_alpha must be in (0, 1]")
    if snaphu_coherence_floor is not None and not 0 < snaphu_coherence_floor < 1:
        raise ValueError("snaphu_coherence_floor must be in (0, 1)")
    if not 0 < snaphu_tile_overlap < snaphu_tile_size:
        raise ValueError("snaphu_tile_overlap must be positive and smaller than snaphu_tile_size")
    if snaphu_max_single_tile_pixels != 0 and snaphu_max_single_tile_pixels < (snaphu_tile_overlap + 1)**2:
        raise ValueError("snaphu_max_single_tile_pixels is too small for the requested overlap")
    if type(snaphu_min_region_size) is not int or snaphu_min_region_size < 1:
        raise ValueError("snaphu_min_region_size must be a positive integer")
    if unwrapped_resampling_method not in {"BILINEAR_INTERPOLATION", "BISINC_21_POINT_INTERPOLATION"}:
        raise ValueError("Unwrapped phase resampling must be bilinear or bisinc21")
    if (type(first_burst_index) is not int or type(last_burst_index) is not int
            or first_burst_index < 1 or last_burst_index < first_burst_index):
        raise ValueError("Burst indices must be ordered positive integers")
    split_params = {
        "subswath": subswath,
        "selected_polarisations": selected_polarisations,
        "first_burst_index": first_burst_index,
        "last_burst_index": last_burst_index,
    }
    orbit_params = {
        "orbit_type": orbit_type,
        "continue_on_fail": orbit_continue_on_fail,
    }
    recipe = [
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
            "Calibration",
            {"source_ref": "master_orbit", "output_complex": True, "outdir": "master"},
            "master_cal",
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
            "Calibration",
            {"source_ref": "slave_orbit", "output_complex": True, "outdir": "slave"},
            "slave_cal",
        ),
        PipelineStep(
            "TopsarCoregistration",
            {
                "master_ref": "master_cal",
                "slave_ref": "slave_cal",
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
    ]
    topographic_ref, deformation_ref = "ifg", "topo"
    if aoi_wkt is not None:
        from shapely import wkt

        aoi = wkt.loads(aoi_wkt)
        if aoi.geom_type != "Polygon" or aoi.is_empty or not aoi.is_valid:
            raise ValueError("aoi_wkt must be a valid, non-empty WGS84 polygon")
        for ref in (topographic_ref, deformation_ref):
            recipe.append(PipelineStep(
                "Subset",
                {"source_ref": ref, "outdir": "pair", "geo_region": aoi.wkt, "copy_metadata": True},
                f"{ref}_aoi",
            ))
        topographic_ref, deformation_ref = "ifg_aoi", "topo_aoi"
    return recipe + [
        PipelineStep(
            "SnaphuUnwrap",
            {"source_ref": deformation_ref, "topographic_ref": topographic_ref, "outdir": "pair",
             "filter_alpha": snaphu_filter_alpha, "coherence_floor": snaphu_coherence_floor,
             "single_tile": snaphu_single_tile,
             "tile_overlap": snaphu_tile_overlap, "tile_size": snaphu_tile_size,
             "max_single_tile_pixels": snaphu_max_single_tile_pixels,
             "min_region_size": snaphu_min_region_size},
            "topo_with_unwrapped",
        ),
        PipelineStep(
            "TerrainCorrection",
            {
                "source_ref": "topo_with_unwrapped",
                "output_name_ref": "topo",
                "outdir": "pair",
                "dem_name": dem_name,
                "map_projection": map_projection,
                "pixel_spacing_in_meter": pixel_spacing_in_meter,
                  **(snap_grid_alignment_params(official_cells)
                    if timeseries_output else {}),
                "nodata_value_at_sea": nodata_value_at_sea,
                "img_resampling_method": (img_resampling_method if snaphu_coherence_floor is None
                                          else unwrapped_resampling_method),
                "mask_aware_unwrapped": snaphu_coherence_floor is None,
                "unwrapped_resampling_method": unwrapped_resampling_method,
                **({"pair_bands_only": True, "coverage_ref": topographic_ref, "save_dem": False,
                    "save_local_incidence_angle": False} if timeseries_output else {}),
            },
            "terrain_corrected",
        ),
        PipelineStep(
            "WorldSARTiling", {"intermediate_ref": "terrain_corrected"}, "tiling"
        ),
    ]
