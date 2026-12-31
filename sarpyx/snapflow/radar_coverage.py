"""Coverage from original complex radar samples, independent of feature values."""

import re
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from sarpyx.snapflow.dimap import materialized_band_names

SUPPORT_BAND = "worldsar_radar_support"
GAP_REASON = "contiguous radar coverage gap"


def append_radar_support(source, target, tc_params, gpt_kwargs, *, pair):
    """Map original sample support with nearest neighbour, then attach it to the TC grid."""
    from sarpyx.snapflow.gpt import create_gpt_operator
    from sarpyx.snapflow.snaphu import _write_band_maths
    from sarpyx.snapflow.terrain import append_aligned_bands, polarimetric_tc_params

    pattern = (r"i_ifg_(?:IW[1-3]_)?(?:HH|HV|VH|VV)_.+" if pair
               else r"i_(?:IW[1-3]_)?(?:HH|HV|VH|VV)")
    names = set(materialized_band_names(source))
    components = [(name, "q_" + name[2:]) for name in sorted(names)
                  if re.fullmatch(pattern, name, re.IGNORECASE)]
    if not components or any(q not in names for _, q in components):
        raise ValueError(f"Cannot determine radar coverage without full-aperture I/Q: {source}")
    # One missing polarization is enough to make joint coverage incomplete.
    # For pairs, either missing input produces a zero complex interferogram.
    valid = " && ".join(
        f"(({i} != 0 || {q} != 0) && {i} >= -3.4e38 && {i} <= 3.4e38"
        f" && {q} >= -3.4e38 && {q} <= 3.4e38)"
        for i, q in components
    )
    with TemporaryDirectory(prefix=".radar-support-", dir=target.parent) as directory:
        work = Path(directory)
        radar = work / "RadarSupport.dim"
        gpt = create_gpt_operator(source, work, "BEAM-DIMAP", **gpt_kwargs)
        _write_band_maths(gpt, source, radar, [(SUPPORT_BAND, f"if {valid} then 1 else 0", "1")])
        params = polarimetric_tc_params(tc_params, [SUPPORT_BAND])
        params["img_resampling_method"] = "NEAREST_NEIGHBOUR"
        gpt = create_gpt_operator(radar, work, "BEAM-DIMAP", **gpt_kwargs)
        mapped = gpt.terrain_correction(output_name="MappedRadarSupport", **params)
        if mapped is None:
            raise RuntimeError(f"Radar support terrain correction failed: {gpt.last_error_summary()}")
        mapped = Path(mapped)
        bands = [name for name in materialized_band_names(mapped)
                 if re.fullmatch(rf"{SUPPORT_BAND}(?:_(?:HH|HV|VH|VV))?", name)]
        if len(bands) != 1:
            raise RuntimeError(f"Expected exactly one mapped radar support band in {mapped}: {bands}")
        if bands[0] != SUPPORT_BAND:
            renamed = work / "CanonicalRadarSupport.dim"
            _write_band_maths(gpt, mapped, renamed, [(SUPPORT_BAND, bands[0], "1")])
            mapped = renamed
        append_aligned_bands(target, mapped, [SUPPORT_BAND])


def classify_support_window(src, window):
    """Encode 1 = measured support, 2 = sparse missing samples, 0 = coverage gap."""
    from rasterio.windows import Window
    from scipy.ndimage import binary_opening

    # Two pixels cover both the erosion and dilation radius of the 3×3
    # opening. This also detects a gap that only clips a cell boundary.
    x, y = int(window.col_off), int(window.row_off)
    w, h = int(window.width), int(window.height)
    x0, y0 = max(x - 2, 0), max(y - 2, 0)
    x1, y1 = min(x + w + 2, src.width), min(y + h + 2, src.height)
    missing = src.read(1, window=Window(x0, y0, x1 - x0, y1 - y0)) != 1
    gaps = binary_opening(missing, structure=np.ones((3, 3), dtype=bool))
    classes = np.ones(missing.shape, dtype=np.uint8)
    classes[missing] = 2
    classes[gaps] = 0
    return classes[y - y0:y - y0 + h, x - x0:x - x0 + w]
