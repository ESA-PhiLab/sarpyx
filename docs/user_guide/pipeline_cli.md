# Generic Pipeline CLI

For end-to-end command examples, start with [CLI Usage Examples](cli_examples.md).

`sarpyx pipeline` runs an explicit pipeline recipe. Use it when product-type
inference is not desired, or when a recipe needs named inputs such as a
master/slave pair.

The former `sarpyx worldsar` command has been retired. Use `sarpyx pipeline`
with an explicit recipe, or use `plan-timeseries` followed by the planned
pipeline/publication workflow for a frozen acquisition sequence.

## Built-In Pipelines

List the built-in recipes:

```bash
sarpyx pipeline --list
```

Run a single-product recipe by name:

```bash
sarpyx pipeline s1_tops \
  --input /data/product.SAFE \
  --output /data/out \
  --gpt-path /opt/miniconda3/envs/sarpyx/opt/esa-snap/bin/gpt \
  --param sentinel_swath=IW2
```

Orbit-correction failures stop processing by default, including missing orbit
files and network errors. Prepare the required orbit cache before offline runs.
Continuing uncorrected requires an explicit `orbit_continue_on_fail=true`;
a network failure never enables that fallback automatically.

Run the double-product Sentinel-1 InSAR recipe:

```bash
sarpyx pipeline s1_insar \
  --master /data/master.SAFE \
  --slave /data/slave.SAFE \
  --output /data/insar-out \
  --sequence-plan /data/plans/sequence-plan.json \
  --cuts-outdir /data/insar-out/tiles \
  --gpt-path /opt/miniconda3/envs/sarpyx/opt/esa-snap/bin/gpt \
  --param selected_polarisations='["VV"]' \
  --param use_esd=false
```

By default, `s1_insar` processes the full swath. Add `--param subswath=IW2`
only when intentionally limiting the run to one subswath. Tiling does not need
`--product-wkt` for `s1_insar`; the footprint is derived from the terrain-corrected
BEAM-DIMAP product.

`--param aoi_wkt='POLYGON ((...))'` crops both TOPO and DEFO inputs to the same
WGS84 box before unwrapping. The WORLDSAR timeseries worker already supplies the
requested cells' bounding box plus `PAIR_AOI_BUFFER_M` (default 1600 m per side).
Keep a context margin; there is no universal minimum box size guaranteeing
unwrapping accuracy.

SNAPHU uses one solve up to 6 million radar pixels, otherwise overlapping
subwindows (target size 3000 pixels, overlap 160). These are radar pixels,
not the final 10 m grid pixels. `--param snaphu_min_region_size=1000` controls
SNAPHU's native `MINREGIONSIZE` for tiled assembly, merging small assembly
regions to reduce secondary-network fragmentation without resampling or
discarding input pixels. The tile size, overlap and single-window budget remain
configurable through `snaphu_tile_size`, `snaphu_tile_overlap` and
`snaphu_max_single_tile_pixels`. Failed solver exports are retained under
`snaphu-*` for diagnosis only; successful exports are cleaned after merging.
Jobs never resume them. The WORLDSAR worker requires a fresh run directory,
while existing downloaded products can be reused.
Generated timeseries PBS jobs disable automatic reruns (`#PBS -r n`) for this
reason. Retry an interrupted job explicitly with a fresh `RUN_ID`.

Timeseries publication preserves the native acquisition coverage-class band as
`geometry/radar_support`: `0` = contiguous coverage gap, `1` = measured radar
support, `2` = sparse missing samples. It is float32 so unproduced slots can
remain NaN; `availability/geometry/radar_support` distinguishes those slots.
This geometric classification is separate from the per-polarization
`finite_support` science mask. Publication validates every native tile's
chunks, bands and required pair unwrap fields before creating shared stores.
Unknown science bands still fail explicitly. Incomplete existing stores are
never repaired automatically; diagnose the failed run and start a fresh job.

`plan-timeseries --coverage-product /data/product.SAFE` (repeat per input)
retains only cells fully covered by one common TOPS subswath for every date.
It uses each polarization's burst-validity samples and azimuth-time geolocation,
not the nominal swath hull. Rejected whole cell sequences are listed in
`excluded_cells`; no dates are removed from retained sequences. If none remain,
the result is an exclusion report, not a runnable sequence plan.

Compatible AOI memberships can share a physical sequence and its raster slots.
The index's `series_id`/`modality_id` identify the source AOI membership;
`physical_series_id`/`physical_modality_id` identify stored coordinates.
Both memberships are queryable without duplicating imagery. Conflicting
geometry, time/order, processing metadata and writes remain errors.

The `s1_tops` recipe also accepts `--param aoi_wkt='POLYGON ((...))'`.
Subaperture and polarimetric features are computed before this spatial subset;
only the merged radar raster passed to terrain correction is cropped, without
decimation. The WORLDSAR worker supplies the requested official cells plus
`ACQUISITION_AOI_BUFFER_M` (default 1600 m per side). The official pixel grid and
coverage validation remain unchanged. Two-thread runs execute the complex and
polarimetric terrain-correction passes sequentially with the full configured
heap/cache, rather than halving both budgets for parallel passes.
On POSIX hosts, a GPT timeout terminates its owned shell/wrapper/JVM process
group, so a descendant cannot keep output pipes open indefinitely.

For focused local InSAR tests, `s1_insar` accepts positive, ordered
`--param first_burst_index=3 --param last_burst_index=7`, applied to both
endpoints. Defaults remain 1..9999 (all available bursts). The WORLDSAR
dispatcher forwards optional `INSAR_FIRST_BURST`/`INSAR_LAST_BURST`; leave them
unset for complete production scenes. A smaller burst selection must still
cover every requested official cell and its processing context.

`--param NAME=VALUE` values are parsed as JSON when possible. Unquoted values
such as `IW2` remain strings; `false`, `2`, and `["VV"]` become a boolean,
integer, and list.

After an InSAR run, validate the declared output and tile roots:

```bash
rg --files /data/insar-out /data/insar-out/tiles \
  | rg '\.(dim|zarr|json|pdf)$|cut_report'
```

Expected artifacts include the terrain-corrected BEAM-DIMAP product, Zarr tile
stores, a cut report, and a validation PDF.

## External Pipeline Files

An external pipeline file must declare its input kind and a `steps` function:

```python
from sarpyx.snapflow.runtime import PipelineStep

INPUT_KIND = "double"

def steps(subswath=None):
    return [
        PipelineStep("TopsarSplit", {"source_ref": "master", "outdir": "master", "subswath": subswath}, "master_split"),
    ]
```

Then run it by path:

```bash
sarpyx pipeline /path/to/my_pipeline.py \
  --master /data/master.SAFE \
  --slave /data/slave.SAFE \
  --output /data/out \
  --param subswath=IW2
```

Supported input kinds are:

- `single`: requires `--input`.
- `double`: requires `--master` and `--slave`.

The generic command uses the same GPT performance defaults as `worldsar`:

```text
--gpt-parallelism 6
--gpt-memory 16G
--gpt-cache-size 8G
```
