# CLI Usage Examples

The installed CLI surface is:

- `sarpyx pipeline`
- `sarpyx publish-timeseries`
- `sarpyx verify-timeseries`
- `sarpyx-pipeline`

Use `uv run` before the command when working from the repository without activating the environment.

## Discover Commands

```bash
uv run sarpyx --help
uv run sarpyx pipeline --help
uv run sarpyx pipeline --list
```

Built-in pipeline recipes:

| Recipe | Inputs |
| --- | --- |
| `s1_tops` | `--input` |
| `s1_strip` | `--input` |
| `tsx` | `--input` |
| `csg` | `--input` |
| `biomass` | `--input` |
| `nisar` | `--input` |
| `s1_insar` | `--master` and `--slave` |

## Frozen-Plan Acquisition Workflow

Plan source membership and official cells before executing an acquisition. The
frozen plan, not a mutable grid registry, is the worker's execution authority.

```bash
sarpyx plan-timeseries \
  --database /data/source/database.parquet \
  --pairs /data/source/pairs.parquet \
  --grid-registry /data/grid/major-tom.parquet \
  --modality-id S1_631 \
  --output /data/task/sequence-plan.json

sarpyx pipeline s1_tops \
  --input /data/product.SAFE \
  --output /data/task/run \
  --cuts-outdir /data/task/run/tiles \
  --sequence-plan /data/task/sequence-plan.json \
  --gpt-path "$GPT_PATH" \
  --param timeseries_output=true
```

Set recipe parameters with repeated `--param NAME=VALUE` options. Product mode
is inferred from product metadata; the retired `worldsar` command and old
`--grid-path` option are not supported.

## Publish WorldSAR Timeseries

Publication is owned by sarpyx, independently of any outer WorldSAR checkout,
PBS configuration or task wrapper. Install the `io` extra for Parquet support.
These commands consume **already validated** native tiles; they do not run SNAP
or recompute/resample features.

```bash
sarpyx publish-timeseries \
  --tiles /data/task/run/tiles \
  --run-dir /data/task/run \
  --dataset /data/task/02-GSLC \
  --kind acquisition \
  --product /data/input/product.SAFE \
  --sequence-plan /data/task/sequence-plan.json

sarpyx verify-timeseries /data/task/02-GSLC
sarpyx verify-timeseries /data/task/02-GSLC --write-checksums
```

For a pair, use `--kind pair`, two ordered `--product` arguments (reference
first, secondary second), and `--swath IW1` (or IW2/IW3).

The frozen sequence plan contains the resolved source membership. Sarpyx
collects SAFE/DIMAP metadata, packages observation arrays and shared terrain,
and writes flat metadata and indexes under an exclusive publication lock.
Checksum inventories are created or refreshed explicitly with
`--write-checksums`; verification detects missing, modified and unexpected files.

**Successful publication removes this run's native tile copies.** Native tiles
are retained if finalization fails. `--discard-intermediates` additionally
removes generated DIMAP products inside that run, after successful publication.
Inputs and shared caches are not removed. Use a fresh dataset root for
incompatible processing/layout versions; publication is serialized but is not a
multi-file transaction.

## Explicit Single-Product Pipeline

Use `sarpyx pipeline` when you want to choose the recipe yourself using metadata-derived product inference.

```bash
uv run sarpyx pipeline s1_tops \
  --input /data/product.SAFE \
  --output /data/out/s1_tops \
  --sequence-plan /data/task/sequence-plan.json \
  --cuts-outdir /data/out/s1_tops/tiles \
  --gpt-path "$GPT_PATH" \
  --param sentinel_swath=IW2 \
  --param selected_polarisations='["VV"]'
```

## Sentinel-1 InSAR Pipeline

`s1_insar` is the built-in double-product recipe.

```bash
uv run sarpyx pipeline s1_insar \
  --master /data/master.SAFE \
  --slave /data/slave.SAFE \
  --output /data/out/insar \
  --sequence-plan /data/task/sequence-plan.json \
  --cuts-outdir /data/out/insar/tiles \
  --gpt-path "$GPT_PATH" \
  --param selected_polarisations='["VV"]' \
  --param use_esd=false
```

This runs the full swath by default. Add `--param subswath=IW2` only when you
want a single-subswath InSAR run. Do not pass `--product-wkt`; `s1_insar` derives
the tiling footprint from the terrain-corrected BEAM-DIMAP output.

`--param NAME=VALUE` parses JSON values when possible. For example, `false` becomes a boolean, `2` becomes an integer, and `'["VV"]'` becomes a list.

## External Pipeline File

An external pipeline file must declare `INPUT_KIND` and a `steps` function.

```python
from sarpyx.snapflow.runtime import PipelineStep

INPUT_KIND = "single"

def steps(subswath=None):
    return [
        PipelineStep(
            "TopsarSplit",
            {"source_ref": "input", "outdir": "split", "subswath": subswath},
            "split",
        )
    ]
```

Run it by path:

```bash
uv run sarpyx pipeline /path/to/my_pipeline.py \
  --input /data/product.SAFE \
  --output /data/out/custom \
  --gpt-path "$GPT_PATH" \
  --param subswath=IW2
```

## Output Checks

After a run, inspect only the declared output roots:

```bash
rg --files /data/out/worldsar /data/out/worldsar/tiles \
  | rg '\.(dim|h5|zarr|tif|tiff|npz|npy|pkl|txt|pdf|json)$'
```

For `s1_insar`, check the pair output and the declared tile directory:

```bash
INSAR_OUT=/data/out/insar
INSAR_TILES=/data/out/insar/tiles

rg --files "$INSAR_OUT" "$INSAR_TILES" \
  | rg '\.(dim|zarr|json|pdf)$|cut_report'
```

Expected InSAR artifacts include the terrain-corrected BEAM-DIMAP product,
Zarr tile stores under `--cuts-outdir`, a cut report, and a validation PDF.

For the August 2024 Sentinel-1 pair used in local regression work, the helper
`scripts/insar_pair.sh` downloads the exact products with phidown, runs the
full-swath recipe, and performs the same artifact checks. Run
`scripts/insar_pair.sh --preflight` first to validate local tooling, paths, and
free space without starting the download.

For setup details, see [Installation](installation.md). For more pipeline-specific detail, see [Generic Pipeline CLI](pipeline_cli.md).
