"""Generic execution helpers for declared sarpyx pipeline recipes."""

from __future__ import annotations

import importlib
import importlib.util
from dataclasses import dataclass
from pathlib import Path
from types import ModuleType
from typing import Any, Callable

from sarpyx.pipelines.double_product import s1_insar, snap2stamps
from sarpyx.pipelines.single_product import biomass, csg, nisar, s1_strip, s1_tops, tsx
from sarpyx.hooks.subap_features import SubapFeatureConfig
from sarpyx.hooks.worldsar import make_worldsar_zarr_tile_hook, product_output_name
from sarpyx.snapflow import config
from sarpyx.snapflow.insar import run_insar_pipeline
from sarpyx.snapflow.preprocessing import (
    run_biomass_pipeline,
    run_nisar_pipeline,
    run_sentinel_strip_pipeline,
    run_sentinel_tops_pipeline,
    run_tsx_csg_pipeline,
)
from sarpyx.snapflow.runtime import make_context, run_steps


@dataclass(frozen=True)
class PipelineSpec:
    name: str
    input_kind: str
    module: ModuleType
    runner: Callable[..., Any] | None = None
    product_mode: str | None = None


BUILTIN_PIPELINES: dict[str, PipelineSpec] = {
    "s1_tops": PipelineSpec("s1_tops", "single", s1_tops, run_sentinel_tops_pipeline, "S1TOPS"),
    "s1_strip": PipelineSpec("s1_strip", "single", s1_strip, run_sentinel_strip_pipeline, "S1STRIP"),
    "tsx": PipelineSpec("tsx", "single", tsx, run_tsx_csg_pipeline, "TSX"),
    "csg": PipelineSpec("csg", "single", csg, run_tsx_csg_pipeline, "CSG"),
    "biomass": PipelineSpec("biomass", "single", biomass, run_biomass_pipeline, "BM"),
    "nisar": PipelineSpec("nisar", "single", nisar, run_nisar_pipeline, "NISAR"),
    "s1_insar": PipelineSpec("s1_insar", "double", s1_insar, product_mode="S1INSAR"),
    "2stamps": PipelineSpec("2stamps", "double", snap2stamps, product_mode="S1STAMPS"),
}


def load_pipeline(target: str) -> PipelineSpec:
    if target in BUILTIN_PIPELINES:
        return BUILTIN_PIPELINES[target]
    path = Path(target).expanduser()
    module = _load_module_from_path(path) if path.exists() else importlib.import_module(target)
    input_kind = getattr(module, "INPUT_KIND", None)
    if input_kind not in {"single", "double"}:
        raise ValueError(f"Pipeline {target!r} must declare INPUT_KIND = 'single' or 'double'.")
    return PipelineSpec(path.stem if path.exists() else target.rsplit(".", 1)[-1], input_kind, module)


def _load_module_from_path(path: Path) -> ModuleType:
    if not path.is_file():
        raise FileNotFoundError(f"Pipeline file does not exist: {path}")
    spec = importlib.util.spec_from_file_location(f"sarpyx_external_pipeline_{path.stem}", path)
    if spec is None or spec.loader is None:
        raise ImportError(f"Could not load pipeline file: {path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def run_pipeline_target(
    target: str,
    *,
    output_dir,
    input_path=None,
    master=None,
    slave=None,
    params: dict[str, Any] | None = None,
    gpt_path=None,
    gpt_memory="16G",
    gpt_parallelism=6,
    gpt_timeout=None,
    gpt_cache_size="8G",
    snap_userdir=None,
    product_wkt=None,
    grid_registry=None,
    sequence_plan=None,
    cuts_outdir=None,
    tile_writer="zarr",
    keep_intermediate=True,
):
    spec = load_pipeline(target)
    grid_path = grid_registry
    params = dict(params or {})
    official_cells = None
    if sequence_plan is not None:
        from sarpyx.utils.timeseries_grid import read_plan_grid, select_acquisition_tasks

        sequence_plan = Path(sequence_plan).expanduser().resolve(strict=True)
        plan_payload, official_cells = read_plan_grid(sequence_plan)
        if not params.get("timeseries_output"):
            raise ValueError("--sequence-plan requires timeseries_output=true")
        configured_resolution = params.get("timeseries_grid_resolution")
        if (configured_resolution is not None
                and float(configured_resolution) != 10.0):
            raise ValueError(
                "timeseries_grid_resolution conflicts with the frozen sequence plan"
            )
        if spec.input_kind == "single":
            if input_path is None:
                raise ValueError(f"Pipeline {spec.name!r} requires --input.")
            input_path = Path(input_path).expanduser()
            if not input_path.exists():
                raise FileNotFoundError(f"Input product does not exist: {input_path}")
            requested_swath = params.get("sentinel_swath")
            tasks = select_acquisition_tasks(plan_payload, input_path, requested_swath)
            selected_cells = {plan["cell_id"] for plan in tasks}
            official_cells = {
                cell: grid for cell, grid in official_cells.items()
                if cell in selected_cells
            }
            if not official_cells:
                raise ValueError(
                    f"Frozen plan has no official grids for acquisition {selected_id!r}"
                )
            if spec.product_mode == "S1TOPS":
                params["official_cells_by_swath"] = {
                    swath: {plan["cell_id"]: official_cells[plan["cell_id"]]
                            for plan in tasks if plan["swath"] == swath}
                    for swath in {plan["swath"] for plan in tasks}
                }
        elif spec.input_kind == "double":
            from sarpyx.utils.timeseries_metadata import product_id

            reference, secondary = product_id(master), product_id(slave)
            selected_cells = {
                plan["cell_id"] for plan in plan_payload["plans"]
                if (params.get("subswath") is None or plan["swath"] == params["subswath"])
                and any(edge["master_product_name"] == reference
                        and edge["slave_product_name"] == secondary for edge in plan["edges"])
            }
            official_cells = {cell: grid for cell, grid in official_cells.items()
                              if cell in selected_cells}
            if not official_cells:
                raise ValueError("Frozen plan has no cells for the selected pair/subswath")
        params["timeseries_grid_resolution"] = 10.0
        params["official_cells"] = official_cells
    elif (spec.product_mode or "").startswith("S1") and (
        grid_registry is not None or cuts_outdir is not None
    ):
        raise ValueError(
            "Registry-only S1 tiling is unsupported because it does not freeze "
            "the same official grid for Terrain-Correction and cutting. Use "
            "automatic preparation with --grid-registry to generate a task plan, "
            "then process with --sequence-plan. --grid-registry is not a "
            "processing argument."
        )
    output_dir = Path(output_dir).expanduser()
    output_dir.mkdir(parents=True, exist_ok=True)
    _configure_snap(gpt_path, snap_userdir)
    if spec.input_kind == "single":
        return _run_single(
            spec, input_path, output_dir, params, gpt_memory,
            gpt_parallelism, gpt_timeout, gpt_cache_size, product_wkt,
            grid_path, cuts_outdir, tile_writer, keep_intermediate,
            official_cells,
        )
    return _run_double(
        spec, master, slave, output_dir, params, gpt_memory,
        gpt_parallelism, gpt_timeout, gpt_cache_size, product_wkt,
        grid_path, cuts_outdir, tile_writer, official_cells,
    )


def _configure_snap(gpt_path, snap_userdir) -> None:
    config.GPT_PATH = config.resolve_gpt_path(gpt_path)
    if snap_userdir:
        config.SNAP_USERDIR = str(Path(snap_userdir).expanduser())


def _resolve_grid_path(grid_path):
    if grid_path is None:
        grid_path = config.GRID_REGISTRY_PATH
    if grid_path is None:
        raise ValueError(
            "Tiling requires resolved official-cell definitions from a generated "
            "task plan. Use --grid-registry during automatic preparation, then "
            "pass the generated plan with --sequence-plan."
        )
    path = Path(grid_path).expanduser()
    if not path.is_file():
        raise FileNotFoundError(f"Official Major TOM registry not found: {path}")
    if path.suffix.lower() in {".json", ".geojson"}:
        raise ValueError(
            "GeoJSON/grid paths are not accepted during processing. Use "
            "--grid-registry during automatic preparation, then pass the "
            "generated plan with --sequence-plan."
        )
    return path


def _run_single(spec, input_path, output_dir, params, gpt_memory, gpt_parallelism, gpt_timeout, gpt_cache_size, product_wkt, grid_path, cuts_outdir, tile_writer, keep_intermediate, official_cells=None):
    if input_path is None:
        raise ValueError(f"Pipeline {spec.name!r} requires --input.")
    input_path = Path(input_path).expanduser()
    cuts_requested = cuts_outdir is not None
    if spec.runner is not None:
        cuts_outdir = Path(cuts_outdir).expanduser() if cuts_outdir else output_dir / "tiles"
        if official_cells is None and (grid_path is not None or cuts_requested):
            grid_path = _resolve_grid_path(grid_path)
        params.setdefault("pre_write_hook", _pre_write_hook(spec, input_path, tile_writer, params))
        params.setdefault("product_name", product_output_name(input_path))
        runner_params = dict(params)
        runner_params.pop("official_cells", None)
        return spec.runner(
            input_path,
            output_dir,
            gpt_memory=gpt_memory,
            gpt_parallelism=gpt_parallelism,
            gpt_timeout=gpt_timeout,
            gpt_cache_size=gpt_cache_size,
            product_wkt=product_wkt,
            grid_path=grid_path,
            cuts_outdir=cuts_outdir,
            product_mode=spec.product_mode,
            tile_writer=tile_writer,
            keep_intermediate=keep_intermediate,
            official_cells=official_cells,
            **runner_params,
        )
    recipe = _recipe(spec.module, params)
    gpt_kwargs = dict(gpt_memory=gpt_memory, gpt_parallelism=gpt_parallelism, gpt_timeout=gpt_timeout, gpt_cache_size=gpt_cache_size)
    if official_cells is None and (grid_path is not None or cuts_requested):
        grid_path = _resolve_grid_path(grid_path)
    metadata = _tiling_metadata(
        spec, product_wkt, grid_path, cuts_outdir, tile_writer,
        official_cells=official_cells,
    )
    ctx = make_context(input_path, output_dir, getattr(spec.module, "OUTPUT_FORMAT", "BEAM-DIMAP"), gpt_kwargs, metadata=metadata)
    run_steps(ctx, recipe)
    return ctx.current_product


def _run_double(spec, master, slave, output_dir, params, gpt_memory, gpt_parallelism, gpt_timeout, gpt_cache_size, product_wkt, grid_path, cuts_outdir, tile_writer, official_cells=None):
    if master is None or slave is None:
        raise ValueError(f"Pipeline {spec.name!r} requires --master and --slave.")
    master_path = Path(master).expanduser()
    cuts_requested = cuts_outdir is not None
    cuts_outdir = Path(cuts_outdir).expanduser() if cuts_outdir else output_dir / "tiles"
    if official_cells is None and (grid_path is not None or cuts_requested):
        grid_path = _resolve_grid_path(grid_path)
    return run_insar_pipeline(
        master_path,
        slave,
        output_dir,
        recipe=_recipe(spec.module, params),
        gpt_path=config.GPT_PATH,
        memory=gpt_memory,
        parallelism=gpt_parallelism,
        timeout=gpt_timeout,
        snap_userdir=config.SNAP_USERDIR,
        cache_size=gpt_cache_size,
        metadata=_tiling_metadata(
            spec,
            product_wkt,
            grid_path,
            cuts_outdir,
            tile_writer,
            pre_write_hook=_pre_write_hook(spec, master_path, tile_writer),
            product_name=product_output_name(master_path),
            official_cells=official_cells,
        ),
    )


def _recipe(module: ModuleType, params: dict[str, Any]):
    steps = getattr(module, "steps", None)
    if steps is None:
        raise ValueError(f"Pipeline module {module.__name__!r} must define steps(**kwargs).")
    return steps(**params)


def _tiling_metadata(spec, product_wkt, grid_path, cuts_outdir, tile_writer, pre_write_hook=None, product_name=None, official_cells=None):
    if grid_path is not None and official_cells is None:
        raise ValueError(
            "Tiling requires resolved official-cell definitions; registry paths "
            "are supported only during automatic task preparation."
        )
    if official_cells is None or cuts_outdir is None:
        return {}
    product_mode = getattr(spec.module, "PRODUCT_MODE", spec.product_mode or "CUSTOM")
    metadata = {
        "cuts_outdir": Path(cuts_outdir).expanduser(),
        "product_mode": product_mode,
        "tile_writer": tile_writer,
    }
    if product_wkt is not None:
        metadata["product_wkt"] = product_wkt
    if pre_write_hook is not None:
        metadata["pre_write_hook"] = pre_write_hook
    if product_name is not None:
        metadata["product_name"] = product_name
    metadata["official_cells"] = official_cells
    return metadata


def _pre_write_hook(spec, product_path, tile_writer, params=None):
    product_mode = getattr(spec.module, "PRODUCT_MODE", spec.product_mode)
    if tile_writer != "zarr" or product_mode not in {"S1TOPS", "S1STRIP", "S1INSAR"}:
        return None
    # The recipe CLI (including PBS workers) must share the H-Alpha window
    # with derived Zarr features, just like the worldsar CLI.
    window_size = (params or {}).get("sentinel_pdec_window_size", 5)
    subap_features = SubapFeatureConfig(
        enabled=product_mode != "S1INSAR", window_size=window_size,
    )
    subap_features.validate()
    return make_worldsar_zarr_tile_hook(
        product_path,
        product_mode=product_mode,
        product_name=product_output_name(product_path),
        subap_features=subap_features,
    )
