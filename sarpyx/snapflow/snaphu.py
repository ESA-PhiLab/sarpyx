"""Run SNAPHU on SNAP interferograms in radar geometry."""

from __future__ import annotations

import os
import re
import signal
import shutil
import subprocess
from contextlib import contextmanager, suppress
from pathlib import Path
from tempfile import TemporaryDirectory, mkdtemp
from time import perf_counter
from xml.etree import ElementTree as ET

import numpy as np

from sarpyx.snapflow.dimap import materialized_band_names, spectral_band_names
from sarpyx.snapflow.engine import GPT
from sarpyx.snapflow.terrain import append_aligned_bands
from sarpyx.utils.timeseries import normalize_pair_band_name

SOLVER_TILE_SIZE = 3000
SOLVER_TILE_OVERLAP = 160
MAX_SINGLE_TILE_PIXELS = 6_000_000
# Avoid excessive fragmentation of the secondary network during tile assembly.
SOLVER_MIN_REGION_SIZE = 1000


@contextmanager
def unwrapping_workspace(parent):
    """Keep failed exports for diagnosis only; new jobs never resume them."""
    directory = Path(mkdtemp(prefix="snaphu-", dir=parent))
    try:
        yield directory
    except BaseException:
        print(f"SNAPHU failed; retaining solver workspace: {directory}", flush=True)
        raise
    else:
        shutil.rmtree(directory)


def solver_grid(height, width, *, single_tile, tile_size, tile_overlap, max_single_tile_pixels):
    """Choose one AOI solve or a balanced SNAPHU grid, accounting for overlap."""
    if single_tile or 0 < height * width <= max_single_tile_pixels:
        return 1, 1

    def tile_count(length):
        stride = tile_size - tile_overlap
        return max(1, (length - tile_overlap + stride - 1) // stride)

    def tile_length(length, count):
        return (length + (count - 1) * tile_overlap + count - 1) // count

    rows, cols = tile_count(height), tile_count(width)
    if max_single_tile_pixels:
        while True:
            tile_height, tile_width = tile_length(height, rows), tile_length(width, cols)
            if tile_height * tile_width <= max_single_tile_pixels:
                break
            if tile_height >= tile_width:
                rows += 1
            else:
                cols += 1
    return rows, cols


def snaphu_executable() -> str:
    executable = shutil.which(os.environ.get("SNAPHU_EXECUTABLE") or "snaphu")
    if executable is None:
        raise FileNotFoundError("Install SNAPHU on PATH or set SNAPHU_EXECUTABLE")
    return str(Path(executable).resolve())


def _node(graph, node_id, operator, sources=(), **parameters):
    node = ET.SubElement(graph, "node", id=node_id)
    ET.SubElement(node, "operator").text = operator
    inputs = ET.SubElement(node, "sources")
    for index, source in enumerate(sources):
        key = "sourceProduct" if index == 0 else f"sourceProduct.{index}"
        ET.SubElement(inputs, key, refid=source)
    params = ET.SubElement(node, "parameters")
    for key, value in parameters.items():
        ET.SubElement(params, key).text = str(value)
    return params


def _graph(name):
    graph = ET.Element("graph", id=name)
    ET.SubElement(graph, "version").text = "1.0"
    return graph


def _run_graph(gpt, graph, workdir, output):
    path = workdir / f"{graph.attrib['id']}.xml"
    ET.ElementTree(graph).write(path, encoding="utf-8")
    if gpt.run_graph(path, output) is None:
        raise RuntimeError(f"{graph.attrib['id']} failed: {gpt.last_error_summary()}")


def _solve(command, workdir, timeout):
    # Tiled SNAPHU forks workers. Terminate the whole group on timeout before
    # removing the work directory they are using.
    with subprocess.Popen(command, cwd=workdir, start_new_session=True) as process:
        try:
            status = process.wait(timeout=timeout)
        except (subprocess.TimeoutExpired, KeyboardInterrupt):
            with suppress(ProcessLookupError):
                os.killpg(process.pid, signal.SIGKILL)
            raise
        if status:
            raise subprocess.CalledProcessError(status, command)


def _mask_inputs(wrapped, correlation, shape):
    phase = np.memmap(wrapped, dtype="<f4", mode="r+", shape=shape)
    coherence = np.memmap(correlation, dtype="<f4", mode="r+", shape=shape)
    mask = np.memmap(wrapped.parent / "valid.bin", dtype=np.uint8, mode="w+", shape=shape)
    any_valid = False
    for row in range(0, shape[0], 128):
        block = slice(row, row + 128)
        p, c = phase[block], coherence[block]
        valid = np.isfinite(p) & np.isfinite(c) & (c > 0) & (c <= 1)
        any_valid |= bool(valid.any())
        mask[block] = valid
        p[~valid] = 0
        c[~valid] = 0
    if not any_valid:
        raise ValueError(f"No valid phase/coherence samples in {wrapped}")
    mask.flush()
    phase.flush()
    coherence.flush()
    return mask


def _floor_inputs(wrapped, correlation, shape, floor):
    """Make SNAPHU inputs finite without changing the source interferogram."""
    phase = np.memmap(wrapped, dtype="<f4", mode="r+", shape=shape)
    coherence = np.memmap(correlation, dtype="<f4", mode="r+", shape=shape)
    raised_count = missing_phase_count = 0
    for row in range(0, shape[0], 128):
        p, c = phase[row:row + 128], coherence[row:row + 128]
        missing_phase = ~np.isfinite(p)
        raised = missing_phase | ~np.isfinite(c) | (c < floor)
        raised_count += int(np.count_nonzero(raised))
        missing_phase_count += int(np.count_nonzero(missing_phase))
        p[missing_phase] = 0
        c[raised] = floor
        np.minimum(c, 1, out=c)
    phase.flush()
    coherence.flush()
    return raised_count, missing_phase_count


def unwrap(
    gpt: GPT, source: Path, mode: str, workdir: Path, *, single_tile: bool = False,
    tile_overlap: int = SOLVER_TILE_OVERLAP,
    tile_size: int = SOLVER_TILE_SIZE,
    max_single_tile_pixels: int = MAX_SINGLE_TILE_PIXELS,
    min_region_size: int = SOLVER_MIN_REGION_SIZE,
    coherence_floor: float | None = None,
) -> dict[str, Path]:
    """Export one phase/coherence pair per polarization and return ENVI outputs."""
    executable = snaphu_executable()
    names = spectral_band_names(source)
    coherence = {
        re.sub(r"^(coh|coherence)_", "", normalize_pair_band_name(name).lower()): name
        for name in names if name.lower().startswith(("coh_", "coherence_"))
    }
    phases = [name for name in names if name.lower().startswith("phase_ifg_")]
    if not phases:
        raise ValueError(f"No wrapped interferogram phase bands in {source}")
    dimensions = ET.parse(source).find("Raster_Dimensions")
    width = int(dimensions.findtext("NCOLS"))
    height = int(dimensions.findtext("NROWS"))
    rows, cols = solver_grid(height, width, single_tile=single_tile, tile_size=tile_size,
                             tile_overlap=tile_overlap, max_single_tile_pixels=max_single_tile_pixels)
    print(f"SNAPHU_GRID {mode} raster={width}x{height} tiles={rows}x{cols} "
          f"overlap={tile_overlap if rows * cols > 1 else 0}", flush=True)
    outputs = {}
    for phase in phases:
        export_start = perf_counter()
        identity = normalize_pair_band_name(phase).split("_", 2)[2]
        corr = coherence.get(identity.lower())
        if corr is None:
            raise ValueError(f"No matching coherence for {phase} in {source}")
        export = workdir / f"{mode}_{identity}"
        export.mkdir()
        graph = _graph("SnaphuExport")
        _node(graph, "Read", "Read", file=source.resolve())
        # Isolate each phase: older SNAP writers only configure one polarization.
        _node(graph, "SelectPair", "Subset", ("Read",),
              sourceBands=f"{phase},{corr}", copyMetadata="true")
        _node(graph, "Export", "SnaphuExport", ("SelectPair",), targetFolder=export.resolve(),
              statCostMode=mode, initMethod="MCF",
               numberOfTileRows=rows, numberOfTileCols=cols,
               rowOverlap=tile_overlap, colOverlap=tile_overlap,
              numberOfProcessors=min(16, gpt.parallelism or 1))
        _run_graph(gpt, graph, export, source)
        configs = list(export.rglob("snaphu.conf"))
        if len(configs) != 1:
            raise RuntimeError(f"Expected one SNAP SNAPHU configuration in {export}, got {configs}")
        config = configs[0]
        if rows * cols > 1:
            # Native SNAPHU control: merge small assembly regions, not raster
            # pixels. The solver's wrapped phase/coherence and mask are unchanged.
            with config.open("a") as stream:
                stream.write(f"\nMINREGIONSIZE {min_region_size}\n")
        wrapped = config.parent / f"{phase}.snaphu.img"
        correlation = config.parent / f"{corr}.snaphu.img"
        # SNAP's writer uses .snaphu.img; derive the output from its config.
        parameters = dict(line.split(None, 1) for line in config.read_text().splitlines()
                          if line.strip() and not line.lstrip().startswith("#"))
        output = config.parent / parameters["OUTFILE"].strip()
        header = output.with_suffix(".hdr")
        if not wrapped.is_file() or not correlation.is_file() or not header.is_file():
            raise RuntimeError(f"Incomplete SNAPHU export for {phase} in {config.parent}")
        mask = None
        mask_args = []
        if coherence_floor is None:
            mask = _mask_inputs(wrapped, correlation, (height, width))
            mask_args = ["-M", "valid.bin"]
        else:
            raised, missing_phase = _floor_inputs(wrapped, correlation, (height, width), coherence_floor)
            print(f"SNAPHU_COHERENCE_FLOOR {mode} {identity} floor={coherence_floor} "
                  f"floored_pixels={raised} nonfinite_wrapped_filled={missing_phase}", flush=True)
        solve_start = perf_counter()
        print(f"Running SNAPHU {mode} on {phase}", flush=True)
        # TopoPhaseRemoval changes the phase name; SNAP's exporter may then
        # leave CORRFILE empty even though it exported the correct coherence.
        try:
            _solve([executable, "-f", config.name, "-c", correlation.name,
                     *mask_args, wrapped.name, str(width)], config.parent, gpt.timeout)
        except (subprocess.CalledProcessError, subprocess.TimeoutExpired) as exc:
            raise RuntimeError(f"SNAPHU {mode} failed for {phase}: {exc}") from exc
        print(f"SNAPHU_TIMING {mode} {identity} export_s={solve_start - export_start:.3f} "
              f"solve_s={perf_counter() - solve_start:.3f} pixels={width * height}", flush=True)
        if not output.is_file() or output.stat().st_size != width * height * 4:
            raise RuntimeError(f"SNAPHU returned an incomplete phase raster: {output}")
        data = np.memmap(output, dtype="<f4", mode="r+", shape=(height, width))
        invalid_input = invalid_solution = 0
        for row in range(0, height, 128):
            block = slice(row, row + 128)
            if mask is None:
                invalid_solution += np.count_nonzero(~np.isfinite(data[block]))
                continue
            invalid = mask[block] == 0
            invalid_input += np.count_nonzero(invalid)
            invalid_solution += np.count_nonzero(~np.isfinite(data[block]) & ~invalid)
            data[block][invalid] = np.nan
        data.flush()
        if mask is None and invalid_solution:
            raise RuntimeError(f"SNAPHU produced {invalid_solution} nonfinite samples for {phase}")
        print(f"SNAPHU_VALIDITY {mode} {identity} masked_input={invalid_input} "
              f"nonfinite_solution_on_valid_input={invalid_solution}", flush=True)
        outputs[f"Unw_Phase_{mode}_{identity}"] = header
    return outputs


def merge_unwrapped(gpt: GPT, source: Path, phases: dict[str, Path], workdir: Path) -> Path:
    """Attach ENVI rasters to the original SNAP geometry with explicit band names."""
    output = gpt.outdir / f"{source.stem}_UNW.dim"
    graph = _graph("MergeUnwrappedPhase")
    _node(graph, "RadarGeometry", "Read", file=source.resolve())
    sources = ["RadarGeometry"]
    bands = ET.Element("targetBands")
    for index, (name, header) in enumerate(phases.items(), start=1):
        node_id = f"Phase{index}"
        _node(graph, node_id, "Read", file=header.resolve(), formatName="ENVI")
        sources.append(node_id)
        band = ET.SubElement(bands, "targetBand")
        for key, value in {"name": name, "type": "float32", "unit": "abs_phase",
                           "expression": f"${index + 1}.{header.name.removesuffix('.snaphu.hdr')}"}.items():
            ET.SubElement(band, key).text = value
    _node(graph, "PhaseBands", "BandMaths", sources).append(bands)
    _node(graph, "Merge", "BandMerge", ("RadarGeometry", "PhaseBands"))
    _node(graph, "Write", "Write", ("Merge",), file=output.resolve(), formatName="BEAM-DIMAP")
    _run_graph(gpt, graph, workdir, output)
    return output


def _write_band_maths(gpt, source, output, expressions):
    graph = _graph(output.stem)
    _node(graph, "Read", "Read", file=source.resolve())
    params = _node(graph, "Maths", "BandMaths", ("Read",))
    bands = ET.SubElement(params, "targetBands")
    for name, expression, unit in expressions:
        band = ET.SubElement(bands, "targetBand")
        for key, value in {"name": name, "type": "float32", "expression": expression, "unit": unit}.items():
            ET.SubElement(band, key).text = value
    _node(graph, "Write", "Write", ("Maths",), file=output.resolve(), formatName="BEAM-DIMAP")
    _run_graph(gpt, graph, output.parent, output)


def terrain_correct_unwrapped(
    gpt, source: Path, params: dict, create_gpt, *, phase_kernel: str = "BILINEAR_INTERPOLATION",
) -> Path:
    """Interpolate phase times validity and validity, then divide where supported."""
    names = params.get("source_bands") or materialized_band_names(source)
    phases = [name for name in names if name.lower().startswith("unw_phase_")]
    if not phases:
        raise ValueError(f"No unwrapped phase bands selected for terrain correction in {source}")
    regular = [name for name in names if name not in phases]
    if not regular:
        raise ValueError(f"No regular InSAR bands selected for terrain correction in {source}")
    output_name = params.get("output_name", f"{source.stem}_TC")
    final = gpt.outdir / f"{output_name}.dim"
    if final.exists() or final.with_suffix(".data").exists():
        raise FileExistsError(f"Refusing to overwrite an existing TC product: {final}")

    with TemporaryDirectory(prefix=".phase-tc-", dir=gpt.outdir) as directory:
        workdir = Path(directory)
        radar = workdir / "WeightedRadarPhase.dim"
        expressions, weighted_bands = [], []
        for i, phase in enumerate(phases):
            value, weight = f"weighted_phase_{i}", f"phase_support_{i}"
            # Zero is an ordinary sample in both temporary rasters. The
            # independent weight distinguishes valid zero radians from gaps.
            valid = f"{phase} >= -3.4e38 && {phase} <= 3.4e38"
            expressions.extend([
                (value, f"if {valid} then {phase} else 0.0", "rad"),
                (weight, f"if {valid} then 1.0 else 0.0", "1"),
            ])
            weighted_bands.append((phase, value, weight))
        _write_band_maths(gpt, source, radar, expressions)

        phase_params = dict(params, source_bands=[name for name, _, _ in expressions],
                            output_name="WeightedMappedPhase", output_complex=False,
                            img_resampling_method=phase_kernel)
        for key in ("save_dem", "save_lat_lon", "save_incidence_angle_from_ellipsoid",
                    "save_local_incidence_angle", "save_projected_local_incidence_angle",
                    "save_layover_shadow_mask"):
            phase_params[key] = False
        phase_gpt = create_gpt(radar, workdir)
        mapped = phase_gpt.terrain_correction(**phase_params)
        if mapped is None:
            raise RuntimeError(f"Weighted phase terrain correction failed: {phase_gpt.last_error_summary()}")
        mapped = Path(mapped)
        mapped_names = spectral_band_names(mapped)

        def mapped_band(name, names):
            # SNAP may append the product's polarization to a scalar band.
            matches = [band for band in names if band == name or re.fullmatch(
                rf"{re.escape(name)}_(HH|HV|VH|VV)", band, flags=re.IGNORECASE)]
            if len(matches) != 1:
                raise RuntimeError(f"Expected one mapped {name} band in {mapped}; found {matches}")
            return matches[0]

        normalized = []
        for phase, value, weight in weighted_bands:
            value, weight = mapped_band(value, mapped_names), mapped_band(weight, mapped_names)
            normalized.append((phase, value, weight))
        if phase_kernel == "BISINC_21_POINT_INTERPOLATION":
            # Sinc weights can be negative, so their sum is not a measure of
            # local coverage. Independently check the immediate footprint.
            weight_names = [weight for _, _, weight in weighted_bands]
            local_gpt = create_gpt(radar, workdir)
            local = local_gpt.terrain_correction(**dict(
                phase_params, source_bands=weight_names, output_name="LocalMappedSupport",
                img_resampling_method="BILINEAR_INTERPOLATION",
            ))
            if local is None:
                raise RuntimeError(f"Local phase support terrain correction failed: {local_gpt.last_error_summary()}")
            local = Path(local)
            local_names = spectral_band_names(local)
            local_bands = [mapped_band(weight, local_names) for weight in weight_names]
            # Give the local masks names distinct from the sinc weights.
            local_mask = workdir / "LocalPhaseMask.dim"
            _write_band_maths(gpt, local, local_mask,
                              [(f"local_support_{i}", band, "1") for i, band in enumerate(local_bands)])
            append_aligned_bands(mapped, local_mask, [f"local_support_{i}" for i in range(len(phases))])
        restored = workdir / "NormalizedMappedPhase.dim"
        expressions = []
        for i, (phase, value, weight) in enumerate(normalized):
            valid = f"{weight} > 0.5"
            if phase_kernel == "BISINC_21_POINT_INTERPOLATION":
                valid += f" && {weight} < 1.5 && local_support_{i} > 0.5"
            expressions.append((phase, f"if {valid} then {value} / {weight} else NaN", "abs_phase"))
        _write_band_maths(gpt, mapped, restored, expressions)

        regular_gpt = create_gpt(source, workdir)
        corrected = regular_gpt.terrain_correction(**dict(params, output_name=output_name, source_bands=regular))
        if corrected is None:
            raise RuntimeError(f"InSAR terrain correction failed: {regular_gpt.last_error_summary()}")
        corrected = Path(corrected)
        append_aligned_bands(corrected, restored, phases)
        corrected.with_suffix(".data").rename(final.with_suffix(".data"))
        corrected.rename(final)
    return final
