"""Regressions for the Space2 pool-run CRS and SNAPHU failures."""
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pyproj
import pytest
from shapely.geometry import box

from sarpyx.pipelines.double_product import s1_insar
from sarpyx.snapflow.snaphu import (
    MAX_SINGLE_TILE_PIXELS, SOLVER_TILE_OVERLAP, SOLVER_TILE_SIZE,
    solver_grid,
)
from sarpyx.utils.timeseries_grid import OfficialCellGrid


@pytest.fixture
def grid():
    return OfficialCellGrid.from_record({
        "grid_cell": "cell", "utm_crs": "EPSG:32633",
        "utm_footprint": box(500000, 0, 510680, 10680),
        "geotransform": [500000, 10, 0, 10680, 0, -10],
    })


@pytest.fixture
def snap_crs():
    # Actual SNAP Auto UTM definition from the failed run, adapted to zone 33.
    return pyproj.CRS.from_wkt(
        (Path(__file__).parent / "data/snap_auto_utm_zone33.wkt").read_text()
    )


def test_snap_auto_utm_is_accepted_without_changing_geometry(grid, snap_crs):
    assert snap_crs.to_epsg() == grid.epsg
    assert snap_crs != grid.crs  # Reproduces the previous false rejection.
    assert grid.matches_crs(snap_crs)
    assert grid.validate_raster(
        crs=snap_crs, shape=(1068, 1068), transform=grid.affine,
    )
    shifted = list(grid.affine)
    shifted[2] += 5
    with pytest.raises(ValueError, match="affine"):
        grid.validate_raster(crs=snap_crs, shape=(1068, 1068), transform=shifted)


def test_equivalence_does_not_accept_swapped_projected_axes(grid, snap_crs):
    definition = snap_crs.to_json_dict()
    definition["coordinate_system"]["axis"].reverse()
    swapped = pyproj.CRS.from_json_dict(definition)
    assert not grid.matches_crs(swapped)


@pytest.mark.parametrize("crs", [
    "EPSG:32634", "EPSG:32733", "EPSG:4326",
    "+proj=utm +zone=33 +datum=NAD27 +units=m",
    "+proj=utm +zone=33 +datum=WGS84 +units=ft",
])
def test_different_zone_hemisphere_datum_or_units_still_fail(grid, crs):
    with pytest.raises(ValueError, match="CRS"):
        grid.validate_raster(crs=crs, shape=(1068, 1068), transform=grid.affine)


@pytest.mark.parametrize("height,width", [(1934, 6306), (1902, 5427)])
def test_pool_aoi_unwrapping_keeps_bounded_subwindows(height, width):
    options = dict(
        single_tile=False, tile_size=SOLVER_TILE_SIZE,
        tile_overlap=SOLVER_TILE_OVERLAP,
    )
    assert MAX_SINGLE_TILE_PIXELS == 6_000_000
    assert solver_grid(
        height, width, max_single_tile_pixels=MAX_SINGLE_TILE_PIXELS, **options,
    ) != (1, 1)
    step = next(s for s in s1_insar.steps() if s.name == "SnaphuUnwrap")
    assert step.params["max_single_tile_pixels"] == MAX_SINGLE_TILE_PIXELS
    assert step.params["min_region_size"] == 1000
    custom = next(s for s in s1_insar.steps(snaphu_min_region_size=1500)
                  if s.name == "SnaphuUnwrap")
    assert custom.params["min_region_size"] == 1500


def test_large_windows_still_tile_with_bounded_memory():
    height, width = 12_000, 24_000
    rows, cols = solver_grid(
        height, width, single_tile=False, tile_size=SOLVER_TILE_SIZE,
        tile_overlap=SOLVER_TILE_OVERLAP,
        max_single_tile_pixels=MAX_SINGLE_TILE_PIXELS,
    )
    assert rows * cols > 1
    tile_height = (height + (rows - 1) * SOLVER_TILE_OVERLAP + rows - 1) // rows
    tile_width = (width + (cols - 1) * SOLVER_TILE_OVERLAP + cols - 1) // cols
    assert max(tile_height, tile_width) <= SOLVER_TILE_SIZE
    assert tile_height * tile_width <= MAX_SINGLE_TILE_PIXELS


@pytest.mark.parametrize("value", [0, -1, 1.5, True])
def test_invalid_assembly_region_size_is_rejected(value):
    with pytest.raises(ValueError, match="positive integer"):
        s1_insar.steps(snaphu_min_region_size=value)


@pytest.mark.parametrize("tiled", [False, True])
def test_unwrap_passes_native_assembly_control_without_changing_samples(
    tmp_path, monkeypatch, tiled,
):
    from sarpyx.snapflow import snaphu

    phase = "Phase_ifg_IW2_VV_01Jan2026_13Jan2026"
    corr = "coh_IW2_VV_01Jan2026_13Jan2026"
    source = tmp_path / "ifg.dim"
    source.write_text(
        "<Dimap_Document><Raster_Dimensions><NCOLS>12</NCOLS>"
        "<NROWS>8</NROWS></Raster_Dimensions></Dimap_Document>"
    )
    wrapped = np.linspace(-3, 3, 96, dtype="<f4").reshape(8, 12)
    coherence = np.full((8, 12), .8, dtype="<f4")
    monkeypatch.setattr(snaphu, "snaphu_executable", lambda: "/fake/snaphu")
    monkeypatch.setattr(snaphu, "spectral_band_names", lambda _: [phase, corr])

    def export(gpt, graph, folder, product):
        (folder / "snaphu.conf").write_text(
            "OUTFILE unwrapped.snaphu.img\nMINREGIONSIZE 1\n"
        )
        wrapped.tofile(folder / f"{phase}.snaphu.img")
        coherence.tofile(folder / f"{corr}.snaphu.img")
        (folder / "unwrapped.snaphu.hdr").write_text("ENVI\n")

    def solve(command, folder, timeout):
        config = dict(line.split() for line in
                      (folder / "snaphu.conf").read_text().splitlines() if line)
        assert int(config["MINREGIONSIZE"]) == (2 if tiled else 1)
        np.testing.assert_array_equal(
            np.fromfile(folder / f"{phase}.snaphu.img", dtype="<f4").reshape(8, 12),
            wrapped,
        )
        np.testing.assert_array_equal(
            np.fromfile(folder / f"{corr}.snaphu.img", dtype="<f4").reshape(8, 12),
            coherence,
        )
        wrapped.tofile(folder / config["OUTFILE"])

    monkeypatch.setattr(snaphu, "_run_graph", export)
    monkeypatch.setattr(snaphu, "_solve", solve)
    outputs = snaphu.unwrap(
        SimpleNamespace(parallelism=2, timeout=1), source, "TOPO", tmp_path,
        tile_size=6, tile_overlap=2, max_single_tile_pixels=0 if tiled else 96,
        min_region_size=2,
    )
    assert len(outputs) == 1


@pytest.mark.parametrize("fail", [False, True])
def test_solver_workspace_is_retained_only_for_diagnosis_on_failure(
    tmp_path, monkeypatch, fail,
):
    from sarpyx.snapflow import insar, snaphu

    ctx = insar.InSARContext(tmp_path / "master", tmp_path / "slave", tmp_path, "gpt")
    ctx.saved.update({"ifg": tmp_path / "ifg.dim", "topo": tmp_path / "topo.dim"})
    monkeypatch.setattr(insar, "_gpt", lambda *args: SimpleNamespace(outdir=tmp_path))
    workspaces = []

    def unwrap(gpt, source, mode, workdir, **kwargs):
        workspaces.append(workdir)
        (workdir / "export.img").write_bytes(b"synthetic solver input")
        if fail:
            raise RuntimeError("solver failed")
        return {mode: workdir / f"{mode}.hdr"}

    monkeypatch.setattr(snaphu, "unwrap", unwrap)
    monkeypatch.setattr(snaphu, "merge_unwrapped", lambda *args: tmp_path / "merged.dim")
    step = next(s for s in s1_insar.steps() if s.name == "SnaphuUnwrap")
    if fail:
        with pytest.raises(RuntimeError, match="solver failed"):
            insar.run_insar_step(ctx, step)
    else:
        insar.run_insar_step(ctx, step)
    assert workspaces
    assert all(path.exists() == fail for path in workspaces)
