from pathlib import Path
import json
from types import SimpleNamespace

import pytest

from sarpyx.snapflow import preprocessing
from sarpyx.snapflow.runtime import PipelineStep


def test_timeseries_swath_coverage_requires_full_official_cell(monkeypatch):
    from sarpyx.utils.timeseries_grid import grid_from_plan_record

    def footprint(product, swath, **kwargs):
        if swath != "IW2":
            return None
        return grid.geographic_footprint.wkt

    monkeypatch.setattr(
        "sarpyx.utils.wkt_utils.sentinel1_swath_wkt_extractor_safe", footprint,
    )
    fixture = json.loads((Path(__file__).parent / "data" /
                          "major_tom_pixel10m_fixture.json").read_text())
    grid = grid_from_plan_record(fixture["records"]["486U_639L"])
    assert preprocessing._timeseries_swaths_intersecting_grid(
        "product.SAFE", ("IW1", "IW2", "IW3"), [grid],
    ) == {"IW2"}


def test_timeseries_swath_coverage_reports_no_usable_swaths(monkeypatch):
    monkeypatch.setattr(
        "sarpyx.utils.wkt_utils.sentinel1_swath_wkt_extractor_safe",
        lambda *args, **kwargs: None,
    )
    assert preprocessing._timeseries_swaths_intersecting_grid(
        "product.SAFE", ("IW1", "IW2", "IW3"), [],
    ) == set()


def _install_fake_tops_runtime(monkeypatch, tmp_path, swaths):
    executed = []
    monkeypatch.setattr(preprocessing.s1_tops, "DEFAULT_SWATH", None)
    monkeypatch.setattr(preprocessing.s1_tops, "DEFAULT_SWATHS", ("IW1", "IW2", "IW3"))
    monkeypatch.setattr(
        preprocessing.s1_tops, "steps",
        lambda **kwargs: [PipelineStep("TopsarSplit", {}, "split")],
    )
    monkeypatch.setattr(
        preprocessing, "_tiling_metadata",
        lambda *args, **kwargs: {"official_cells": args[-1]},
    )
    monkeypatch.setattr(preprocessing, "_create_isolated_preprocessing_root",
                        lambda output, name: Path(output))

    def make_context(product, output, *args, **kwargs):
        return SimpleNamespace(
            op=SimpleNamespace(prod_path=str(product)),
            metadata={}, saved={},
        )

    def run_step(ctx, step):
        executed.append(ctx.metadata["swath"])
        target = tmp_path / f"{ctx.metadata['swath']}-split.dim"
        target.touch()
        return target

    monkeypatch.setattr(preprocessing, "make_context", make_context)
    monkeypatch.setattr(preprocessing, "run_step", run_step)
    monkeypatch.setattr(preprocessing, "run_steps", lambda *args: None)
    return executed


def test_acquisition_orchestration_skips_uncovered_swaths_before_snap(monkeypatch, tmp_path):
    from shapely.geometry import box
    from sarpyx.utils.timeseries_grid import OfficialCellGrid
    executed = _install_fake_tops_runtime(monkeypatch, tmp_path, ("IW2",))
    monkeypatch.setattr(
        preprocessing, "_timeseries_swaths_intersecting_grid",
        lambda *args: {"IW2"},
    )
    preprocessing.run_sentinel_tops_pipeline(
        tmp_path / "input.SAFE", tmp_path / "out",
        cuts_outdir=tmp_path / "tiles",
        timeseries_output=True,
        official_cells=[OfficialCellGrid.from_record({
            "grid_cell": "cell", "utm_crs": "EPSG:32633",
            "utm_footprint": box(500000, 4599970, 500040, 4600000),
            "geotransform": [500000, 10, 0, 4600000, 0, -10],
        })],
    )
    assert executed == ["IW2"]


def test_acquisition_orchestration_no_usable_swath_fails_without_snap(monkeypatch, tmp_path):
    executed = _install_fake_tops_runtime(monkeypatch, tmp_path, ())
    monkeypatch.setattr(
        preprocessing, "_timeseries_swaths_intersecting_grid",
        lambda *args: set(),
    )
    with pytest.raises(RuntimeError, match="No Sentinel-1 swath intersects"):
        preprocessing.run_sentinel_tops_pipeline(
            tmp_path / "input.SAFE", tmp_path / "out",
            cuts_outdir=tmp_path / "tiles",
            timeseries_output=True,
            official_cells=[],
        )
    assert executed == []


def test_acquisition_without_plan_keeps_generic_all_swath_behavior(monkeypatch, tmp_path):
    executed = _install_fake_tops_runtime(monkeypatch, tmp_path, ("IW1", "IW2", "IW3"))
    monkeypatch.setattr(
        preprocessing, "_timeseries_swaths_intersecting_grid",
        lambda *args: pytest.fail("No-plan processing must not use plan coverage dispatch"),
    )
    preprocessing.run_sentinel_tops_pipeline(
        tmp_path / "input.SAFE", tmp_path / "out",
        cuts_outdir=tmp_path / "tiles",
        timeseries_output=True,
    )
    assert executed == ["IW1", "IW2", "IW3"]


def test_frozen_swath_bindings_do_not_process_or_cut_unassigned_cells(monkeypatch, tmp_path):
    executed = _install_fake_tops_runtime(monkeypatch, tmp_path, ("IW1", "IW2", "IW3"))
    monkeypatch.setattr(
        preprocessing, "_timeseries_swaths_intersecting_grid",
        lambda *args: pytest.fail("A frozen swath binding must not be rediscovered"),
    )
    cells = {"cell-a": object(), "cell-b": object()}
    seen = []
    monkeypatch.setattr(preprocessing, "run_steps",
                        lambda ctx, steps: seen.append(set(ctx.metadata["official_cells"])))
    preprocessing.run_sentinel_tops_pipeline(
        tmp_path / "input.SAFE", tmp_path / "out",
        cuts_outdir=tmp_path / "tiles", timeseries_output=True,
        official_cells=cells, official_cells_by_swath={"IW2": {"cell-b": cells["cell-b"]}},
    )
    assert executed == ["IW2"] and seen == [{"cell-b"}]


def test_pair_swath_coverage_requires_both_endpoints_and_requested_cell(monkeypatch):
    import json
    from pathlib import Path
    from sarpyx.utils.timeseries_grid import grid_from_plan_record

    def footprint(product, swath, **kwargs):
        return cell.geographic_footprint.wkt if not (
            product == "slave" and swath == "IW1"
        ) else None

    monkeypatch.setattr(
        "sarpyx.utils.wkt_utils.sentinel1_swath_wkt_extractor_safe", footprint,
    )
    fixture = json.loads((Path(__file__).parent / "data" /
                          "major_tom_pixel10m_fixture.json").read_text())
    cell = grid_from_plan_record(fixture["records"]["486U_639L"])
    assert preprocessing._timeseries_pair_swaths_intersecting_grid(
        "master", "slave", ("IW1", "IW2", "IW3"), [cell],
        required_cells=("target",),
    ) == set()
    assert preprocessing._timeseries_pair_swaths_intersecting_grid(
        "master", "slave", ("IW1", "IW2", "IW3"), [cell],
        required_cells=("486U_639L",),
    ) == {"IW2", "IW3"}


def test_acquisition_swath_is_forwarded_to_local_and_pbs_worker_paths():
    root = Path(__file__).resolve().parents[2]
    dispatch = (root / "scripts" / "worldsar_process_timeseries.sh").read_text()
    worker = (root / "scripts" / "worldsar_process_timeseries_pair.sh").read_text()
    assert 'ACQUISITION_SWATH="${ACQUISITION_SWATH:-$INSAR_SUBSWATH}"' in dispatch
    assert "ACQUISITION_PRODUCT ACQUISITION_SWATH" in dispatch
    assert 'pipeline_args+=(--param "sentinel_swath=$ACQUISITION_SWATH")' in worker
    assert 'item["swath"] for item in payload["plans"]' in worker
    assert "_timeseries_pair_swaths_intersecting_grid(" not in worker
    assert "No Sentinel-1 swath covers a common requested grid cell" in worker
