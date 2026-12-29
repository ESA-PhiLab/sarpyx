"""Publication failures must leave native inputs and shared datasets untouched."""
import json
from pathlib import Path
import xml.etree.ElementTree as ET

import numpy as np
import pytest

from sarpyx.utils.timeseries import normalized_fields
from sarpyx.utils.timeseries_integrity import verify_checksums, write_checksums
from sarpyx.utils.timeseries_membership import plan_sequence
from sarpyx.utils.timeseries_publication import PublicationOptions, publish
from sarpyx.utils.timeseries_publication import _validated_native_fields
from test_timeseries_outputs import GRID_PROVENANCE, REFERENCE, fixture_grid, native


def options(tmp_path, monkeypatch, cells=("123U_456R",)):
    documents = [("manifest.safe", ET.fromstring("<product><mission>S1A</mission></product>"))]
    monkeypatch.setattr(
        "sarpyx.utils.timeseries_publication.annotation_documents", lambda _: documents,
    )
    run = tmp_path / "run"
    grids = {cell: fixture_grid(cell) for cell in cells}
    plans = []
    for cell in cells:
        group = native(run / "tiles" / "IW1" / f"{cell}.zarr")
        group.attrs["tile"] = cell
        plans.append(plan_sequence(
            [{"product_name": REFERENCE, "time": "2020-01-01T00:00:00Z"}],
            series_id="test", modality_id="S1_test", cell_id=cell, swath="IW1",
        ))
    plan = tmp_path / "plan.json"
    plan.write_text(json.dumps({
        "schema_version": 3, "grid_source": GRID_PROVENANCE,
        "grids": {cell: grid.to_plan_record() for cell, grid in grids.items()},
        "plans": plans,
    }))
    return PublicationOptions(
        tiles=run / "tiles", run_dir=run, dataset=tmp_path / "dataset",
        kind="acquisition", product=(Path(REFERENCE),), sequence_plan=plan,
    )


def test_coverage_classes_are_preserved_not_folded_into_finite_support(tmp_path):
    group = native(tmp_path / "tile.zarr")
    values = np.array([[0, 1, 2, 1]] * 3, dtype=np.uint8)
    group["bands/worldsar_radar_support"][:] = values
    fields, _, _ = normalized_fields(group, "acquisition")
    data, dims, attrs = fields["geometry/radar_support"]
    np.testing.assert_array_equal(data[0], values)
    assert data.dtype == np.float32
    assert dims == ("time", "y", "x")
    assert attrs["flag_values"] == [0, 1, 2]
    assert fields["finite_support"][0].all()


@pytest.mark.parametrize("value", [-1, 3, np.nan, 1.5])
def test_invalid_coverage_classes_fail(tmp_path, value):
    group = native(tmp_path / "tile.zarr")
    del group["bands/worldsar_radar_support"]
    group["bands"].create_array(
        "worldsar_radar_support", data=np.full((3, 4), value, dtype=np.float32),
    )
    with pytest.raises(ValueError, match="coverage classes"):
        normalized_fields(group, "acquisition")


def test_later_bad_tile_does_not_create_shared_stores(tmp_path, monkeypatch):
    args = options(tmp_path, monkeypatch, ("123U_456R", "123U_457R"))
    import zarr

    tile = args.tiles / "IW1/123U_457R.zarr"
    group = zarr.open_group(tile, mode="a")
    group["bands"].create_array("unknown_science", data=np.ones((3, 4)))
    with pytest.raises(ValueError, match="Unclassified"):
        publish(args)
    assert not args.dataset.exists()
    assert len(list(args.tiles.rglob("*.zarr"))) == 2


def test_incomplete_chunks_rejected_before_store_creation(tmp_path, monkeypatch):
    args = options(tmp_path, monkeypatch)
    import zarr

    group = zarr.open_group(args.tiles / "IW1/123U_456R.zarr", mode="a")
    del group["bands/i_VV"]
    group["bands"].create_array("i_VV", shape=(3, 4), dtype="float32")
    with pytest.raises(ValueError, match="incomplete stored chunks"):
        publish(args)
    assert not args.dataset.exists()


def test_invalid_incremental_tile_preserves_checksums(tmp_path, monkeypatch):
    args = options(tmp_path, monkeypatch)
    publish(args)
    write_checksums(args.dataset)
    inventory = (args.dataset / "checksums.sha256").read_bytes()
    group = native(args.tiles / "IW1/123U_456R.zarr")
    group["bands"].create_array("unknown_science", data=np.ones((3, 4)))
    with pytest.raises(ValueError, match="Unclassified"):
        publish(args)
    assert (args.dataset / "checksums.sha256").read_bytes() == inventory
    assert verify_checksums(args.dataset) > 0


@pytest.mark.parametrize("mode", ["topo", "defo"])
def test_missing_pair_unwrap_is_rejected_by_native_preflight(tmp_path, mode):
    group = native(tmp_path / "pair.zarr", pair=True)
    other = "defo" if mode == "topo" else "topo"
    group["bands"].create_array(
        f"unwrapped_phase_{other}_VV", data=np.ones((3, 4), dtype=np.float32),
    )
    with pytest.raises(ValueError, match="unwrapped phase polarizations|missing required fields"):
        _validated_native_fields(group, fixture_grid(), "pair")


def test_nonfinite_pair_unwrap_is_rejected_by_native_preflight(tmp_path):
    group = native(tmp_path / "pair.zarr", pair=True)
    for mode in ("topo", "defo"):
        group["bands"].create_array(
            f"unwrapped_phase_{mode}_VV", data=np.full((3, 4), np.nan, dtype=np.float32),
            config={"write_empty_chunks": True},
        )
    with pytest.raises(ValueError, match="no valid samples"):
        _validated_native_fields(group, fixture_grid(), "pair")
