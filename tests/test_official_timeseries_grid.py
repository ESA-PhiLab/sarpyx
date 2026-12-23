import json
import numpy as np
from pathlib import Path
import sqlite3

import pytest
from shapely import wkb
from shapely.geometry import box

from sarpyx.utils.timeseries_grid import (
    OfficialCellGrid,
    OfficialGridRegistry,
    GRID_ARTIFACT,
    GRID_DATASET,
    GRID_REVISION,
    GRID_SHA256,
    grid_from_plan_record,
)


FIXTURE = json.loads(
    (Path(__file__).parent / "data" / "major_tom_pixel10m_fixture.json")
    .read_text(encoding="utf-8")
)


def _record(**overrides):
    record = {
        "grid_cell": "946D_175L",
        "utm_crs": "EPSG:32701",
        "utm_footprint": box(480310, 562940, 490990, 573620),
        "geotransform": [480310, 10, 0, 573620, 0, -10],
    }
    record.update(overrides)
    return record


def test_official_record_preserves_affine_and_derives_1068_shape():
    grid = OfficialCellGrid.from_record(_record())
    assert grid.grid_cell == "946D_175L"
    assert grid.epsg == 32701
    assert (grid.height, grid.width) == (1068, 1068)
    assert grid.transform == (480310, 10, 0, 573620, 0, -10)
    assert grid.affine == (10, 0, 480310, 0, -10, 573620)
    assert grid.bounds == (480310, 562940, 490990, 573620)


def test_official_grid_rejects_half_pixel_footprint_offset():
    with pytest.raises(ValueError, match="disagrees with geotransform"):
        OfficialCellGrid.from_record(_record(
            utm_footprint=box(480315, 562940, 490995, 573620)
        ))


def test_raster_validation_checks_complete_affine_and_crs():
    grid = OfficialCellGrid.from_record(_record())
    assert grid.validate_raster(
        crs="EPSG:32701", shape=(1068, 1068),
        transform=(10, 0, 480310, 0, -10, 573620),
        cell_id="946D_175L",
    )
    with pytest.raises(ValueError, match="affine"):
        grid.validate_raster(
            crs="EPSG:32701", shape=(1068, 1068),
            transform=(10, 0, 480315, 0, -10, 573620),
        )


def test_frozen_grid_round_trip():
    grid = OfficialCellGrid.from_record(_record())
    restored = grid_from_plan_record(grid.to_plan_record())
    assert restored == grid


@pytest.mark.parametrize(
    "cell,epsg,hemisphere",
    [
        ("486U_639L", 32617, "north"),
        ("396U_1066L", 32611, "north"),
        ("398U_1064L", 32611, "north"),
        ("534U_89R", 32632, "north"),
        ("602D_445L", 32719, "south"),
        ("946D_175L", 32701, "south"),
    ],
)
def test_pinned_fixture_contains_real_cells_across_sites_zones_and_hemispheres(
    cell, epsg, hemisphere,
):
    assert FIXTURE["revision"] == "52668d1b9a6f8eeae3dc14fba13bd825de45ca6c"
    assert FIXTURE["sha256"] == (
        "38469aad684afd5fe94a2611625d7882545f670f7541b0f9130aa02afbeacb02"
    )
    grid = grid_from_plan_record(FIXTURE["records"][cell])
    assert grid.epsg == epsg
    assert grid.width == grid.height == 1068
    assert ("south" if grid.epsg >= 32701 else "north") == hemisphere


def test_registry_exact_lookup_and_corruption_detection(tmp_path):
    path = tmp_path / "registry.sqlite"
    db = sqlite3.connect(path)
    db.executescript("""
        CREATE TABLE metadata(key TEXT PRIMARY KEY, value TEXT NOT NULL);
        CREATE TABLE cells(
          grid_cell TEXT PRIMARY KEY, epsg INTEGER, width INTEGER, height INTEGER,
          transform TEXT, projected_wkb BLOB, geographic_wkb BLOB
        );
    """)
    db.executemany("INSERT INTO metadata VALUES(?,?)", [
        ("dataset", GRID_DATASET),
        ("revision", GRID_REVISION), ("artifact", GRID_ARTIFACT),
        ("sha256", GRID_SHA256),
        ("license", "CC-BY-SA-4.0"),
    ])
    record = FIXTURE["records"]["486U_639L"]
    grid = grid_from_plan_record(record)
    polygon = grid.geographic_footprint
    db.execute("INSERT INTO cells VALUES(?,?,?,?,?,?,?)", (
        grid.grid_cell, grid.epsg, grid.width, grid.height,
        json.dumps(grid.transform),
        wkb.dumps(grid.projected_footprint),
        wkb.dumps(polygon),
    ))
    db.commit()
    db.close()

    with OfficialGridRegistry(path) as registry:
        assert registry.lookup(["486U_639L"])["486U_639L"] == grid
        with pytest.raises(ValueError, match="not found"):
            registry.lookup(["does-not-exist"])

    db = sqlite3.connect(path)
    db.execute("UPDATE cells SET width=width+1")
    db.commit()
    db.close()
    with OfficialGridRegistry(path) as registry:
        with pytest.raises(ValueError, match="Corrupt"):
            registry.lookup(["486U_639L"])


def test_swath_selection_requires_the_complete_official_cell():
    from sarpyx.snapflow.tile_selection import fully_covered_official_cells

    grid = grid_from_plan_record(FIXTURE["records"]["486U_639L"])
    footprint = grid.geographic_footprint
    half = footprint.intersection(
        box(footprint.bounds[0], footprint.bounds[1],
            (footprint.bounds[0] + footprint.bounds[2]) / 2,
            footprint.bounds[3])
    )
    assert fully_covered_official_cells(half.wkt, [grid]) == set()
    assert fully_covered_official_cells(footprint.wkt, [grid]) == {
        "486U_639L"
    }


@pytest.mark.parametrize("value", [float("nan"), float("inf"), -float("inf")])
def test_raster_validation_rejects_nonfinite_affine(value):
    grid = OfficialCellGrid.from_record(_record())
    affine = list(grid.affine)
    affine[2] = value
    with pytest.raises(ValueError, match="affine"):
        grid.validate_raster(crs=grid.crs, shape=(1068, 1068), transform=affine)


def test_real_tiling_path_accepts_frozen_records_and_preserves_pixel_values(tmp_path):
    """No intercepted cutter: exercise mapping -> DIMAP window -> native Zarr."""
    import numpy as np
    import rasterio
    from rasterio.transform import Affine
    import zarr
    from xml.etree import ElementTree as ET
    from sarpyx.snapflow.tiling import _run_tiling

    grid = grid_from_plan_record(FIXTURE["records"]["486U_639L"])
    dim = tmp_path / "S1_TEST_TC.dim"
    data = dim.with_suffix(".data")
    data.mkdir()
    # One-pixel halo: output must be exactly the interior, not a rounded window.
    size = grid.width + 2
    source_transform = (
        grid.transform[0] - 10, 10, 0, grid.transform[3] + 10, 0, -10,
    )
    signal = np.arange(size * size, dtype=np.float32).reshape(size, size) + 1
    with rasterio.open(
        data / "Sigma0_VV.img", "w", driver="ENVI", width=size, height=size,
        count=1, dtype="float32", crs=grid.crs,
        transform=Affine.from_gdal(*source_transform),
    ) as dst:
        dst.write(signal, 1)
    root = ET.Element("Dimap_Document")
    dimensions = ET.SubElement(root, "Raster_Dimensions")
    ET.SubElement(dimensions, "NCOLS").text = str(size)
    ET.SubElement(dimensions, "NROWS").text = str(size)
    ET.SubElement(root, "IMAGE_TO_MODEL_TRANSFORM").text = (
        f"10,0,0,-10,{source_transform[0]},{source_transform[3]}"
    )
    crs = ET.SubElement(root, "Coordinate_Reference_System")
    ET.SubElement(crs, "WKT").text = grid.crs.to_wkt()
    interpretation = ET.SubElement(root, "Image_Interpretation")
    band = ET.SubElement(interpretation, "Spectral_Band_Info")
    ET.SubElement(band, "BAND_NAME").text = "Sigma0_VV"
    ET.ElementTree(root).write(dim)
    result = _run_tiling(
        grid.geographic_footprint.wkt, {grid.grid_cell: grid},
        Path("S1_TEST.SAFE"), dim, tmp_path / "tiles", "S1TOPS",
        None, None, None, output_name="S1_TEST",
    )
    assert not result["cut_failed"]
    assert result["actual_tiles"] == [grid.grid_cell]
    output = zarr.open_group(tmp_path / "tiles/S1_TEST" / f"{grid.grid_cell}.zarr", mode="r")
    np.testing.assert_array_equal(output["bands/Sigma0_VV"][:], signal[1:-1, 1:-1])
    assert result["official_cells"] == {grid.grid_cell: grid}


def test_finalizer_preserves_original_error_without_full_product_wkt(tmp_path, monkeypatch):
    from sarpyx.snapflow import tiling_runtime

    monkeypatch.setattr(tiling_runtime.config, "db_indexing", False)
    monkeypatch.setattr(tiling_runtime, "_write_h5_validation_report_pdf", lambda *a, **k: None)
    grid = grid_from_plan_record(FIXTURE["records"]["486U_639L"])
    original = RuntimeError("half-pixel native cut failed")
    result = {
        "name": "S1_TEST", "swath": "IW2",
        "swath_wkt": grid.geographic_footprint.wkt,
        "error": original,
        "tiling_result": {
            "grid_path": {grid.grid_cell: grid.to_plan_record()},
            "actual_tiles": [],
        },
        "validation_group": {"rows": [], "results": [], "tile_writer": "zarr"},
    }
    with pytest.raises(RuntimeError, match="half-pixel") as caught:
        tiling_runtime.finalize_tops_tiling(None, None, tmp_path, {}, [result])
    assert caught.value.__cause__ is original


def test_finalizer_rejects_zero_outputs(tmp_path):
    from sarpyx.snapflow.tiling_runtime import finalize_tops_tiling

    with pytest.raises(RuntimeError, match="zero tiles"):
        finalize_tops_tiling(None, None, tmp_path, {}, [])


def test_alignment_recipe_matches_measured_space2_snap_probe():
    from sarpyx.utils.timeseries_grid import snap_grid_alignment_params

    evidence = json.loads((
        Path(__file__).parent / "data/major_tom_snap_probe_20261222.json"
    ).read_text())
    assert evidence["convention"] in {"pixel-edge", "pixel-center"}
    assert evidence["snap_version"] and evidence["commands"]
    assert len({
        tuple(value % 10 for value in measurement["requested_origin"])
        for measurement in evidence["measured_transforms"]
    }) >= 2
    for measurement in evidence["measured_transforms"]:
        actual = measurement["transform_gdal"]
        envi = measurement["envi_transform_gdal"]
        assert np.allclose(actual, envi, rtol=0, atol=1e-7)
        assert actual[1] == 10 and actual[5] == -10
        assert actual[2] == actual[4] == 0
        shift = 0 if evidence["convention"] == "pixel-edge" else 5
        for got, requested in zip((actual[0], actual[3]),
                                  measurement["requested_origin"]):
            assert abs((got - requested - shift + 5) % 10 - 5) <= 1e-7
    grid = grid_from_plan_record(FIXTURE["records"]["486U_639L"])
    params = snap_grid_alignment_params([grid])
    assert params["standard_grid_origin_x"] == params["standard_grid_origin_y"] == 5
    corrected = next(item for item in evidence["measured_transforms"]
                     if item["requested_origin"] == [5, 5])
    assert corrected["transform_gdal"][0] % 10 == grid.transform[0] % 10
    assert corrected["transform_gdal"][3] % 10 == grid.transform[3] % 10
    assert corrected["transform_gdal"] == corrected["envi_transform_gdal"]


def test_existing_dataset_without_grid_authority_is_not_modified(tmp_path):
    from sarpyx.utils.timeseries_grid import merge_dataset_grid
    from test_timeseries_outputs import GRID_PROVENANCE

    store = tmp_path / "S1" / "acquisitions.zarr"
    store.mkdir(parents=True)
    marker = store / "existing"
    marker.write_bytes(b"old store")
    grid = grid_from_plan_record(FIXTURE["records"]["486U_639L"])
    with pytest.raises(ValueError, match="no official-grid.json"):
        merge_dataset_grid(tmp_path, GRID_PROVENANCE, {grid.grid_cell: grid})
    assert marker.read_bytes() == b"old store"
    assert not (tmp_path / "official-grid.json").exists()


def test_task_subset_does_not_require_unrelated_cells_in_same_modality(tmp_path):
    import pyarrow as pa
    import pyarrow.parquet as pq
    from datetime import datetime, timezone
    from sarpyx.utils.timeseries_membership import plan_products_from_source

    selected, unrelated = list(FIXTURE["records"])[:2]
    product = "S1A_IW_SLC__1SDV_20200101T000000"
    rows = [
        {"major_tom_id": cell, "modality_id": "S1_test", "modality": "S1",
         "acquisition_mode": "IW", "product_name": name,
         "datetime": datetime(2020, 1, 1, tzinfo=timezone.utc)}
        for cell, name in ((selected, product), (unrelated, "unrelated-product"))
    ]
    path = tmp_path / "database.parquet"
    pq.write_table(pa.Table.from_pylist(rows), path)
    pairs = tmp_path / "pairs.parquet"
    pq.write_table(pa.Table.from_pylist([], schema=pa.schema([
        ("series_id", pa.string()), ("major_tom_id", pa.string()),
        ("modality_id", pa.string()), ("modality", pa.string()),
        ("acquisition_mode", pa.string()), ("pair_name", pa.string()),
        ("master_product_name", pa.string()), ("slave_product_name", pa.string()),
        ("master_datetime", pa.timestamp("us", tz="UTC")),
        ("slave_datetime", pa.timestamp("us", tz="UTC")),
        ("relative_path", pa.string()),
    ])), pairs)
    plans = plan_products_from_source(
        path, pairs, [product],
        grid={selected: grid_from_plan_record(FIXTURE["records"][selected])},
        swaths=["IW2"],
    )
    assert len(plans) == 1
    assert plans[0]["cell_id"] == selected


def test_dateline_footprints_do_not_cover_unrelated_longitudes():
    from shapely.geometry import Polygon
    from sarpyx.utils.timeseries_grid import geographic_predicate

    scene = Polygon([(179.8, 1), (-179.8, 1), (-179.8, 0), (179.8, 0)])
    crossing_cell = Polygon([(179.9, .8), (-179.9, .8), (-179.9, .2), (179.9, .2)])
    assert geographic_predicate(scene, crossing_cell, "covers")
    assert geographic_predicate(scene, box(179.85, .3, 179.95, .7))
    assert geographic_predicate(scene, box(-179.95, .3, -179.85, .7))
    assert not geographic_predicate(scene, box(-1, .2, 1, .8))


def test_ridgecrest_fixture_cell_contains_the_retained_fault_location():
    from shapely.geometry import Point

    grid = grid_from_plan_record(FIXTURE["records"]["398U_1064L"])
    assert grid.geographic_footprint.covers(Point(
        -117.70835449340743, 35.804531983877055,
    ))


@pytest.mark.parametrize("field", ["dataset", "revision", "artifact", "sha256"])
def test_frozen_plan_rejects_conflicting_artifact_provenance(tmp_path, field):
    from sarpyx.utils.timeseries_grid import read_plan_grid
    from test_timeseries_variable_lengths import frozen_plan_payload, sequence

    payload = frozen_plan_payload(sequence(1))
    payload["grid_source"][field] = "incorrect"
    path = tmp_path / "plan.json"
    path.write_text(json.dumps(payload, default=str))
    with pytest.raises(ValueError, match="pin the official"):
        read_plan_grid(path)
