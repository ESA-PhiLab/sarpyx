"""Tiny, offline unittest fixtures. No GPT, PBS, downloads or real SAR inputs."""
from __future__ import annotations

import importlib.util
import sqlite3
import json
import os
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch
from types import SimpleNamespace
from datetime import datetime, timezone
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
import pyarrow as pa
import zarr

from sarpyx.utils.timeseries import (
    find_assets, load_observation, normalized_fields, pair_source_bands,
)
from sarpyx.utils.timeseries_metadata import (
    METADATA_SCHEMA, SOURCE_METADATA_SCHEMA, merge_source_metadata,
    metadata_rows, processed_documents,
    product_id,
)
from sarpyx.utils.timeseries_membership import (
    pair_graph, plan_products_from_source, plan_sequence, plan_source_sequences,
    update_dataset_index,
)
from sarpyx.utils.timeseries_integrity import (
    dataset_lock, verify_checksums, write_checksums,
)
from sarpyx.utils.timeseries_publication import (
    PublicationOptions, _set_track_coordinate, publish,
)
from sarpyx.utils.timeseries_grid import OfficialCellGrid
from sarpyx.utils.timeseries_shared import (
    allocate_sequence, allocate_terrain, create_shared_store, publish_slot,
    publish_terrain,
    consolidate_store, register_optional_array, write_optional_slot,
)
from sarpyx.snapflow.raster import _utm_bbox_to_pixel_region


def test_rejected_track_conflict_does_not_overwrite_existing_coordinate():
    coordinates = np.array([["ASCENDING_R123"]], dtype="U32")
    with unittest.TestCase().assertRaisesRegex(ValueError, "conflicts"):
        _set_track_coordinate(coordinates, 0, 0, "ASCENDING_R124")
    assert coordinates[0, 0] == "ASCENDING_R123"


def test_track_coordinate_is_set_only_when_empty():
    coordinates = np.array([[""]], dtype="U32")
    _set_track_coordinate(coordinates, 0, 0, "ASCENDING_R123")
    assert coordinates[0, 0] == "ASCENDING_R123"

REFERENCE = "S1A_IW_SLC__1SDV_20200101T000000_20200101T000025_000001"
SECONDARY = "S1A_IW_SLC__1SDV_20200113T000000_20200113T000025_000002"


def section_records(rows, section, role=None):
    """Reconstruct fixture records only; production Parquet stays flat."""
    records = {}
    for row in rows:
        if row["section"] != section or (role is not None and row["role"] != role):
            continue
        record = records.setdefault((row["role"], row["record_index"]), {
            "source": row.get("source"), "path": row.get("path"), "unit": row.get("unit")})
        value = row.get("numeric_value")
        if value is None:
            value = row["value"]
        field = row["field"]
        if field.startswith("coefficients["):
            record.setdefault("coefficients", []).append(value)
        else:
            record[field] = value
    return list(records.values())


def native(path, pair=False, offset=0):
    root = zarr.create_group(str(path), zarr_format=3)
    root.attrs.update({
        "tile": "123U_456R", "pass_direction": "ASC", "mission": "S1A",
        "source_metadata": {"REL_ORBIT": 123},
        "transform": [10., 0., 500000. + offset, 0., -10., 4600000.],
        "epsg": 32633, "polarizations": ["VV"],
        "acquisition_time": "2020-01-01T00:00:00Z",
        "subap_feature_bands": [] if pair else ["branch_feature_VV"],
    })
    bands = root.create_group("bands")
    values = {
        "i_VV": np.ones((3, 4), dtype=np.float32),
        "q_VV": np.full((3, 4), 2, dtype=np.float32),
        "branch_feature_VV": np.full((3, 4), .7, dtype=np.float32),
        "elevation": np.full((3, 4), 100, dtype=np.float32),
        "localIncidenceAngle": np.full((3, 4), 30, dtype=np.float32),
        "Intensity_VV": np.full((3, 4), 5, dtype=np.float32),
        "worldsar_radar_support": np.ones((3, 4), dtype=np.uint8),
    }
    if pair:
        values = {
            "i_ifg_VV_01Jan2020_13Jan2020": values["i_VV"],
            "q_ifg_VV_01Jan2020_13Jan2020": values["q_VV"],
            "coh_VV_01Jan2020_13Jan2020": np.full((3, 4), 0.6, dtype=np.float32),
            "Phase_ifg_VV_01Jan2020_13Jan2020": np.ones((3, 4), dtype=np.float32),
            # Even if a source operator propagates these, never publish them.
            "i_VV": values["i_VV"], "elevation": values["elevation"],
        }
    for name, value in values.items():
        bands.create_array(name, data=value, config={"write_empty_chunks": True})
    return root


def fixture_grid(cell="123U_456R", x0=500000.0, y0=4600000.0,
                 width=4, height=3):
    from shapely.geometry import box

    return OfficialCellGrid.from_record({
        "grid_cell": cell, "utm_crs": "EPSG:32633",
        "utm_footprint": box(x0, y0 - height * 10, x0 + width * 10, y0),
        "geotransform": [x0, 10, 0, y0, 0, -10],
    })


GRID_PROVENANCE = {
    "dataset": "Major-TOM/Spatial-Reference-Grid",
    "revision": "52668d1b9a6f8eeae3dc14fba13bd825de45ca6c",
    "artifact": "global/MT_grid_10km_global_pixel_10m.parquet",
    "sha256": "38469aad684afd5fe94a2611625d7882545f670f7541b0f9130aa02afbeacb02",
    "license": "CC-BY-SA-4.0",
}


def offline_snap_probe():
    """Synthetic unit measurement; never used as production evidence."""
    measurements = [
        {"requested_origin": [origin, origin],
         "transform_gdal": [500000 + origin - 5, 10, 0, 4600000 - origin + 5, 0, -10],
         "envi_transform_gdal": [500000 + origin - 5, 10, 0, 4600000 - origin + 5, 0, -10]}
        for origin in (0, 5)
    ]
    return {
        "convention": "pixel-center", "snap_version": "offline-test-fixture",
        "commands": ["synthetic unit test only"],
        "measured_transforms": measurements,
    }


def write_fixture_registry(path, *grids):
    from shapely import wkb

    connection = sqlite3.connect(path)
    connection.executescript("""
        CREATE TABLE metadata(key TEXT PRIMARY KEY, value TEXT NOT NULL);
        CREATE TABLE cells(
          grid_cell TEXT PRIMARY KEY, epsg INTEGER NOT NULL,
          width INTEGER NOT NULL, height INTEGER NOT NULL,
          transform TEXT NOT NULL, projected_wkb BLOB NOT NULL,
          geographic_wkb BLOB
        );
    """)
    connection.executemany("INSERT INTO metadata VALUES(?,?)", [
        ("dataset", GRID_PROVENANCE["dataset"]),
        ("revision", GRID_PROVENANCE["revision"]),
        ("artifact", GRID_PROVENANCE["artifact"]),
        ("sha256", GRID_PROVENANCE["sha256"]),
        ("license", "CC-BY-SA-4.0"),
    ])
    for grid in grids:
        connection.execute("INSERT INTO cells VALUES(?,?,?,?,?,?,?)", (
            grid.grid_cell, grid.epsg, grid.width, grid.height,
            json.dumps(grid.transform), wkb.dumps(grid.projected_footprint),
            None,
        ))
    connection.commit()
    connection.close()


def snap_topo_names(swath="IW1", dates="19Jan2025_12Feb2025"):
    """Declared band layout observed in the five failed HPC TOPO products."""
    return {
        name for pol in ("VH", "VV") for name in (
            f"i_ifg_{pol}_{dates}", f"q_ifg_{pol}_{dates}",
            f"Phase_ifg_srd_{pol}_{dates}", f"coh_{swath}_{pol}_{dates}",
            f"Intensity_ifg_{pol}_{dates}_ifg_srd_{pol}_{dates}",
        )
    }


class TimeseriesTests(unittest.TestCase):
    def test_exact_pixel_cut_rejects_fractional_shift_and_rotation(self):
        transform = (500000., 10., 0., 4600000., 0., -10.)
        self.assertEqual(
            _utm_bbox_to_pixel_region((500010., 4599980., 500040., 4600000.), transform),
            "1,0,3,2",
        )
        with self.assertRaisesRegex(ValueError, "integer source pixel"):
            _utm_bbox_to_pixel_region((500011., 4599980., 500041., 4600000.), transform)
        with self.assertRaisesRegex(ValueError, "north-up"):
            _utm_bbox_to_pixel_region((500010., 4599980., 500040., 4600000.),
                                      (500000., 10., 1., 4600000., 0., -10.))

    def test_v4_shared_store_fixed_dimensions_chunks_and_v3_codec(self):
        root = create_shared_store(self.root / "shared-acquisitions.zarr",
                                   "acquisitions", 3, 4)
        self.assertEqual(root.attrs["height"], 3)
        self.assertEqual(root.attrs["resolution_m"], 10.0)
        self.assertEqual(root["gslc"].shape, (0, 0, 4, 3, 4))
        self.assertEqual(root["gslc"].metadata.dimension_names,
                         ("sequence", "step", "pol", "y", "x"))
        self.assertEqual(tuple(root["gslc"].metadata.chunks), (1, 1, 1, 3, 4))
        self.assertEqual(root["pol"][:].tolist(), ["HH", "HV", "VH", "VV"])
        np.testing.assert_array_equal(root["x"][:], [5., 15., 25., 35.])
        np.testing.assert_array_equal(root["y"][:], [-5., -15., -25.])

        pairs = create_shared_store(self.root / "shared-pairs.zarr", "pairs", 3, 4)
        self.assertEqual(pairs["interferogram"].shape, (0, 0, 4, 3, 4))
        self.assertEqual(pairs["reference_step"].shape, (0, 0))
        self.assertEqual(pairs["secondary_step"].shape, (0, 0))
        self.assertIn("gslc", list(consolidate_store(
            self.root / "shared-acquisitions.zarr").array_keys()))
        production_shape = create_shared_store(
            self.root / "official-shape.zarr", "acquisitions", 1068, 1068)
        self.assertEqual(production_shape["gslc"].metadata.shards,
                         (1, 4, 1, 1024, 1024))
        self.assertEqual(production_shape["gslc"].metadata.codecs[0].codecs[-1].level, 3)

        terrain = create_shared_store(self.root / "shared-terrain.zarr", "terrain", 3, 4)
        self.assertEqual(terrain["elevation"].shape, (0, 3, 4))
        self.assertNotIn("pol", terrain)

    def test_shared_sequence_allocation_and_pending_slot_publication(self):
        acq = create_shared_store(self.root / "shared-acq.zarr", "acquisitions", 3, 4)
        pair = create_shared_store(self.root / "shared-pair.zarr", "pairs", 3, 4)
        register_optional_array(acq, "features/subaperture/late_feature",
                                dtype="float32", attributes={"unit": "1"})
        products = [
            {"product_name": f"S1A_IW_SLC__1SDV_202001{i:02d}T000000_202001{i:02d}T000025_{i:06d}",
             "time": f"2020-01-{i:02d}T00:00:00Z"}
            for i in range(1, 13)
        ]
        plan = plan_sequence(products, series_id="631", modality_id="S1_631",
                             cell_id="123U_456R", swath="IW1")
        transform = (10., 0., 500000., 0., -10., 4600000.)
        row = allocate_sequence(acq, pair, plan, epsg=32633, transform=transform)
        self.assertEqual(row, 0)
        self.assertEqual(acq["product_name"][row, 5], products[5]["product_name"])
        self.assertEqual(pair["reference_product"][row, 0], products[0]["product_name"])
        self.assertEqual(pair["secondary_product"][row, 0], products[1]["product_name"])
        self.assertEqual(pair["reference_product"][row, 20], products[10]["product_name"])
        self.assertEqual(pair["secondary_product"][row, 20], products[11]["product_name"])
        self.assertFalse(bool(acq["observation_present"][row, 0]))
        data = np.full((3, 4), 1 + 2j, dtype=np.complex64)
        support = np.ones((3, 4), dtype=bool)
        self.assertTrue(publish_slot(
            acq, row=row, slot=5, kind="acquisition",
            polarization_data={"gslc": {3: data}, "finite_support": {3: support}},
            required_arrays={"gslc", "finite_support"},
            identity=products[5]["product_name"],
        ))
        self.assertTrue(bool(acq["observation_present"][row, 5]))
        self.assertFalse(bool(acq["observation_present"][row, 4]))
        self.assertTrue(bool(acq["pol_present"][row, 5, 3]))
        self.assertFalse(bool(acq["pol_present"][row, 5, 2]))
        self.assertFalse(publish_slot(
            acq, row=row, slot=5, kind="acquisition",
            polarization_data={"gslc": {3: data}, "finite_support": {3: support}},
            required_arrays={"gslc", "finite_support"},
            identity=products[5]["product_name"],
        ))
        self.assertEqual(allocate_sequence(
            acq, pair, plan, epsg=32633, transform=transform), row)
        late = np.full((3, 4), np.nan, dtype=np.float32)
        write_optional_slot(acq, "features/subaperture/late_feature",
                            row=row, slot=5, data=late)
        self.assertTrue(bool(acq["availability/features/subaperture/late_feature"][row, 5]))
        self.assertFalse(bool(acq["availability/features/subaperture/late_feature"][row, 4]))
        self.assertTrue(np.all(np.isnan(acq["features/subaperture/late_feature"][row, 5])))

    def test_shuffled_slot_arrivals_keep_frozen_product_order(self):
        acq = create_shared_store(self.root / "ordered-acq.zarr", "acquisitions", 3, 4)
        pairs = create_shared_store(self.root / "ordered-pairs.zarr", "pairs", 3, 4)
        products = [
            {"product_name": f"S1A_IW_SLC__1SDV_202001{i:02d}T000000_202001{i:02d}T000025_{i:06d}",
             "time": f"2020-01-{i:02d}T00:00:00Z"}
            for i in range(1, 13)]
        plan = plan_sequence(
            products, series_id="631", modality_id="S1_631",
            cell_id="123U_456R", swath="IW1")
        row = allocate_sequence(
            acq, pairs, plan, epsg=32633,
            transform=(10., 0., 500000., 0., -10., 4600000.))
        for step in (8, 1, 5):
            signal = np.full((3, 4), step + 1j, dtype=np.complex64)
            support = np.ones((3, 4), dtype=bool)
            publish_slot(
                acq, row=row, slot=step, kind="acquisition",
                polarization_data={"gslc": {3: signal}, "finite_support": {3: support}},
                required_arrays={"gslc", "finite_support"},
                identity=products[step]["product_name"])
        self.assertEqual(acq["product_name"][row, :].tolist(),
                         [item["product_name"] for item in products])
        for step in (8, 1, 5):
            self.assertTrue(acq["observation_present"][row, step])
            self.assertEqual(acq["gslc"][row, step, 3, 0, 0],
                             complex(step, 1))

    def test_existing_shared_stores_reject_actual_grid_settings_mismatch(self):
        from sarpyx.utils.timeseries_publication import _open_or_create

        dataset = self.root / "grid-settings"
        _open_or_create(dataset, 3, 4, 10.0)
        update_dataset_index(dataset, "acquisition", [])
        update_dataset_index(dataset, "pair", [])
        with self.assertRaisesRegex(ValueError, "grid settings"):
            _open_or_create(dataset, 3, 4, 20.0)
        with self.assertRaisesRegex(ValueError, "grid settings"):
            _open_or_create(dataset, 4, 4, 10.0)

    def test_shared_terrain_rows_are_keyed_and_keep_first_values(self):
        terrain = create_shared_store(self.root / "terrain-rows.zarr", "terrain", 3, 4)
        row = allocate_terrain(
            terrain, cell_id="123U_456R", track="ASCENDING_R123",
            swath="IW1", source_acquisition_id="S1A_product", epsg=32633,
            transform=(10., 0., 500000., 0., -10., 4600000.),
        )
        values = np.full((3, 4), 100, dtype=np.float32)
        support = np.zeros((3, 4), dtype=bool)
        support[:, :2] = True
        self.assertTrue(publish_terrain(terrain, sample_index=row,
                                        elevation=values, valid=support))
        repeat = allocate_terrain(
            terrain, cell_id="123U_456R", track="ASCENDING_R123",
            swath="IW1", source_acquisition_id="later_product", epsg=32633,
            transform=(10., 0., 500000., 0., -10., 4600000.),
        )
        self.assertEqual(repeat, row)
        self.assertFalse(publish_terrain(
            terrain, sample_index=row, elevation=values + 5, valid=support))
        np.testing.assert_array_equal(terrain["elevation"][row], values)
        with self.assertRaisesRegex(ValueError, "lacks required valid"):
            publish_terrain(terrain, sample_index=row, elevation=values,
                            valid=np.ones_like(support))


    def test_selector_reader_opens_shared_store_and_filters_metadata(self):
        root = self.root / "reader-v4"
        s1 = root / "S1"
        grid = fixture_grid()
        from sarpyx.utils.timeseries_grid import merge_dataset_grid
        merge_dataset_grid(root, GRID_PROVENANCE, {grid.grid_cell: grid})
        s1.mkdir(parents=True)
        acq = create_shared_store(s1 / "acquisitions.zarr", "acquisitions", 3, 4,
                                  )
        pair = create_shared_store(s1 / "pairs.zarr", "pairs", 3, 4,
                                   )
        products = [
            {"product_name": f"S1A_IW_SLC__1SDV_202001{i:02d}T000000_202001{i:02d}T000025_{i:06d}",
             "time": f"2020-01-{i:02d}T00:00:00Z"}
            for i in range(1, 13)
        ]
        plan = plan_sequence(products, series_id="631", modality_id="S1_631",
                             cell_id="123U_456R", swath="IW1")
        allocate_sequence(acq, pair, plan, epsg=32633,
                           transform=(10., 0., 500000., 0., -10., 4600000.))
        value = np.ones((3, 4), dtype=np.complex64)
        support = np.ones((3, 4), dtype=bool)
        publish_slot(
            acq, row=0, slot=2, kind="acquisition",
            polarization_data={"gslc": {3: value}, "finite_support": {3: support}},
            required_arrays={"gslc", "finite_support"},
            identity=products[2]["product_name"],
        )
        pq.write_table(pa.Table.from_pylist([{
            "role": "acquisition", "observation_id": products[2]["product_name"],
            "sequence_index": 0,
            "step_index": 2, "cell_id": "123U_456R", "swath": "IW1",
            "section": "processing", "record_index": 0, "field": "processing_summary_json",
            "value": "a",
        }], schema=METADATA_SCHEMA), s1 / "acquisition_metadata.parquet")
        consolidate_store(s1 / "acquisitions.zarr")
        record = {"uri": "S1/acquisitions.zarr", "kind": "acquisition",
                  "sequence_index": 0, "step_index": 2, "cell_id": "123U_456R",
                  "swath": "IW1", "series_id": "631", "modality_id": "S1_631",
                  "observation_id": products[2]["product_name"]}
        loaded = load_observation(root, record)
        self.assertEqual(loaded["sequence_index"], 0)
        self.assertEqual(loaded["step_index"], 2)
        self.assertEqual(loaded["metadata"]["value"].to_pylist(), ["a"])
        self.assertEqual(loaded["data"]["gslc"][0, 2, 3, 0, 0], 1 + 0j)
        with self.assertRaisesRegex(ValueError, "cell identity"):
            load_observation(root, {**record, "cell_id": "wrong-cell"})
        with self.assertRaisesRegex(ValueError, "selector"):
            load_observation(root, {**record, "step_index": 12})
        with self.assertRaisesRegex(ValueError, "unsafe path"):
            load_observation(root, {**record, "uri": "../outside.zarr"})

    def test_v4_shared_publisher_end_to_end_and_incremental_pending_slots(self):
        run = self.root / "native-v4-run"
        source = run / "tiles" / "IW1" / "123U_456R.zarr"
        native(source)
        products = [
            {"product_name": f"S1A_IW_SLC__1SDV_202001{i:02d}T000000_202001{i:02d}T000025_{i:06d}",
             "time": f"2020-01-{i:02d}T00:00:00Z"}
            for i in range(1, 13)
        ]
        plan = plan_sequence(products, series_id="631", modality_id="S1_631",
                             cell_id="123U_456R", swath="IW1")
        grid = fixture_grid()
        plan_path = self.root / "native-v4-plan.json"
        plan_path.write_text(json.dumps({
            "schema_version": 3, "grid_source": GRID_PROVENANCE,
            "grids": {grid.grid_cell: grid.to_plan_record()}, "plans": [plan],
        }))
        document = [("manifest.safe", ET.fromstring("<product><mission>S1A</mission></product>"))]
        with patch("sarpyx.utils.timeseries_publication.annotation_documents",
                   return_value=document):
            manifest = publish(PublicationOptions(
                tiles=run / "tiles", run_dir=run, dataset=self.root / "v4-dataset",
                kind="acquisition", product=(Path(products[0]["product_name"]),),
                sequence_plan=plan_path,
            ))
        asset = manifest["assets"][0]
        self.assertEqual(asset["uri"], "S1/acquisitions.zarr")
        self.assertEqual(asset["sequence_index"], 0)
        self.assertEqual(asset["step_index"], 0)
        found = find_assets(self.root / "v4-dataset", "123U_456R",
                            kind="acquisition", swath="IW1", series_id="631")
        self.assertEqual(len(found), 1)
        loaded = load_observation(self.root / "v4-dataset", found[0])
        self.assertEqual(loaded["data"]["gslc"][0, 0, 3, 0, 0], 1 + 2j)
        np.testing.assert_array_equal(
            loaded["data"]["geometry/radar_support"][0, 0], np.ones((3, 4)),
        )
        self.assertTrue(loaded["data"]["availability/geometry/radar_support"][0, 0])
        self.assertFalse(loaded["data"]["availability/geometry/radar_support"][0, 1])
        self.assertTrue(np.isnan(loaded["data"]["geometry/radar_support"][0, 1]).all())
        self.assertFalse(bool(loaded["data"]["observation_present"][0, 1]))
        dataset = self.root / "v4-dataset"
        self.assertFalse((dataset / "checksums.sha256").exists())
        with dataset_lock(dataset):
            write_checksums(dataset)
        self.assertTrue(verify_checksums(dataset) > 0)

    def test_v4_publication_cli_path_plans_and_publishes_batch(self):
        run = self.root / "v4-run"
        tiles = run / "tiles"
        cells = ("123U_456R", "123U_457R")
        swaths = ("IW1", "IW2")
        products = [
            f"S1A_IW_SLC__1SDV_202001{i:02d}T000000_202001{i:02d}T000025_{i:06d}"
            for i in range(1, 13)
        ]
        source_rows = [{
            "major_tom_id": cell, "modality_id": "S1_631",
            "modality": "S1", "acquisition_mode": "IW",
            "product_name": f"{name}.SAFE",
            "datetime": datetime(2020, 1, index, tzinfo=timezone.utc),
        } for cell in cells for index, name in enumerate(products, 1)]
        pq.write_table(pa.Table.from_pylist(source_rows), self.database)
        pair_schema = pa.schema([
            ("series_id", pa.string()), ("major_tom_id", pa.string()),
            ("modality_id", pa.string()), ("modality", pa.string()),
            ("acquisition_mode", pa.string()), ("pair_name", pa.string()),
            ("master_product_name", pa.string()), ("slave_product_name", pa.string()),
            ("master_datetime", pa.timestamp("us", tz="UTC")),
            ("slave_datetime", pa.timestamp("us", tz="UTC")),
            ("relative_path", pa.string()),
        ])
        pq.write_table(pa.Table.from_pylist([], schema=pair_schema), self.pairs)
        plan_products = [
            {"product_name": name,
             "time": datetime(2020, 1, index, tzinfo=timezone.utc)}
            for index, name in enumerate(products, 1)]
        grids = {
            cell: fixture_grid(cell, x0=500000. + 100 * offset)
            for offset, cell in enumerate(cells)
        }
        plans = [
            plan_sequence(plan_products, series_id="631", modality_id="S1_631",
                          cell_id=cell, swath=swath)
            for cell in cells for swath in swaths]
        plan_path = self.root / "sequence-plan.json"
        plan_path.write_text(json.dumps({
            "schema_version": 3, "grid_source": GRID_PROVENANCE,
            "grids": {cell: grid.to_plan_record() for cell, grid in grids.items()},
            "plans": plans,
        }, default=lambda value: value.isoformat()))
        for offset, cell in enumerate(cells):
            x0 = 500000. + 100 * offset
            for swath in swaths:
                tile = tiles / swath / f"{cell}.zarr"
                group = native(tile)
                group.attrs["tile"] = cell
                group.attrs["transform"] = [10., 0., x0, 0., -10., 4600000.]
        document = [("manifest.safe", ET.fromstring("<product><mission>S1A</mission></product>"))]
        options = PublicationOptions(
            tiles=tiles, run_dir=run, dataset=self.root / "cli-v4-dataset",
            kind="acquisition", product=(Path(products[0] + ".SAFE"),),
            sequence_plan=plan_path,
        )
        with (patch("sarpyx.utils.timeseries_publication.annotation_documents",
                    return_value=document),
              patch("sarpyx.utils.timeseries_publication.update_dataset_index",
                    wraps=__import__("sarpyx.utils.timeseries_publication",
                                     fromlist=["update_dataset_index"]).update_dataset_index) as index_merge,
              patch("sarpyx.utils.timeseries_publication._merge_flat_table",
                    wraps=__import__("sarpyx.utils.timeseries_publication",
                                     fromlist=["_merge_flat_table"])._merge_flat_table) as metadata_merge,
              patch("sarpyx.utils.timeseries_publication.consolidate_store",
                    wraps=__import__("sarpyx.utils.timeseries_publication",
                                     fromlist=["consolidate_store"]).consolidate_store) as consolidate,
              patch("sarpyx.utils.timeseries_publication.normalized_fields",
                    wraps=__import__("sarpyx.utils.timeseries_publication",
                                     fromlist=["normalized_fields"]).normalized_fields) as normalize,
              patch("sarpyx.utils.timeseries_publication.processed_documents",
                    wraps=__import__("sarpyx.utils.timeseries_publication",
                                     fromlist=["processed_documents"]).processed_documents) as processed_load):
            manifest = publish(options)
        self.assertEqual(manifest["kind"], "acquisition")
        self.assertEqual(len(manifest["assets"]), 4)
        self.assertEqual(index_merge.call_count, 2)
        self.assertEqual(metadata_merge.call_count, 3)
        self.assertEqual(consolidate.call_count, 3)
        self.assertEqual(normalize.call_count, 8)
        self.assertEqual(processed_load.call_count, 1)
        self.assertFalse((self.root / "cli-v4-dataset" / "checksums.sha256").exists())
        self.assertTrue((self.root / "cli-v4-dataset" / "S1" /
                         "source_metadata.parquet").exists())
        source_rows = pq.read_table(
            self.root / "cli-v4-dataset" / "S1" / "source_metadata.parquet"
        ).to_pylist()
        self.assertEqual({row["product_name"] for row in source_rows}, {products[0]})
        for cell in cells:
            assets = find_assets(
                self.root / "cli-v4-dataset", cell,
                kind="acquisition", series_id="631")
            self.assertEqual(len(assets), 2)
            plot_spec = importlib.util.spec_from_file_location(
                "plot_worldsar_timeseries_cell",
                Path(__file__).parents[2] / "scripts" / "plot_worldsar_timeseries_cell.py")
            plot_module = importlib.util.module_from_spec(plot_spec)
            plot_spec.loader.exec_module(plot_module)
            observation = load_observation(self.root / "cli-v4-dataset", assets[0])
            power = plot_module.acquisition_power(observation, "VV")
            np.testing.assert_array_equal(power, np.full((3, 4), 5.0))
            if cell == cells[0]:
                product_file = self.root / "plot-products.txt"
                product_file.write_text(products[0] + "\n")
                output = self.root / "plots" / "acquisition.png"
                plot_module.render(SimpleNamespace(
                    dataset=self.root / "cli-v4-dataset", products=product_file,
                    acquisition_index=1, cell=cell, swath="IW1",
                    series_id="631", pol="VV", db_range=(-25, 5),
                    output=output, pair_only=False, indices=(1, 2),
                    coherence_threshold=.3, change_range=6,
                    require_unwrapped=False, reference_km=None,
                ))
                self.assertTrue(output.is_file())
                self.assertTrue(output.with_suffix(".json").is_file())
        dataset = self.root / "cli-v4-dataset"
        with dataset_lock(dataset):
            write_checksums(dataset)
        verify_checksums(dataset)

    def test_official_grid_preserves_origin_and_validates_complete_affine(self):
        grid = fixture_grid(x0=500003.0, y0=4600007.0)
        self.assertEqual(grid.transform, (500003., 10., 0., 4600007., 0., -10.))
        self.assertEqual(grid.bounds, (500003., 4599977., 500043., 4600007.))
        self.assertEqual(grid.affine, (10., 0., 500003., 0., -10., 4600007.))
        self.assertTrue(grid.validate_raster(
            cell_id="123U_456R", crs=32633, shape=(3, 4),
            transform=grid.affine,
        ))
        with self.assertRaisesRegex(ValueError, "transform"):
            grid.validate_raster(cell_id="123U_456R", crs=32633, shape=(3, 4),
                                 transform=(10., 0., 500004., 0., -10., 4600007.))

    def test_fixed_sequence_plan_and_unique_pair_graph(self):
        products = [
            {"product_name": f"S1A_IW_SLC__1SDV_202001{i:02d}T000000_202001{i:02d}T000025_{i:06d}",
             "time": f"2020-01-{i:02d}T00:00:00Z"}
            for i in range(1, 13)
        ]
        plan = plan_sequence(
            products, series_id="631", modality_id="S1_631",
            cell_id="123U_456R", swath="IW1",
        )
        self.assertEqual(len(plan["products"]), 12)
        self.assertEqual([row["step_index"] for row in plan["products"]], list(range(12)))
        graph = pair_graph(12)
        self.assertEqual(len(graph), 21)
        self.assertEqual(
            [(row["reference_step"], row["secondary_step"]) for row in graph],
            sorted((row["reference_step"], row["secondary_step"]) for row in graph),
        )
        shared = [(row["reference_step"], row["secondary_step"]) for row in graph]
        self.assertEqual(shared.count((0, 1)), 1)
        self.assertEqual(plan["products"], plan_sequence(
            products, series_id="631", modality_id="S1_631",
            cell_id="123U_456R", swath="IW1",
        )["products"])

    def test_source_sequence_planning_reads_full_memberships_and_sorts_deterministically(self):
        source = self.root / "source-plan.parquet"
        rows = [{
            "major_tom_id": "123U_456R",
            "modality_id": "S1_631",
            "modality": "S1",
            "product_name": f"S1A_IW_SLC__1SDV_202001{i:02d}T000000_202001{i:02d}T000025_{i:06d}.SAFE",
            "datetime": datetime(2020, 1, i, tzinfo=timezone.utc),
            "acquisition_mode": "IW",
        } for i in reversed(range(1, 13))]
        pq.write_table(pa.Table.from_pylist(rows), source)
        products = [
            product_id(row["product_name"])
            for row in sorted(rows, key=lambda row: row["datetime"])
        ]
        pairs = self.root / "source-pairs.parquet"
        pair_schema = pa.schema([
            ("series_id", pa.string()), ("major_tom_id", pa.string()),
            ("modality_id", pa.string()), ("modality", pa.string()),
            ("acquisition_mode", pa.string()), ("pair_name", pa.string()),
            ("master_product_name", pa.string()), ("slave_product_name", pa.string()),
            ("master_datetime", pa.timestamp("us", tz="UTC")),
            ("slave_datetime", pa.timestamp("us", tz="UTC")),
            ("relative_path", pa.string()),
        ])
        pq.write_table(pa.Table.from_pylist([{
            "series_id": "631", "major_tom_id": "123U_456R",
            "modality_id": "S1_631", "modality": "S1",
            "acquisition_mode": "IW", "pair_name": "explicit-first-edge",
            "master_product_name": f"{products[0]}.SAFE",
            "slave_product_name": f"{products[1]}.SAFE",
            "master_datetime": datetime(2020, 1, 1, tzinfo=timezone.utc),
            "slave_datetime": datetime(2020, 1, 2, tzinfo=timezone.utc),
            "relative_path": "explicit/pair/path",
        }], schema=pair_schema), pairs)
        grid = {"123U_456R": fixture_grid()}
        plans = plan_source_sequences(source, pairs, modality_id="S1_631",
                                       grid=grid, swaths=["IW2"])
        self.assertEqual(len(plans), 1)
        self.assertEqual(plans[0]["swath"], "IW2")
        self.assertEqual(plans[0]["edges"][0]["pair_name"], "explicit-first-edge")
        self.assertEqual(plans[0]["edges"][0]["source_relative_path"], "explicit/pair/path")
        self.assertEqual(
            [row["product_name"] for row in plans[0]["products"]],
            [product_id(row["product_name"]) for row in sorted(
                rows, key=lambda row: (row["datetime"], product_id(row["product_name"])))],
        )
        task_plans = plan_products_from_source(
            source, pairs, [row["product_name"] for row in rows],
            grid=grid, swaths=["IW2"],
        )
        self.assertEqual(task_plans, plans)
        from sarpyx.cli.timeseries import run_planning
        output = self.root / "plans.json"
        registry = self.root / "registry.sqlite"
        write_fixture_registry(registry, fixture_grid())
        result = run_planning(SimpleNamespace(
            database=source, modality_id="S1_631",
            pairs=pairs, grid_registry=registry,
            swath=["IW2"], output=output,
        ))
        self.assertEqual(result, 0)
        planned = json.loads(output.read_text())
        self.assertEqual(planned["schema_version"], 3)
        self.assertEqual(len(planned["plans"][0]["products"]), 12)

    def test_source_metadata_is_deduplicated_and_conflicts_fail(self):
        path = self.root / "source_metadata.parquet"
        document = [("manifest.safe", ET.fromstring(
            "<product><mission>S1A</mission></product>"))]
        first = merge_source_metadata(path, REFERENCE, document)
        row_count = len(pq.read_table(path))
        self.assertEqual(merge_source_metadata(path, REFERENCE, document), first)
        self.assertEqual(len(pq.read_table(path)), row_count)
        changed = [("manifest.safe", ET.fromstring(
            "<product><mission>S1B</mission></product>"))]
        with self.assertRaisesRegex(ValueError, "metadata changed"):
            merge_source_metadata(path, REFERENCE, changed)

    def test_sequence_plan_rejects_bad_count_and_duplicate_products(self):
        products = [{"product_name": f"product-{i}", "time": i} for i in range(12)]
        args = dict(series_id="631", modality_id="S1_631",
                    cell_id="123U_456R", swath="IW1")
        with self.assertRaisesRegex(ValueError, "at least one"):
            plan_sequence([], **args)
        products[-1] = dict(products[0])
        with self.assertRaisesRegex(ValueError, "distinct"):
            plan_sequence(products, **args)

    def test_integrity_detects_modified_missing_and_extra_files(self):
        dataset = self.root / "integrity"
        dataset.mkdir()
        content = dataset / "chunk"
        content.write_bytes(b"original")
        with dataset_lock(dataset):
            write_checksums(dataset)
        self.assertEqual(verify_checksums(dataset), 1)
        content.write_bytes(b"modified")
        with self.assertRaisesRegex(ValueError, "Checksum mismatch"):
            verify_checksums(dataset)
        content.unlink()
        with self.assertRaisesRegex(ValueError, "missing file"):
            verify_checksums(dataset)
        content.write_bytes(b"original")
        (dataset / "extra").write_bytes(b"extra")
        with self.assertRaisesRegex(ValueError, "Unlisted"):
            verify_checksums(dataset)
        (dataset / "extra").unlink()
        checked = subprocess.run([sys.executable, "-m", "sarpyx.cli.main",
                                  "verify-timeseries", str(dataset)],
                                 capture_output=True, text=True, check=True)
        self.assertIn("Verified 1 files", checked.stdout)
        (dataset / "alias").symlink_to(content)
        with self.assertRaisesRegex(ValueError, "symlinks"):
            verify_checksums(dataset)

    def test_concurrent_index_finalizers_do_not_lose_rows(self):
        dataset = self.root / "concurrent"
        dataset.mkdir()
        code = """
import sys
from pathlib import Path
from sarpyx.utils.timeseries_integrity import dataset_lock, write_checksums, verify_checksums
from sarpyx.utils.timeseries_membership import update_dataset_index
root = Path(sys.argv[1])
with dataset_lock(root):
    if (root / 'checksums.sha256').exists():
        verify_checksums(root)
    update_dataset_index(root, 'acquisition', [{
        'modality': 'S1', 'series_id': '631', 'observation_id': sys.argv[2],
        'swath': 'IW1', 'cell_id': 'cell', 'uri': sys.argv[2] + '.zarr'}])
    write_checksums(root)
"""
        children = [subprocess.Popen(
            [sys.executable, "-c", code, str(dataset), str(i)],
            stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
            for i in range(3)]
        for child in children:
            stdout, stderr = child.communicate(timeout=60)
            self.assertEqual(child.returncode, 0, stdout + stderr)
        self.assertEqual(len(pq.read_table(dataset / "database.parquet")), 3)
        verify_checksums(dataset)

    def test_pair_swaths_are_processed_without_recursive_worker(self):
        script = Path(__file__).resolve().parents[2] / "scripts/worldsar_process_timeseries_pair.sh"
        if not script.exists():
            self.skipTest("Optional outer WorldSAR worker integration")
        text = script.read_text()
        self.assertIn("process_pair_swath()", text)
        self.assertIn('process_pair_swath "$swath" "$output" "$tiles" "$log"', text)
        self.assertNotIn('bash "$SCRIPT_DIR/worldsar_process_timeseries_pair.sh"', text)

    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.database = self.root / "database.parquet"
        self.pairs = self.root / "pairs.parquet"
        rows = []
        for series in ("631", "962"):
            for identity, day in ((REFERENCE, 1), (SECONDARY, 13)):
                rows.append({
                    "major_tom_id": "123U_456R", "modality_id": f"S1_{series}",
                    "modality": "S1", "acquisition_mode": "IW",
                    "product_name": identity + ".SAFE",
                    "datetime": datetime(2020, 1, day, tzinfo=timezone.utc),
                })
        pq.write_table(pa.Table.from_pylist(rows), self.database)
        pq.write_table(pa.Table.from_pylist([{
            "series_id": "631", "major_tom_id": "123U_456R",
            "modality_id": "S1_631", "modality": "S1", "acquisition_mode": "IW",
            "pair_name": "source-pair-name",
            "master_product_name": REFERENCE + ".SAFE",
            "slave_product_name": SECONDARY + ".SAFE",
            "master_datetime": datetime(2020, 1, 1, tzinfo=timezone.utc),
            "slave_datetime": datetime(2020, 1, 13, tzinfo=timezone.utc),
            "relative_path": "sar/S1/631/paired_products/source-pair-name/123U_456R.h5",
        }]), self.pairs)

    def test_pair_band_selection(self):
        names = {"i_ifg_IW1_VV_a_b", "q_ifg_IW1_VV_a_b", "coh_IW1_VV_a_b",
                 "Phase_ifg_IW1_VV_a_b", "i_VV", "elevation"}
        self.assertEqual(set(pair_source_bands(names)), names - {"Phase_ifg_IW1_VV_a_b", "i_VV", "elevation"})
        with self.assertRaises(ValueError):
            pair_source_bands({"i_ifg_VV_a", "coh_VV_a"})

    def test_snap_virtual_srd_phase_is_not_an_extra_observation(self):
        for swath in ("IW1", "IW2", "IW3"):
            with self.subTest(swath=swath):
                names = snap_topo_names(swath)
                selected = pair_source_bands(names)
                self.assertEqual(len(selected), 6)
                self.assertFalse(any(name.lower().startswith(("phase", "intensity")) for name in selected))
                self.assertEqual(sum(name.startswith("coh_") for name in selected), 2)

    def test_pair_matching_still_rejects_wrong_dates_and_ambiguous_bands(self):
        cases = [
            {"i_ifg_VV_a_b", "q_ifg_VV_a_b", "Phase_ifg_srd_VV_a_b", "coh_IW1_VV_a_c"},
            {"i_ifg_VV_a_b", "Phase_ifg_srd_VV_a_b", "coh_IW1_VV_a_b"},
            {"i_ifg_VV_a_b", "q_ifg_VV_a_b", "coh_IW1_VV_a_b", "coherence_VV_a_b"},
        ]
        for names in cases:
            with self.subTest(names=names), self.assertRaises(ValueError):
                pair_source_bands(names)

    def _validator(self):
        script = Path(__file__).resolve().parents[2] / "scripts" / "validate_worldsar_pair.py"
        if not script.exists():
            self.skipTest("Optional outer WorldSAR pair-validator integration")
        spec = importlib.util.spec_from_file_location("worldsar_pair_validation_fixture", script)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        return module

    def test_validator_accepts_snap_srd_alias_and_checks_real_iq_signal(self):
        validator = self._validator()
        names = snap_topo_names()
        validator.require_pair_bands(names, "synthetic SNAP TOPO")
        root = zarr.create_group(str(self.root / "srd.zarr"), zarr_format=3)
        group = root.create_group("bands")
        for name in names:
            if name.startswith("Intensity"):
                continue
            data = np.full((3, 4), .5, dtype=np.float32)
            group.create_array(name, data=data)
        validator.validate_pair_signal(group, self.root / "srd.zarr")
        fields, _, _ = normalized_fields(root, "pair")
        self.assertEqual(fields["interferogram"][0].shape, (1, 2, 3, 4))
        for name in group.keys():
            if name.startswith(("i_ifg_", "q_ifg_")):
                group[name][:] = 0
        # Positive virtual phase/coherence must not hide empty actual I/Q.
        with self.assertRaises(SystemExit):
            validator.validate_pair_signal(group, self.root / "srd.zarr")

    def test_phase_only_srd_alias_with_swath_coherence(self):
        root = zarr.create_group(str(self.root / "phase.zarr"), zarr_format=3)
        bands = root.create_group("bands")
        bands.create_array("Phase_ifg_srd_VV_a_b", data=np.ones((2, 2), dtype=np.float32))
        bands.create_array("coh_IW2_VV_a_b", data=np.full((2, 2), .4, dtype=np.float32))
        self._validator().require_pair_bands(set(bands.keys()), "phase-only")
        fields, _, _ = normalized_fields(root, "pair")
        self.assertIn("wrapped_phase", fields)

    def test_pair_contract_and_zero_coherence(self):
        group = native(self.root / "pair.zarr", pair=True)
        fields, elevation, shape = normalized_fields(group, "pair")
        self.assertEqual(fields["interferogram"][0].shape, (1, 1, 3, 4))
        np.testing.assert_array_equal(fields["interferogram"][0], 1 + 2j)
        self.assertTrue(fields["finite_support"][0].all())
        self.assertNotIn("wrapped_phase", fields)
        self.assertNotIn("gslc", fields)
        self.assertIsNone(elevation)

    def test_pair_unwrapping_bands_are_classified(self):
        group = native(self.root / "pair-unwrapped.zarr", pair=True)
        bands = group["bands"]
        for mode, value in (("topo", 3.25), ("defo", -1.5)):
            bands.create_array(
                f"unwrapped_phase_{mode}_VV_01Jan2020_13Jan2020",
                data=np.full((3, 4), value, dtype=np.float32),
            )
        fields, _, _ = normalized_fields(group, "pair")
        for mode, value in (("topo", 3.25), ("defo", -1.5)):
            name = f"unwrapped_phase_{mode}"
            self.assertIn(name, fields)
            self.assertEqual(fields[name][2]["unit"], "rad")
            np.testing.assert_array_equal(fields[name][0][0, 0], value)

    def test_phase_only_fallback(self):
        group = native(self.root / "pair.zarr", pair=True)
        for name in list(group["bands"].keys()):
            if name.startswith(("i_ifg_", "q_ifg_")):
                del group["bands"][name]
        fields, _, _ = normalized_fields(group, "pair")
        self.assertIn("wrapped_phase", fields)
        self.assertNotIn("interferogram", fields)

    def test_runtime_resolves_pair_bands_before_tc(self):
        from sarpyx.snapflow.insar import InSARContext, run_insar_step
        from sarpyx.snapflow.runtime import PipelineStep
        ctx = InSARContext(master=Path("a"), slave=Path("b"), outdir=self.root, gpt_path="unused")
        ctx.saved["topo"] = Path("topo.dim")
        selected = {"i_ifg_VV_a", "q_ifg_VV_a", "coh_VV_a"}
        with patch("sarpyx.snapflow.insar._dimap_bands", return_value=selected | {"i_VV"}), \
             patch("sarpyx.snapflow.insar._gpt") as factory:
            factory.return_value.terrain_correction.return_value = str(self.root / "TC.dim")
            run_insar_step(ctx, PipelineStep("TerrainCorrection", {
                "source_ref": "topo", "pair_bands_only": True, "save_dem": False,
            }))
            params = factory.return_value.terrain_correction.call_args.kwargs
            self.assertEqual(set(params["source_bands"]), selected)
            self.assertNotIn("pair_bands_only", params)

    def test_tops_swath_paths_are_preserved_only_in_timeseries_mode(self):
        from sarpyx.snapflow import tiling_runtime
        ctx = SimpleNamespace(
            original_product=Path("input.SAFE"), gpt_kwargs={},
            metadata={"grid_path": self.root / "grid.geojson",
                      "cuts_outdir": self.root / "tiles", "product_mode": "S1TOPS",
                      "product_name": "input.SAFE", "preserve_swath_tiles": True},
        )
        with patch.object(tiling_runtime.config, "tiling", True), \
             patch.object(tiling_runtime, "_resolve_tiling_wkt", return_value="fixture"), \
             patch.object(tiling_runtime, "_write_tiling_manifest"), \
             patch.object(tiling_runtime, "validate_worldsar_zarr_tile_group",
                          return_value={"rows": [], "results": []}), \
             patch.object(tiling_runtime, "_run_tiling", return_value={
                 "name": "fixture", "report_path": self.root / "report.json",
                 "cuts_dir": self.root / "tiles", "cut_failed": False}) as cut:
            tiling_runtime.run_tiling_step(ctx, self.root / "TC.dim", swath="IW2", collect=True)
            self.assertEqual(cut.call_args.args[4], self.root / "tiles" / "input.SAFE" / "IW2")
            ctx.metadata["preserve_swath_tiles"] = False
            tiling_runtime.run_tiling_step(ctx, self.root / "TC.dim", swath="IW2", collect=True)
            self.assertEqual(cut.call_args.args[4], self.root / "tiles" / "input.SAFE")

    def test_hook_keeps_requested_scalars_and_feature_attributes(self):
        from sarpyx.hooks.subap_features import SubapFeatureConfig
        from sarpyx.hooks.worldsar import make_worldsar_zarr_tile_hook
        from sarpyx.snapflow.tile_writers import TilePayload
        payload = TilePayload(
            tile_name="cell", output_path=self.root / "cell.zarr",
            arrays={"feature_VV": np.ones((2, 2))},
            abstract_attrs={"PASS": "ASCENDING", "radar_frequency": 5405,
                            "range_bandwidth": 50},
            band_attrs={"feature_VV": {"unit": "1", "new_branch_definition": "keep-me"}},
        )
        hook = make_worldsar_zarr_tile_hook(
            "input.SAFE", product_mode="S1TOPS", subap_features=SubapFeatureConfig(enabled=False))
        result = hook(payload)
        self.assertEqual(result.root_attrs["source_metadata"]["range_bandwidth"], 50)
        self.assertEqual(result.band_attrs["feature_VV"]["new_branch_definition"], "keep-me")

    def test_acquisition_features_unchanged(self):
        fields, elevation, shape = normalized_fields(native(self.root / "a.zarr"), "acquisition")
        self.assertEqual(fields["gslc"][0].dtype, np.complex64)
        self.assertEqual(fields["features/subaperture/branch_feature_VV"][0].shape, (1, 3, 4))
        self.assertIn("geometry/local_incidence_angle", fields)
        group = zarr.open_group(str(self.root / "a.zarr"), mode="a")
        group["bands"].create_array("Entropy", data=np.ones((3, 4), dtype=np.float32))
        fields, _, _ = normalized_fields(group, "acquisition")
        self.assertIn("features/polarimetry/entropy", fields)
        self.assertNotIn("entropy", fields)
        self.assertNotIn("Intensity_VV", fields)
        self.assertEqual(elevation[0].shape, (3, 4))

    def test_unknown_bands_fail_instead_of_silent_loss(self):
        group = native(self.root / "a.zarr")
        group["bands"].create_array("new_science_field", data=np.ones((3, 4)))
        with self.assertRaisesRegex(ValueError, "Unclassified"):
            normalized_fields(group, "acquisition")

    def test_raw_looks_are_not_accepted_as_features(self):
        group = native(self.root / "a.zarr")
        group["bands"].create_array("i_VV_SA1", data=np.ones((3, 4)))
        with self.assertRaises(ValueError):
            normalized_fields(group, "acquisition")


    def test_metadata_units_models_and_applied_orbits(self):
        root = ET.fromstring("""<MDElem name="Abstracted_Metadata">
          <MDATTR name="radar_frequency" unit="MHz">5405</MDATTR>
          <MDATTR name="range_bandwidth" unit="MHz">50</MDATTR>
          <MDElem name="orbit_state_vectors"><MDElem name="orbit_vector1">
            <MDATTR name="orbit_vector_time">2020-01-01T00:00:00Z</MDATTR>
            <MDATTR name="x_pos">7000000</MDATTR><MDATTR name="y_pos">0</MDATTR>
            <MDATTR name="z_pos">0</MDATTR><MDATTR name="x_vel">0</MDATTR>
            <MDATTR name="y_vel">7500</MDATTR><MDATTR name="z_vel">0</MDATTR>
          </MDElem></MDElem>
          <MDElem name="Doppler_Centroid_Coefficients">
            <MDATTR name="coefficient">1.25</MDATTR>
          </MDElem>
        </MDElem>""")
        metadata = metadata_rows(REFERENCE, [("IW1/final.dim", root)])
        table = section_records(metadata, "summary")[0]
        self.assertEqual(table["radar_frequency_hz"], 5.405e9)
        self.assertEqual(table["range_bandwidth_hz"], 50e6)
        orbit = section_records(metadata, "orbit_states")[0]
        self.assertEqual(orbit["orbit_kind"], "applied_snap")
        self.assertEqual(orbit["vy_m_s"], 7500)
        self.assertTrue(any("Doppler" in row["path"] for row in section_records(metadata, "fields")))
        self.assertEqual(metadata, metadata_rows(REFERENCE, [("IW1/final.dim", root)]))

    def test_processed_metadata_in_isolated_tops_directory(self):
        dim = self.root / "worldsar_tmp_fixture" / "IW1" / "final_TC.dim"
        dim.parent.mkdir(parents=True)
        dim.write_text("""<Dimap_Document><Dataset_Sources>
          <MDElem name="Abstracted_Metadata"><MDATTR name="radar_frequency">5405</MDATTR></MDElem>
          <MDElem name="Original_Product_Metadata"><MDATTR name="unused">original</MDATTR></MDElem>
          </Dataset_Sources></Dimap_Document>""")
        documents = list(processed_documents(self.root))
        self.assertTrue(any(source.endswith("final_TC.dim") for source, _ in documents))
        self.assertTrue(any(node.get("name") == "Abstracted_Metadata" for _, node in documents))
        self.assertFalse(any(node.get("name") == "Original_Product_Metadata" for _, node in documents))
        self.assertFalse(any("worldsar_tmp_" in source for source, _ in documents))

    def test_source_annotation_and_doppler(self):
        root = ET.fromstring("""<product>
          <radarFrequency>5405000000</radarFrequency>
          <rangeProcessing><processingBandwidth>50000000</processingBandwidth></rangeProcessing>
          <azimuthProcessing><processingBandwidth>1200</processingBandwidth></azimuthProcessing>
          <dcEstimate><azimuthTime>2020-01-01T00:00:00Z</azimuthTime>
            <t0>0.005</t0><dataDcPolynomial>10 20 30</dataDcPolynomial>
          </dcEstimate></product>""")
        metadata = metadata_rows(REFERENCE, [("s1-iw1-vv.xml", root)])
        summary = section_records(metadata, "summary")[0]
        self.assertEqual(summary["range_bandwidth_hz"], 50e6)
        self.assertEqual(summary["azimuth_bandwidth_hz"], 1200)
        row = section_records(metadata, "doppler")[0]
        self.assertEqual(row["coefficients"], [10, 20, 30])

    def test_sampled_look_vectors(self):
        root = ET.fromstring("""<product><orbitList>
          <orbit><time>2020-01-01T00:00:00Z</time><position><x>7000000</x><y>0</y><z>0</z></position></orbit>
          <orbit><time>2020-01-01T00:00:10Z</time><position><x>7000000</x><y>100</y><z>0</z></position></orbit>
          </orbitList><geolocationGridPoint>
            <azimuthTime>2020-01-01T00:00:05Z</azimuthTime>
            <latitude>0</latitude><longitude>0</longitude><height>0</height>
            <line>1</line><pixel>2</pixel>
          </geolocationGridPoint></product>""")
        metadata = metadata_rows(REFERENCE, [("iw1.xml", root)])
        look = section_records(metadata, "look_vectors")[0]
        self.assertGreater(look["up"], .99)
        self.assertAlmostEqual(sum(look[key] ** 2 for key in ("east", "north", "up")), 1)
        self.assertEqual(look["orbit_kind"], "source_annotation")

    def test_product_id(self):
        self.assertEqual(product_id("a.SAFE.zip"), "a")
        with self.assertRaises(ValueError):
            product_id("bad name.SAFE")

    def test_timeseries_recipe_does_not_export_ancillaries(self):
        from sarpyx.pipelines.double_product.s1_insar import steps
        legacy = next(step for step in steps() if step.name == "TerrainCorrection")
        current = next(step for step in steps(
            timeseries_output=True, official_cells=[fixture_grid()],
        ) if step.name == "TerrainCorrection")
        self.assertNotIn("save_dem", legacy.params)
        self.assertFalse(current.params["save_dem"])
        self.assertFalse(current.params["save_local_incidence_angle"])
        self.assertTrue(current.params["pair_bands_only"])
        self.assertTrue(current.params["align_to_standard_grid"])
        self.assertEqual(current.params["standard_grid_origin_x"], 5.0)
        self.assertEqual(current.params["standard_grid_origin_y"], 5.0)
        self.assertEqual(current.params["pixel_spacing_in_meter"], 10.0)
        with self.assertRaisesRegex(ValueError, "10 m"):
            steps(timeseries_output=True, timeseries_grid_resolution=20.0,
                  official_cells=[fixture_grid()])

    def test_frozen_plan_resolves_explicit_pair_membership(self):
        plans = plan_source_sequences(
            self.database, self.pairs, modality_id="S1_631",
            grid={"123U_456R": fixture_grid()}, swaths=["IW1"],
        )
        self.assertEqual(len(plans), 1)
        self.assertEqual(plans[0]["edges"][0]["pair_name"], "source-pair-name")
        self.assertEqual(
            plans[0]["edges"][0]["source_relative_path"],
            "sar/S1/631/paired_products/source-pair-name/123U_456R.h5",
        )


if __name__ == "__main__":
    unittest.main()
