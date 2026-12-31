"""Variable-length sequences share one writer, without jobs or real SAR data."""
import json
import os
import shlex
import subprocess
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path
from xml.etree import ElementTree as ET

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
import zarr

from sarpyx.cli.main import main
from sarpyx.utils.timeseries import find_assets, load_observation
from sarpyx.utils.timeseries_grid import OfficialCellGrid
from sarpyx.utils.timeseries_integrity import dataset_lock, verify_checksums, write_checksums
from sarpyx.utils.timeseries_membership import (
    pair_graph, plan_products_from_source, plan_sequence, plan_source_sequences,
)
from sarpyx.utils.timeseries_publication import PublicationOptions, publish
from sarpyx.utils.timeseries_shared import (
    allocate_sequence, create_shared_store, publish_slot,
    register_optional_array, write_optional_slot,
)
from test_timeseries_outputs import fixture_grid as official_grid_fixture
from test_timeseries_outputs import native, write_fixture_registry


def fixture_grid(cell="123U_456R"):
    from shapely.geometry import box

    return OfficialCellGrid.from_record({
        "grid_cell": cell, "utm_crs": "EPSG:32633",
        "utm_footprint": box(500000, 4599970, 500040, 4600000),
        "geotransform": [500000, 10, 0, 4600000, 0, -10],
    })


def grid_records(*cells):
    return {cell: fixture_grid(cell) for cell in cells}


def empty_pair_table(path):
    schema = pa.schema([
        ("series_id", pa.string()), ("major_tom_id", pa.string()),
        ("modality_id", pa.string()), ("modality", pa.string()),
        ("acquisition_mode", pa.string()), ("pair_name", pa.string()),
        ("master_product_name", pa.string()), ("slave_product_name", pa.string()),
        ("master_datetime", pa.timestamp("us", tz="UTC")),
        ("slave_datetime", pa.timestamp("us", tz="UTC")),
        ("relative_path", pa.string()),
    ])
    pq.write_table(pa.Table.from_pylist([], schema=schema), path)


def frozen_plan_payload(*plans):
    provenance = {
        "dataset": "Major-TOM/Spatial-Reference-Grid",
        "revision": "52668d1b9a6f8eeae3dc14fba13bd825de45ca6c",
        "artifact": "global/MT_grid_10km_global_pixel_10m.parquet",
        "sha256": "38469aad684afd5fe94a2611625d7882545f670f7541b0f9130aa02afbeacb02",
        "license": "CC-BY-SA-4.0",
    }
    grids = {plan["cell_id"]: fixture_grid(plan["cell_id"]).to_plan_record()
             for plan in plans}
    return {
        "schema_version": 3, "grid_source": provenance,
        "grids": grids,
        "plans": list(plans),
    }


GRID = {"height": 3, "width": 4, "resolution_m": 10.0,
        "lattice_origin_x_m": 0.0, "lattice_origin_y_m": 0.0,
        "affine_convention": "GDAL pixel-edge, north-up"}
AFFINE = (10., 0., 500000., 0., -10., 4600000.)


def sequence(count, series="a", pairing="both"):
    products = []
    for step in range(count):
        time = datetime(2020, 1, 1, tzinfo=timezone.utc) + timedelta(days=12 * step)
        products.append({
            "product_name": f"S1A_IW_SLC__1SDV_{time:%Y%m%dT%H%M%S}_{series}_{step:06d}",
            "time": time,
        })
    return plan_sequence(products, series_id=series, modality_id=f"S1_{series}",
                         cell_id="123U_456R", swath="IW1", pairing=pairing)


@pytest.mark.parametrize("count", [1, 2, 3, 12, 17, 130])
@pytest.mark.parametrize("pairing", ["both", "adjacent", "reference"])
def test_arbitrary_count_and_pairing(count, pairing):
    plan = sequence(count, pairing=pairing)
    graph = plan["edges"]
    expected = 0 if count == 1 else (2 * count - 3 if pairing == "both" else count - 1)
    assert len(graph) == expected
    endpoints = [(e["reference_step"], e["secondary_step"]) for e in graph]
    assert endpoints == sorted(set(endpoints))
    assert len(plan["products"]) == count
    assert endpoints.count((0, 1)) == (count > 1)


def test_mixed_lengths_grow_shared_axes_without_moving_old_slots(tmp_path):
    acq = create_shared_store(tmp_path / "acq.zarr", "acquisitions", 3, 4)
    pairs = create_shared_store(tmp_path / "pairs.zarr", "pairs", 3, 4)
    register_optional_array(acq, "features/late", dtype="float32")
    plans = [sequence(n, str(i)) for i, n in enumerate((1, 2, 12, 17, 3))]
    snapshots = {}
    pair_snapshots = {}
    for row, plan in enumerate(plans):
        assert allocate_sequence(acq, pairs, plan, epsg=32633, transform=AFFINE) == row
        n = len(plan["products"])
        last = n - 1
        plane = np.full((3, 4), row + 1j, dtype=np.complex64)
        publish_slot(acq, row=row, slot=last, kind="acquisition",
                     polarization_data={"gslc": {3: plane},
                                        "finite_support": {3: np.ones((3, 4), bool)}},
                     required_arrays={"gslc", "finite_support"},
                     identity=plan["products"][last]["product_name"])
        write_optional_slot(acq, "features/late", row=row, slot=last,
                            data=np.full((3, 4), row, np.float32))
        snapshots[row] = (last, plane.copy())
        if plan["edges"]:
            edge = plan["edges"][-1]
            edge_index = edge["edge_index"]
            payload = {
                "interferogram": {3: plane},
                "coherence": {3: np.full((3, 4), .5, np.float32)},
                "finite_support": {3: np.ones((3, 4), bool)},
                "unwrapped_phase_topo": {3: np.full((3, 4), row, np.float32)},
                "unwrapped_phase_defo": {3: np.full((3, 4), row + 1, np.float32)},
            }
            identity = "__".join(plan["products"][edge[k]]["product_name"]
                                 for k in ("reference_step", "secondary_step"))
            publish_slot(pairs, row=row, slot=edge_index, kind="pair",
                         polarization_data=payload, required_arrays=set(payload),
                         identity=identity)
            pair_snapshots[row] = (edge_index, plane.copy())
        assert int(acq["step_count"][row]) == n
        assert int(pairs["edge_count"][row]) == len(plan["edges"])
        assert pairs["reference_step"][row, :len(plan["edges"])].tolist() == [
            e["reference_step"] for e in plan["edges"]]
        for old_row, (slot, old_plane) in snapshots.items():
            np.testing.assert_array_equal(acq["gslc"][old_row, slot, 3], old_plane)
            assert acq["observation_present"][old_row, slot]
            assert acq["availability/features/late"][old_row, slot]
            assert allocate_sequence(acq, pairs, plans[old_row],
                                     epsg=32633, transform=AFFINE) == old_row
        for old_row, (slot, old_plane) in pair_snapshots.items():
            np.testing.assert_array_equal(pairs["interferogram"][old_row, slot, 3], old_plane)
            assert pairs["pair_present"][old_row, slot]
    assert acq["gslc"].shape == (5, 17, 4, 3, 4)
    assert pairs["interferogram"].shape == (5, 31, 4, 3, 4)
    assert pairs["reference_step"].shape == (5, 31)
    assert acq["step"].dtype == pairs["reference_step"].dtype == np.dtype("int64")
    assert not acq["observation_present"][0, 1:].any()
    assert np.isnan(acq["gslc"][0, 1:]).all()
    assert not pairs["pair_present"][0].any()
    assert pairs["edge_count"][0] == 0
    with pytest.raises(IndexError, match="selector"):
        publish_slot(pairs, row=0, slot=0, kind="pair",
                     polarization_data={}, required_arrays=set(), identity="invalid")
    with pytest.raises(IndexError, match="selector"):
        write_optional_slot(acq, "features/late", row=0, slot=1,
                            data=np.ones((3, 4), np.float32))
    with pytest.raises(ValueError, match="conflicts"):
        allocate_sequence(acq, pairs, sequence(2, "0"), epsg=32633, transform=AFFINE)
    reordered = {**plans[1], "products": list(reversed(plans[1]["products"]))}
    with pytest.raises(ValueError, match="conflicts"):
        allocate_sequence(acq, pairs, reordered, epsg=32633, transform=AFFINE)


@pytest.mark.parametrize("count", [1, 2, 17])
def test_publication_indexes_reader_and_real_phase_requirement(tmp_path, monkeypatch, count):
    plan = sequence(count)
    dataset = tmp_path / "dataset"
    grid = fixture_grid()
    plan_path = tmp_path / "plan.json"
    plan_path.write_text(json.dumps(frozen_plan_payload(plan),
                                    default=lambda value: value.isoformat()))
    document = [("manifest.safe", ET.fromstring("<product><mission>S1A</mission></product>"))]
    monkeypatch.setattr("sarpyx.utils.timeseries_publication.annotation_documents", lambda _: document)
    monkeypatch.setattr("sarpyx.utils.timeseries_publication.processed_documents", lambda _: iter(document))
    run = tmp_path / "run-acq"
    source = run / "tiles/IW1/123U_456R.zarr"
    native(source)
    last = plan["products"][-1]["product_name"]
    result = publish(PublicationOptions(
        tiles=run / "tiles", run_dir=run, dataset=dataset, kind="acquisition",
        product=(Path(last),), sequence_plan=plan_path,
    ))
    record = next(row for row in result["assets"] if row["product_name"] == last)
    loaded = load_observation(dataset, record)
    assert loaded["step_index"] == count - 1
    assert loaded["data"]["gslc"].shape[1] == count
    assert find_assets(dataset, "123U_456R", kind="acquisition")[0]["step_index"] == count - 1
    with pytest.raises(ValueError, match="selector"):
        load_observation(dataset, {**record, "step_index": count})
    if count > 1:
        pair_run = tmp_path / "run-pair"
        pair_source = pair_run / "tiles/IW1/123U_456R.zarr"
        group = native(pair_source, pair=True)
        edge = plan["edges"][-1]
        endpoints = [plan["products"][edge[k]]["product_name"]
                     for k in ("reference_step", "secondary_step")]
        for mode, value in (("topo", 1.), ("defo", 2.)):
            group["bands"].create_array(
                f"unwrapped_phase_{mode}_VV_01Jan2020_13Jan2020",
                data=np.full((3, 4), value, np.float32))
        pair_result = publish(PublicationOptions(
            tiles=pair_run / "tiles", run_dir=pair_run, dataset=dataset,
            kind="pair", product=tuple(Path(name) for name in endpoints),
            sequence_plan=plan_path,
        ))
        pair_record = pair_result["assets"][0]
        pair_loaded = load_observation(dataset, pair_record)
        assert pair_loaded["edge_index"] == len(plan["edges"]) - 1
        np.testing.assert_array_equal(
            pair_loaded["data"]["unwrapped_phase_defo"][0, len(plan["edges"]) - 1, 3],
            np.full((3, 4), 2., np.float32))
        with dataset_lock(dataset):
            write_checksums(dataset)
        broken_run = tmp_path / "run-broken"
        broken = broken_run / "tiles/IW1/123U_456R.zarr"
        native(broken, pair=True)["bands"].create_array(
            "unwrapped_phase_topo_VV_01Jan2020_13Jan2020",
            data=np.ones((3, 4), np.float32))
        with pytest.raises(ValueError, match="unwrapped"):
            publish(PublicationOptions(
                tiles=broken_run / "tiles", run_dir=broken_run, dataset=dataset,
                kind="pair", product=tuple(Path(name) for name in endpoints),
                sequence_plan=plan_path,
            ))
        assert broken.exists()
        assert (dataset / "checksums.sha256").exists()
        assert verify_checksums(dataset) > 0
        empty_run = tmp_path / "run-empty-signal"
        empty = empty_run / "tiles/IW1/123U_456R.zarr"
        empty_group = native(empty, pair=True)
        empty_group["bands"]["coh_VV_01Jan2020_13Jan2020"][:] = np.nan
        for mode in ("topo", "defo"):
            empty_group["bands"].create_array(
                f"unwrapped_phase_{mode}_VV_01Jan2020_13Jan2020",
                data=np.zeros((3, 4), np.float32),
                config={"write_empty_chunks": True},
            )
        with pytest.raises(ValueError, match="no valid IFG/coherence support"):
            publish(PublicationOptions(
                tiles=empty_run / "tiles", run_dir=empty_run, dataset=dataset,
                kind="pair", product=tuple(Path(name) for name in endpoints),
                sequence_plan=plan_path,
            ))
        assert empty.exists()
        assert verify_checksums(dataset) > 0
    else:
        pair = zarr.open_group(dataset / "S1/pairs.zarr", mode="r")
        assert pair["interferogram"].shape == (1, 0, 4, 3, 4)
        assert not find_assets(dataset, "123U_456R", kind="pair")
    with dataset_lock(dataset):
        write_checksums(dataset)
    assert main(["verify-timeseries", str(dataset)]) == 0
    assert verify_checksums(dataset) > 0


def test_source_planning_accepts_mixed_lengths_and_task_subsets(tmp_path):
    rows = []
    for cell, n in (("cell-a", 1), ("cell-b", 2), ("cell-c", 4)):
        for product in sequence(n)["products"]:
            rows.append({"major_tom_id": cell, "modality_id": "S1_a", "modality": "S1",
                         "acquisition_mode": "IW", "product_name": product["product_name"],
                         "datetime": product["time"]})
    database = tmp_path / "database.parquet"
    pq.write_table(pa.Table.from_pylist(rows), database)
    pairs = tmp_path / "pairs.parquet"
    empty_pair_table(pairs)
    plans = plan_source_sequences(database, pairs, modality_id="S1_a",
                                  grid=grid_records("cell-a", "cell-b", "cell-c"),
                                  swaths=["IW2"])
    assert [len(p["products"]) for p in plans] == [1, 2, 4]
    name = sequence(1)["products"][0]["product_name"]
    registry_cells = grid_records("cell-a", "cell-b", "cell-c")
    subset = plan_products_from_source(database, pairs, [name], grid=registry_cells, swaths=["IW2"])
    assert [len(p["products"]) for p in subset] == [1, 1, 1]
    assert all(not p["edges"] for p in subset)
    with pytest.raises(ValueError, match="no source memberships"):
        plan_products_from_source(database, pairs, [name, "unknown"], grid=registry_cells)
    with pytest.raises(ValueError, match="distinct"):
        plan_products_from_source(database, pairs, [name, name], grid=registry_cells)
    output = tmp_path / "plan.json"
    grid_registry = tmp_path / "registry.sqlite"
    write_fixture_registry(
        grid_registry, *(fixture_grid(cell) for cell in ("cell-a", "cell-b", "cell-c"))
    )
    assert main(["plan-timeseries", "--database", str(database), "--pairs", str(pairs),
                 "--product", name,
                 "--pairing", "adjacent", "--grid-registry", str(grid_registry),
                 "--output", str(output)]) == 0
    assert all(len(p["products"]) == 1 for p in json.loads(output.read_text())["plans"])


@pytest.mark.parametrize("count", [1, 2])
def test_outer_publisher_accepts_small_sequences_and_cleans_only_after_success(tmp_path, monkeypatch, count):
    plan = sequence(count)
    plan_path = tmp_path / "plan.json"
    plan_path.write_text(json.dumps(frozen_plan_payload(plan),
                                    default=lambda t: t.isoformat()))
    document = [("manifest.safe", ET.fromstring("<product><mission>S1A</mission></product>"))]
    monkeypatch.setattr("sarpyx.utils.timeseries_publication.annotation_documents", lambda p: document)
    monkeypatch.setattr("sarpyx.utils.timeseries_publication.processed_documents", lambda p: iter(document))
    run = tmp_path / "run-acq"
    source = run / "tiles/IW1/123U_456R.zarr"
    native(source)
    options = dict(dataset=tmp_path / "dataset",
                   sequence_plan=plan_path,
                   required_cell=("123U_456R",))
    result = publish(PublicationOptions(
        tiles=run / "tiles", run_dir=run, kind="acquisition",
        product=(Path(plan["products"][0]["product_name"]),), **options))
    assert result["assets"][0]["step_index"] == 0
    assert not source.exists()
    checksum_inventory = tmp_path / "dataset" / "checksums.sha256"
    assert not checksum_inventory.exists()
    with dataset_lock(tmp_path / "dataset"):
        write_checksums(tmp_path / "dataset")
    if count == 2:
        run = tmp_path / "run-pair"
        source = run / "tiles/IW1/123U_456R.zarr"
        bands = native(source, pair=True)["bands"]
        for mode in ("topo", "defo"):
            bands.create_array(f"unwrapped_phase_{mode}_VV_01Jan2020_13Jan2020",
                               data=np.ones((3, 4), np.float32))
        result = publish(PublicationOptions(
            tiles=run / "tiles", run_dir=run, kind="pair", swath="IW1",
            product=tuple(Path(p["product_name"]) for p in plan["products"]), **options))
        assert result["assets"][0]["edge_index"] == 0
        assert not source.exists()
        assert not checksum_inventory.exists()
    with dataset_lock(tmp_path / "dataset"):
        write_checksums(tmp_path / "dataset")
    assert verify_checksums(tmp_path / "dataset") > 0


@pytest.mark.parametrize("count,expected_pairs", [(1, 0), (2, 1), (4, 5)])
@pytest.mark.parametrize("orbit_status,orbit_download,dry_run,coverage", [
    (0, "no", "no", "full"), (0, "yes", "no", "full"),
    (1, "no", "no", "full"), (0, "yes", "yes", "full"), (0, "no", "no", "none"),
])
def test_dispatcher_generates_jobs_for_actual_sequences(
    tmp_path, count, expected_pairs, orbit_status, orbit_download, dry_run, coverage,
):
    """Run the dispatcher, intercepting external preparation and qsub only."""
    project = Path(__file__).resolve().parents[2]
    plan = sequence(count)
    database, pairs = tmp_path / "source.parquet", tmp_path / "pairs.parquet"
    pq.write_table(pa.Table.from_pylist([{
        "major_tom_id": "123U_456R", "modality_id": "S1_a", "modality": "S1",
        "acquisition_mode": "IW", "product_name": p["product_name"], "datetime": p["time"],
    } for p in plan["products"]]), database)
    empty_pair_table(pairs)
    inputs = []
    for p in reversed(plan["products"]):
        source = tmp_path / (p["product_name"] + ".SAFE")
        source.mkdir()
        annotation = source / "annotation"
        annotation.mkdir()
        points = "".join(
            f"<geolocationGridPoint><longitude>{lon}</longitude>"
            f"<latitude>{lat}</latitude><line>{line}</line><pixel>{pixel}</pixel>"
            f"<azimuthTime>2020-01-01T00:00:0{line}</azimuthTime>"
            "</geolocationGridPoint>"
            for line, pixel, lon, lat in ((0, 0, 14, 40), (0, 9, 16, 40),
                                         (9, 9, 16, 43), (9, 0, 14, 43))
        )
        (annotation / "fixture-iw2-vv.xml").write_text(
            f"<product>{points}<linesPerBurst>10</linesPerBurst>"
            "<azimuthTimeInterval>1</azimuthTimeInterval><burst>"
            "<azimuthTime>2020-01-01T00:00:00</azimuthTime>"
            f"<firstValidSample>{('0 ' if coverage == 'full' else '7 ') * 10}</firstValidSample>"
            f"<lastValidSample>{'9 ' * 10}</lastValidSample></burst></product>"
        )
        inputs.append(str(source))
    listing = tmp_path / "products.txt"
    listing.write_text("\n".join(inputs) + "\n")
    grid_registry = tmp_path / "grid.sqlite"
    write_fixture_registry(grid_registry, official_grid_fixture())
    import sqlite3
    from pyproj import Transformer
    from shapely import wkb
    from shapely.ops import transform
    grid = fixture_grid()
    geographic = transform(
        Transformer.from_crs(grid.epsg, 4326, always_xy=True).transform,
        grid.projected_footprint,
    )
    with sqlite3.connect(grid_registry) as connection:
        connection.execute("UPDATE cells SET geographic_wkb=?", (wkb.dumps(geographic),))
    catalogue = tmp_path / "tileList.txt"
    catalogue.touch()
    env_prefix = tmp_path / "env"
    (env_prefix / "bin").mkdir(parents=True)
    python = env_prefix / "bin/python"
    python.write_text("#!/usr/bin/env bash\n"
                      'if [[ "$1" == */prepare_worldsar_dem.py ]]; then exit 0; fi\n'
                      'if [[ "$1" == -m && "$2" == sarpyx.utils.sentinel1_orbits ]]; then\n'
                      '  printf "%s\\n" "$@" > "$ORBIT_ARGUMENTS"\n'
                      '  exit "$ORBIT_STATUS"\nfi\n'
                      f"exec {shlex.quote(sys.executable)} \"$@\"\n")
    python.chmod(0o700)
    qsub = tmp_path / "qsub"
    submitted = tmp_path / "submissions.txt"
    qsub.write_text('#!/usr/bin/env bash\nprintf "%s\\n" "$1" >> "$SUBMISSIONS"\necho 123.fixture\n')
    qsub.chmod(0o700)
    task = tmp_path / "task"
    env = {**os.environ,
           "PROJECT_ROOT": str(project), "INPUT": str(listing),
           "TASK_OUT_ROOT": str(task), "OUT_ROOT": str(task / "timeseries"),
           "LOG_DIR": str(task / "logs"), "WORLDSAR_DATASET_ROOT": str(task / "02-GSLC"),
           "SEQUENCE_PLAN": str(task / "sequence-plan.json"),
           "ENV_PREFIX": str(env_prefix), "DO_DOWN": "no", "DO_RUN": "yes",
           "DO_ACQUISITIONS": "yes", "DRY_RUN": dry_run, "OVERWRITE": "no",
           "WORLDSAR_MODE": "hpc", "PAIRING": "both", "INSAR_SUBSWATH": "IW2",
               "ACQUISITION_SWATH": "IW2",
                "GRID_REGISTRY_PATH": str(grid_registry),
           "DATABASE_PARQUET": str(database), "PAIRS_PARQUET": str(pairs),
           "SNAP_COPERNICUS_DEM_CATALOGUE": str(catalogue),
           "QSUB": str(qsub), "SUBMISSIONS": str(submitted), "RUN_ID": "offline",
           "TIMESERIES_MODALITY_ID": "", "ORBIT_STATUS": str(orbit_status),
           "ORBIT_ARGUMENTS": str(tmp_path / "orbit-arguments"),
           "ORBIT_DOWNLOAD_MISSING": orbit_download}
    result = subprocess.run(["bash", str(project / "scripts/worldsar_process_timeseries.sh")],
                            env=env, cwd=project, capture_output=True, text=True)
    if coverage == "none":
        assert result.returncode == 0, result.stdout + result.stderr
        assert "Skipping unsupported cell 123U_456R" in result.stdout
        assert not submitted.exists()
        assert not (tmp_path / "orbit-arguments").exists()
        report = json.loads((task / "sequence-plan.json").read_text())
        assert report["plans"] == [] and report["excluded_cells"] == ["123U_456R"]
        return
    if dry_run == "yes":
        assert result.returncode == 0, result.stdout + result.stderr
        assert not (tmp_path / "orbit-arguments").exists()
        assert not submitted.exists()
        assert not (task / "02-GSLC").exists()
        return
    orbit_args = (tmp_path / "orbit-arguments").read_text().splitlines()
    assert ("--download" in orbit_args) == (orbit_download == "yes")
    assert set(orbit_args[-count:]) == set(inputs)
    if orbit_status:
        assert result.returncode != 0
        assert not submitted.exists()
        return
    assert result.returncode == 0, result.stdout + result.stderr
    jobs = [Path(p) for p in submitted.read_text().splitlines()]
    assert len(jobs) == count + expected_pairs
    assert all("#PBS -r n" in p.read_text().splitlines() for p in jobs)
    acquisitions = [p for p in jobs if "acquisitions" in p.parts]
    assert len(acquisitions) == count
    assert all("export ACQUISITION_SWATH=IW2" in p.read_text() for p in acquisitions)
    frozen = json.loads((task / "sequence-plan.json").read_text())
    assert len(frozen["plans"][0]["products"]) == count
    assert frozen["plans"][0]["swath"] == "IW2"
    assert len(frozen["plans"][0]["edges"]) == expected_pairs
