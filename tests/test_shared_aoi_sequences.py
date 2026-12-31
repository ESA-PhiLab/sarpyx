"""AOI memberships share pixels; partial or time-incomplete cells are rejected."""
from copy import deepcopy
import json
from pathlib import Path
from xml.etree import ElementTree as ET

import numpy as np
import pytest
import zarr
from shapely.geometry import box

from sarpyx.snapflow.tile_selection import fully_covered_swath_cells
from sarpyx.utils.timeseries import find_assets, load_observation
from sarpyx.utils.timeseries_membership import coalesce_source_sequences, full_swath_sequences, plan_sequence
from sarpyx.utils.timeseries_publication import PublicationOptions, publish
from sarpyx.utils.timeseries_shared import allocate_sequence, create_shared_store
from test_timeseries_outputs import native
from test_timeseries_variable_lengths import AFFINE, fixture_grid, frozen_plan_payload, sequence


def other_aoi(plan):
    return plan_sequence(plan["products"], series_id="b", modality_id="S1_b",
                         cell_id=plan["cell_id"], swath=plan["swath"])


def test_shared_memberships_keep_one_physical_plan_and_all_dates():
    first = sequence(12)
    shared, = coalesce_source_sequences([first, other_aoi(first)])
    assert len(shared["products"]) == 12
    assert len(shared["edges"]) == 21
    assert shared["memberships"] == [
        {"series_id": "a", "modality_id": "S1_a"},
        {"series_id": "b", "modality_id": "S1_b"},
    ]


def test_incompatible_overlap_fails_instead_of_duplicating_pixels():
    first = sequence(2)
    other = other_aoi(first)
    other["products"].append(sequence(3)["products"][-1])
    with pytest.raises(ValueError, match="incompatible frozen sequences"):
        coalesce_source_sequences([first, other])
    other = other_aoi(first)
    other["products"][0]["time"] = first["products"][1]["time"]
    with pytest.raises(ValueError, match="Incompatible shared source products"):
        coalesce_source_sequences([first, other])


def test_allocator_reuses_physical_row_but_checks_geometry_and_frozen_plan(tmp_path):
    acq = create_shared_store(tmp_path / "acq.zarr", "acquisitions", 3, 4)
    pairs = create_shared_store(tmp_path / "pairs.zarr", "pairs", 3, 4)
    first = sequence(2)
    for plan in (first, other_aoi(first)):
        assert allocate_sequence(acq, pairs, plan, epsg=32633, transform=AFFINE) == 0
    assert acq["gslc"].shape[0] == pairs["interferogram"].shape[0] == 1
    with pytest.raises(ValueError, match="canonical geometry"):
        allocate_sequence(acq, pairs, other_aoi(first), epsg=32634, transform=AFFINE)
    changed = deepcopy(first)
    changed["products"] = changed["products"][:1]
    changed["edges"] = []
    with pytest.raises(ValueError, match="frozen source plan"):
        allocate_sequence(acq, pairs, changed, epsg=32633, transform=AFFINE)


def test_two_aoi_index_links_read_the_same_physical_raster(tmp_path, monkeypatch):
    plan = sequence(2)
    shared, = coalesce_source_sequences([plan, other_aoi(plan)])
    plan_path = tmp_path / "plan.json"
    plan_path.write_text(json.dumps(frozen_plan_payload(shared), default=lambda t: t.isoformat()))
    docs = [("manifest.safe", ET.fromstring("<product><mission>S1A</mission></product>"))]
    monkeypatch.setattr("sarpyx.utils.timeseries_publication.annotation_documents", lambda p: docs)
    monkeypatch.setattr("sarpyx.utils.timeseries_publication.processed_documents", lambda p: iter(docs))
    run = tmp_path / "run"
    native(run / "tiles/IW1/123U_456R.zarr")
    dataset = tmp_path / "dataset"
    publish(PublicationOptions(
        tiles=run / "tiles", run_dir=run, dataset=dataset, kind="acquisition",
        product=(Path(plan["products"][0]["product_name"]),), sequence_plan=plan_path,
    ))
    assets = find_assets(dataset, kind="acquisition")
    assert {row["series_id"] for row in assets} == {"a", "b"}
    assert len({(row["uri"], row["sequence_index"], row["step_index"]) for row in assets}) == 1
    group = zarr.open_group(str(dataset / "S1/acquisitions.zarr"), mode="r")
    assert group["gslc"].shape[0] == 1
    for row in assets:
        assert len(find_assets(dataset, series_id=row["series_id"])) == 1
        loaded = load_observation(dataset, row)
        assert loaded["sequence_index"] == 0
    bad = {**assets[0], "physical_series_id": "wrong"}
    with pytest.raises(ValueError, match="series identity"):
        load_observation(dataset, bad)
    pair_run = tmp_path / "pair-run"
    bands = native(pair_run / "tiles/IW1/123U_456R.zarr", pair=True)["bands"]
    for mode in ("topo", "defo"):
        bands.create_array(f"unwrapped_phase_{mode}_VV_01Jan2020_13Jan2020",
                           data=np.ones((3, 4), dtype=np.float32))
    publish(PublicationOptions(
        tiles=pair_run / "tiles", run_dir=pair_run, dataset=dataset, kind="pair",
        product=tuple(Path(row["product_name"]) for row in plan["products"]),
        sequence_plan=plan_path,
    ))
    pairs = find_assets(dataset, kind="pair")
    assert {row["series_id"] for row in pairs} == {"a", "b"}
    assert len({(row["sequence_index"], row["edge_index"]) for row in pairs}) == 1
    assert zarr.open_group(str(dataset / "S1/pairs.zarr"), mode="r")["interferogram"].shape[0] == 1
    assert all(load_observation(dataset, row)["edge_index"] == 0 for row in pairs)


def test_full_coverage_requires_one_common_swath_for_every_date(tmp_path, monkeypatch):
    base = sequence(12)
    plans = [{**deepcopy(base), "swath": swath} for swath in ("IW1", "IW2", "IW3")]
    paths = [tmp_path / row["product_name"] for row in base["products"]]
    for path in paths:
        path.mkdir()
    grids = {"123U_456R": fixture_grid()}
    monkeypatch.setattr(
        "sarpyx.snapflow.tile_selection.fully_covered_swath_cells",
        lambda product, swath, cells: set(cells) if swath in {"IW2", "IW3"} else set(),
    )
    kept, excluded = full_swath_sequences(plans, paths, grids)
    assert excluded == []
    assert len(kept) == 1 and kept[0]["swath"] == "IW2"
    assert len(kept[0]["products"]) == 12
    monkeypatch.setattr(
        "sarpyx.snapflow.tile_selection.fully_covered_swath_cells",
        lambda product, swath, cells: set(cells)
        if (swath == "IW1") == (product == paths[0]) else set(),
    )
    kept, excluded = full_swath_sequences(plans, paths, grids)
    assert kept == [] and excluded == ["123U_456R"]


def annotation(path, first="0 0 0 0 0 0 0 0 0 0", last="9 9 9 9 9 9 9 9 9 9"):
    directory = path / "annotation"
    directory.mkdir(parents=True, exist_ok=True)
    points = "".join(
        f"<geolocationGridPoint><line>{line}</line><pixel>{pixel}</pixel>"
        f"<azimuthTime>2020-01-01T00:00:0{line}</azimuthTime>"
        f"<longitude>{lon}</longitude><latitude>{lat}</latitude></geolocationGridPoint>"
        for line, pixel, lon, lat in ((0, 0, 14, 40), (0, 9, 16, 40),
                                     (9, 9, 16, 43), (9, 0, 14, 43))
    )
    (directory / "fixture-iw2-vv.xml").write_text(
        f"<product>{points}<linesPerBurst>10</linesPerBurst>"
        "<azimuthTimeInterval>1</azimuthTimeInterval><burst>"
        "<azimuthTime>2020-01-01T00:00:00</azimuthTime>"
        f"<firstValidSample>{first}</firstValidSample>"
        f"<lastValidSample>{last}</lastValidSample></burst></product>"
    )


def test_valid_sample_margins_not_nominal_hull_determine_coverage(tmp_path):
    path = tmp_path / "product.SAFE"
    annotation(path)
    grids = {"123U_456R": fixture_grid()}
    assert fully_covered_swath_cells(path, "IW2", grids) == set(grids)
    # Outer geolocation hull is unchanged, but valid range lies east of the cell.
    annotation(path, first="7 7 7 7 7 7 7 7 7 7")
    assert fully_covered_swath_cells(path, "IW2", grids) == set()


def test_partial_cells_and_missing_metadata_are_not_accepted(tmp_path):
    path = tmp_path / "product.SAFE"
    annotation(path)
    full = fixture_grid()
    from pyproj import Transformer
    x, y = Transformer.from_crs(4326, full.epsg, always_xy=True).transform(16, 41.5)
    # The cell straddles the swath's eastern boundary.
    partial = type(full).from_record({
        "grid_cell": "edge", "utm_crs": f"EPSG:{full.epsg}",
        "utm_footprint": box(x - 20, y - 20, x + 20, y + 20),
        "geotransform": [x - 20, 10, 0, y + 20, 0, -10],
    })
    assert fully_covered_swath_cells(path, "IW2", {"edge": partial}) == set()
    source = path / "annotation/fixture-iw2-vv.xml"
    source.write_text("<product/>")
    with pytest.raises(ValueError, match="geolocation"):
        fully_covered_swath_cells(path, "IW2", {"edge": partial})


def test_burst_overlap_uses_azimuth_time_not_image_line_offsets(tmp_path):
    path = tmp_path / "product.SAFE"
    annotation(path)
    source = path / "annotation/fixture-iw2-vv.xml"
    root = ET.fromstring(source.read_text())
    root.find("linesPerBurst").text = "6"
    root.remove(root.find("burst"))
    for start in ("00", "04"):
        burst = ET.SubElement(root, "burst")
        ET.SubElement(burst, "azimuthTime").text = f"2020-01-01T00:00:{start}"
        ET.SubElement(burst, "firstValidSample").text = "0 " * 6
        ET.SubElement(burst, "lastValidSample").text = "9 " * 6
    for point in root.findall("geolocationGridPoint"):
        if point.findtext("line") == "9":
            point.find("line").text = "12"
    source.write_text(ET.tostring(root, encoding="unicode"))
    assert fully_covered_swath_cells(path, "IW2", {"123U_456R": fixture_grid()}) == {"123U_456R"}


def test_missing_samples_and_polarization_disagreement_do_not_get_filled(tmp_path):
    path = tmp_path / "product.SAFE"
    grids = {"123U_456R": fixture_grid()}
    annotation(path, first="0 0 0 0 -1 -1 0 0 0 0", last="9 9 9 9 -1 -1 9 9 9 9")
    assert fully_covered_swath_cells(path, "IW2", grids) == set()
    annotation(path)
    vv = path / "annotation/fixture-iw2-vv.xml"
    root = ET.fromstring(vv.read_text())
    root.find(".//firstValidSample").text = "7 " * 10
    (vv.parent / "fixture-iw2-vh.xml").write_text(ET.tostring(root, encoding="unicode"))
    assert fully_covered_swath_cells(path, "IW2", grids) == set()


def test_coverage_requires_local_metadata(tmp_path):
    plan = sequence(1)
    with pytest.raises(FileNotFoundError, match="Coverage metadata"):
        full_swath_sequences([plan], [tmp_path / plan["products"][0]["product_name"]],
                             {"123U_456R": fixture_grid()})
