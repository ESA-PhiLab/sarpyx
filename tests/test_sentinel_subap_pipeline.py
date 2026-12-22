from __future__ import annotations

import importlib.util
import re
import sys
import types
import xml.etree.ElementTree as ET
from pathlib import Path

import pandas as pd
import pytest

from sarpyx.cli import worldsar as worldsar_module
from sarpyx.pipelines.single_product import s1_tops
from sarpyx.snapflow import tiling_runtime as tiling_runtime_mod
from sarpyx.snapflow.reports import create_merged_tile_database_from_groups, delete_swath_tile_databases

REPO_ROOT = Path(__file__).resolve().parents[1]


def _load_module_from_path(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    assert spec is not None and spec.loader is not None
    spec.loader.exec_module(module)
    return module


ENGINE_MOD = _load_module_from_path("_engine_for_tests", REPO_ROOT / "sarpyx" / "snapflow" / "engine.py")
DIM_UPDATER_MOD = _load_module_from_path(
    "_dim_updater_for_tests",
    REPO_ROOT / "sarpyx" / "snapflow" / "dim_updater.py",
)
WKT_UTILS_MOD = _load_module_from_path("_wkt_utils_for_tests", REPO_ROOT / "sarpyx" / "utils" / "wkt_utils.py")
GPT = ENGINE_MOD.GPT
update_dim_add_bands_from_data_dir = DIM_UPDATER_MOD.update_dim_add_bands_from_data_dir
sentinel1_swath_wkt_extractor_safe = WKT_UTILS_MOD.sentinel1_swath_wkt_extractor_safe

_apply_sentinel_orbit_file = worldsar_module._apply_sentinel_orbit_file
_sentinel_post_chain = worldsar_module._sentinel_post_chain
pipeline_sentinel = worldsar_module.pipeline_sentinel
_resolve_tiling_wkt = worldsar_module._resolve_tiling_wkt
_run_tops_swath_tiling = worldsar_module._run_tops_swath_tiling
merge_iq_into_pdec = worldsar_module.merge_iq_into_pdec


def _touch(path: Path, text: str = "placeholder") -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")
    return path


def _write_envi_stub(data_dir: Path, band_name: str) -> None:
    (data_dir / f"{band_name}.hdr").write_text(
        "\n".join(
            [
                "ENVI",
                "samples = 4",
                "lines = 4",
                "bands = 1",
                "header offset = 0",
                "file type = ENVI Standard",
                "data type = 4",
                "interleave = bsq",
                "byte order = 1",
                f"band names = {{ {band_name} }}",
                "",
            ]
        ),
        encoding="utf-8",
    )
    (data_dir / f"{band_name}.img").write_bytes(b"")


def _write_safe_annotation(
    safe_dir: Path,
    filename: str,
    points: list[tuple[float, float]],
) -> Path:
    annotation_dir = safe_dir / "annotation"
    annotation_dir.mkdir(parents=True, exist_ok=True)
    xml_path = annotation_dir / filename
    body = "".join(
        f"""
        <geolocationGridPoint>
          <latitude>{lat}</latitude>
          <longitude>{lon}</longitude>
        </geolocationGridPoint>
        """
        for lon, lat in points
    )
    xml_path.write_text(
        f"""<?xml version="1.0" encoding="UTF-8"?>
<product>
  <geolocationGrid>
    <geolocationGridPointList>
      {body}
    </geolocationGridPointList>
  </geolocationGrid>
</product>
""",
        encoding="utf-8",
    )
    return xml_path


def _write_minimal_dim(dim_path: Path) -> None:
    xml = """<?xml version="1.0" encoding="UTF-8"?>
<Dimap_Document>
  <RasterDataNode>
    <Coordinate_Reference_System>
      <NAME>EPSG:4326</NAME>
    </Coordinate_Reference_System>
    <Geoposition>
      <ULXMAP>0.0</ULXMAP>
      <ULYMAP>0.0</ULYMAP>
      <XDIM>10.0</XDIM>
      <YDIM>-10.0</YDIM>
    </Geoposition>
    <Raster_Dimensions>
      <NCOLS>4</NCOLS>
      <NROWS>4</NROWS>
      <NBANDS>4</NBANDS>
    </Raster_Dimensions>
  </RasterDataNode>
  <Image_Interpretation>
    <Spectral_Band_Info>
      <BAND_INDEX>0</BAND_INDEX>
      <BAND_NAME>i_IW1_VV</BAND_NAME>
      <BAND_DESCRIPTION>Real part (VV)</BAND_DESCRIPTION>
      <BAND_UNIT>real</BAND_UNIT>
    </Spectral_Band_Info>
    <Spectral_Band_Info>
      <BAND_INDEX>1</BAND_INDEX>
      <BAND_NAME>q_IW1_VV</BAND_NAME>
      <BAND_DESCRIPTION>Imag part (VV)</BAND_DESCRIPTION>
      <BAND_UNIT>imag</BAND_UNIT>
    </Spectral_Band_Info>
    <Spectral_Band_Info>
      <BAND_INDEX>2</BAND_INDEX>
      <BAND_NAME>Intensity_IW1_VV</BAND_NAME>
      <BAND_DESCRIPTION>Intensity (VV)</BAND_DESCRIPTION>
      <BAND_UNIT>intensity</BAND_UNIT>
      <EXPRESSION>i_IW1_VV == 0.0 ? 0.0 : i_IW1_VV * i_IW1_VV + q_IW1_VV * q_IW1_VV</EXPRESSION>
    </Spectral_Band_Info>
    <Spectral_Band_Info>
      <BAND_INDEX>3</BAND_INDEX>
      <BAND_NAME>derampDemodPhase</BAND_NAME>
      <BAND_DESCRIPTION>Auxiliary</BAND_DESCRIPTION>
      <BAND_UNIT>radian</BAND_UNIT>
    </Spectral_Band_Info>
  </Image_Interpretation>
  <Data_Access>
    <Data_File>
      <BAND_INDEX>0</BAND_INDEX>
      <DATA_FILE_PATH href="./case.data/i_IW1_VV.hdr" />
    </Data_File>
  </Data_Access>
  <MDElem name="Abstracted_Metadata">
    <MDElem name="Band_IW1_VV">
      <MDATTR name="polarization">VV</MDATTR>
      <MDATTR name="band_names">i_IW1_VV,q_IW1_VV</MDATTR>
    </MDElem>
  </MDElem>
</Dimap_Document>
"""
    dim_path.write_text(xml, encoding="utf-8")


def _spectral_band_map(root: ET.Element) -> dict[str, ET.Element]:
    return {
        (sbi.findtext("BAND_NAME") or "").strip(): sbi
        for sbi in root.findall(".//Image_Interpretation/Spectral_Band_Info")
    }


def _wkt_bounds(wkt: str) -> tuple[float, float, float, float]:
    values = [float(value) for value in re.findall(r"-?\d+(?:\.\d+)?", wkt)]
    coords = list(zip(values[0::2], values[1::2], strict=True))
    xs = [x for x, _ in coords]
    ys = [y for _, y in coords]
    return min(xs), min(ys), max(xs), max(ys)


def test_gpt_do_subaps_forwards_update_dim(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    product = _touch(tmp_path / "input.dim")
    safe = _touch(tmp_path / "input.SAFE")
    captured: dict[str, object] = {}

    def fake_do_subaps(**kwargs):
        captured.update(kwargs)

    fake_sarpyx = types.ModuleType("sarpyx")
    fake_processor = types.ModuleType("sarpyx.processor")
    fake_core = types.ModuleType("sarpyx.processor.core")
    fake_subap = types.ModuleType("sarpyx.processor.core.subaperture_full_img")
    fake_subap.do_subaps = fake_do_subaps
    fake_core.subaperture_full_img = fake_subap
    fake_processor.core = fake_core
    fake_sarpyx.processor = fake_processor

    monkeypatch.setitem(sys.modules, "sarpyx", fake_sarpyx)
    monkeypatch.setitem(sys.modules, "sarpyx.processor", fake_processor)
    monkeypatch.setitem(sys.modules, "sarpyx.processor.core", fake_core)
    monkeypatch.setitem(sys.modules, "sarpyx.processor.core.subaperture_full_img", fake_subap)

    gpt = GPT(product=product, outdir=tmp_path / "out", gpt_path="/tmp/fake-gpt")
    result = gpt.do_subaps(dim_path=product, safe_path=safe, update_dim=False, chunk_cols=128)

    assert result == product
    assert captured["dim_path"] == str(product)
    assert captured["safe_path"] == str(safe)
    assert captured["update_dim"] is False
    assert captured["chunk_cols"] == 128


def test_worldsar_parser_accepts_sentinel_subaps_alias():
    from sarpyx.cli.worldsar import create_parser

    args = create_parser().parse_args(
        [
            "--input",
            "input.SAFE",
            "--output",
            "out",
            "--sentinel-subaps",
            "5",
        ]
    )

    assert args.sentinel_subap_decompositions == [5]


def test_sentinel_post_chain_fails_fast_before_merge_and_tc(tmp_path: Path):
    merge_called = False

    class FakeOp:
        def __init__(self):
            self.prod_path = tmp_path / "initial.dim"
            self.do_subaps_kwargs: dict[str, object] | None = None
            self.tc_called = False

        def ApplyOrbitFile(self, **_kwargs):
            return str(tmp_path / "orb.dim")

        def Calibration(self, **_kwargs):
            return str(tmp_path / "cal.dim")

        def TopsarDerampDemod(self):
            return str(tmp_path / "deramp.dim")

        def Deburst(self):
            self.prod_path = tmp_path / "deb.dim"
            return str(self.prod_path)

        def do_subaps(self, **kwargs):
            self.do_subaps_kwargs = kwargs

        def polarimetric_decomposition(self, **_kwargs):
            return None

        def TerrainCorrection(self, **_kwargs):
            self.tc_called = True
            return str(tmp_path / "tc.dim")

        def last_error_summary(self):
            return "forced pdec failure"

    def fake_merge(**_kwargs):
        nonlocal merge_called
        merge_called = True

    _sentinel_post_chain.__globals__["merge_iq_into_pdec"] = fake_merge

    op = FakeOp()
    with pytest.raises(RuntimeError, match="Polarimetric decomposition failed: forced pdec failure"):
        _sentinel_post_chain(op=op, product_path=str(tmp_path / "input.SAFE"))

    assert op.do_subaps_kwargs is not None
    assert op.do_subaps_kwargs["update_dim"] is False
    assert merge_called is False
    assert op.tc_called is False


def test_sentinel_post_chain_fails_fast_on_deburst_before_subaps(tmp_path: Path):
    merge_called = False

    class FakeOp:
        def __init__(self):
            self.prod_path = tmp_path / "initial.dim"
            self.do_subaps_called = False
            self.tc_called = False

        def ApplyOrbitFile(self, **_kwargs):
            self.prod_path = tmp_path / "orb.dim"
            return str(self.prod_path)

        def Calibration(self, **_kwargs):
            self.prod_path = tmp_path / "cal.dim"
            return str(self.prod_path)

        def TopsarDerampDemod(self):
            self.prod_path = tmp_path / "deramp.dim"
            return str(self.prod_path)

        def Deburst(self):
            return None

        def do_subaps(self, **_kwargs):
            self.do_subaps_called = True

        def polarimetric_decomposition(self, **_kwargs):
            return str(tmp_path / "pdec.dim")

        def TerrainCorrection(self, **_kwargs):
            self.tc_called = True
            return str(tmp_path / "tc.dim")

        def last_error_summary(self):
            return "forced deburst failure"

    def fake_merge(**_kwargs):
        nonlocal merge_called
        merge_called = True

    _sentinel_post_chain.__globals__["merge_iq_into_pdec"] = fake_merge

    op = FakeOp()
    with pytest.raises(RuntimeError, match="TOPSAR-Deburst failed: forced deburst failure"):
        _sentinel_post_chain(op=op, product_path=str(tmp_path / "input.SAFE"))

    assert op.do_subaps_called is False
    assert merge_called is False
    assert op.tc_called is False


def test_pipeline_sentinel_strip_uses_update_dim_false_and_real_pdec_path(
    tmp_path: Path,
):
    merge_calls: list[dict[str, object]] = []

    class FakeOp:
        def __init__(self):
            self.prod_path = tmp_path / "input.dim"
            self.do_subaps_kwargs: dict[str, object] | None = None

        def ApplyOrbitFile(self, **_kwargs):
            self.prod_path = tmp_path / "orb.dim"
            return str(self.prod_path)

        def Calibration(self, **_kwargs):
            self.prod_path = tmp_path / "cal.dim"
            return str(self.prod_path)

        def do_subaps(self, **kwargs):
            self.do_subaps_kwargs = kwargs

        def polarimetric_decomposition(self, **_kwargs):
            self.prod_path = tmp_path / "pdec.dim"
            return str(self.prod_path)

        def TerrainCorrection(self, **_kwargs):
            self.prod_path = tmp_path / "tc.dim"
            return str(self.prod_path)

        def last_error_summary(self):
            return "unused"

    fake_op = FakeOp()

    def fake_create_gpt_operator(*_args, **_kwargs):
        return fake_op

    def fake_merge(**kwargs):
        merge_calls.append(kwargs)

    pipeline_sentinel.__globals__["_create_gpt_operator"] = fake_create_gpt_operator
    pipeline_sentinel.__globals__["merge_iq_into_pdec"] = fake_merge
    pipeline_sentinel.__globals__["_sentinel_post_chain"] = _sentinel_post_chain

    result = pipeline_sentinel(
        product_path=str(tmp_path / "input.SAFE"),
        output_dir=tmp_path / "out",
        is_TOPS=False,
    )

    assert Path(result) == tmp_path / "tc.dim"
    assert fake_op.do_subaps_kwargs is not None
    assert fake_op.do_subaps_kwargs["update_dim"] is False
    assert fake_op.do_subaps_kwargs["n_decompositions"] == [3]
    assert len(merge_calls) == 1
    assert Path(merge_calls[0]["src_dim"]) == tmp_path / "cal.dim"
    assert Path(merge_calls[0]["pdec_dim"]) == tmp_path / "pdec.dim"
    assert merge_calls[0]["is_tops"] is False
    assert merge_calls[0]["overwrite_copied_files"] is False
    assert merge_calls[0]["backup"] is False


def test_pipeline_sentinel_strip_forwards_requested_subap_decomposition(
    tmp_path: Path,
):
    class FakeOp:
        def __init__(self):
            self.prod_path = tmp_path / "input.dim"
            self.do_subaps_kwargs: dict[str, object] | None = None

        def ApplyOrbitFile(self, **_kwargs):
            self.prod_path = tmp_path / "orb.dim"
            return str(self.prod_path)

        def Calibration(self, **_kwargs):
            self.prod_path = tmp_path / "cal.dim"
            return str(self.prod_path)

        def do_subaps(self, **kwargs):
            self.do_subaps_kwargs = kwargs

        def polarimetric_decomposition(self, **_kwargs):
            self.prod_path = tmp_path / "pdec.dim"
            return str(self.prod_path)

        def TerrainCorrection(self, **_kwargs):
            self.prod_path = tmp_path / "tc.dim"
            return str(self.prod_path)

        def last_error_summary(self):
            return "unused"

    fake_op = FakeOp()

    def fake_create_gpt_operator(*_args, **_kwargs):
        return fake_op

    pipeline_sentinel.__globals__["_create_gpt_operator"] = fake_create_gpt_operator
    pipeline_sentinel.__globals__["merge_iq_into_pdec"] = lambda **_kwargs: None
    pipeline_sentinel.__globals__["_sentinel_post_chain"] = _sentinel_post_chain

    pipeline_sentinel(
        product_path=str(tmp_path / "input.SAFE"),
        output_dir=tmp_path / "out",
        is_TOPS=False,
        sentinel_subap_decompositions=[5],
    )

    assert fake_op.do_subaps_kwargs is not None
    assert fake_op.do_subaps_kwargs["n_decompositions"] == [5]


@pytest.fixture
def stub_tops_tc_inventory(monkeypatch):
    # The fake SNAP operators in these tests do not emit a real DIMAP product.
    monkeypatch.setattr("sarpyx.snapflow.runtime.tops_complex_tc_band_names",
                        lambda _path: ["i_IW2_VV", "q_IW2_VV"])


@pytest.mark.usefixtures("stub_tops_tc_inventory")
def test_sentinel_post_chain_forwards_requested_subap_decomposition(tmp_path: Path):
    class FakeOp:
        def __init__(self):
            self.prod_path = tmp_path / "initial.dim"
            self.do_subaps_kwargs: dict[str, object] | None = None

        def ApplyOrbitFile(self, **_kwargs):
            return str(tmp_path / "orb.dim")

        def Calibration(self, **_kwargs):
            return str(tmp_path / "cal.dim")

        def TopsarDerampDemod(self):
            return str(tmp_path / "deramp.dim")

        def Deburst(self):
            self.prod_path = tmp_path / "deb.dim"
            return str(self.prod_path)

        def do_subaps(self, **kwargs):
            self.do_subaps_kwargs = kwargs

        def polarimetric_decomposition(self, **_kwargs):
            return str(tmp_path / "pdec.dim")

        def TerrainCorrection(self, **_kwargs):
            self.prod_path = tmp_path / "tc.dim"
            return str(self.prod_path)

        def last_error_summary(self):
            return "unused"

    _sentinel_post_chain.__globals__["merge_iq_into_pdec"] = lambda **_kwargs: None

    op = FakeOp()
    _sentinel_post_chain(
        op=op,
        product_path=str(tmp_path / "input.SAFE"),
        sentinel_subap_decompositions=[5],
    )

    assert op.do_subaps_kwargs is not None
    assert op.do_subaps_kwargs["n_decompositions"] == [5]


@pytest.mark.usefixtures("stub_tops_tc_inventory")
def test_sentinel_post_chain_continues_on_offline_orbit_download_failure(tmp_path: Path):
    merge_calls: list[dict[str, object]] = []

    class FakeOp:
        def __init__(self):
            self.prod_path = tmp_path / "initial.dim"
            self.apply_orbit_kwargs: dict[str, object] | None = None

        def ApplyOrbitFile(self, **kwargs):
            self.apply_orbit_kwargs = kwargs
            return None

        def Calibration(self, **_kwargs):
            self.prod_path = tmp_path / "cal.dim"
            return str(self.prod_path)

        def TopsarDerampDemod(self):
            self.prod_path = tmp_path / "deramp.dim"
            return str(self.prod_path)

        def Deburst(self):
            self.prod_path = tmp_path / "deb.dim"
            return str(self.prod_path)

        def do_subaps(self, **_kwargs):
            return None

        def polarimetric_decomposition(self, **_kwargs):
            self.prod_path = tmp_path / "pdec.dim"
            return str(self.prod_path)

        def TerrainCorrection(self, **_kwargs):
            self.prod_path = tmp_path / "tc.dim"
            return str(self.prod_path)

        def last_error_summary(self):
            return (
                "returncode=1; stderr=WARNING: OrbitFileScraper: Unable to connect to "
                "http://step.esa.int/auxdata/orbits/Sentinel-1/POEORB/S1C/2026/01/: Network is unreachable "
                "WARNING: ApplyOrbitFileOp: No valid orbit file found "
                "Orbit files may be downloaded from Copernicus Dataspaces"
            )

    def fake_merge(**kwargs):
        merge_calls.append(kwargs)

    _sentinel_post_chain.__globals__["merge_iq_into_pdec"] = fake_merge

    op = FakeOp()
    result = _sentinel_post_chain(op=op, product_path=str(tmp_path / "input.SAFE"))

    assert Path(result) == tmp_path / "tc.dim"
    assert op.apply_orbit_kwargs == {
        "orbit_type": "Sentinel Precise (Auto Download)",
        "continue_on_fail": False,
    }
    assert len(merge_calls) == 1
    assert Path(merge_calls[0]["src_dim"]) == tmp_path / "deb.dim"


def test_sentinel_post_chain_raises_on_nonrecoverable_orbit_failure(tmp_path: Path):
    class FakeOp:
        def __init__(self):
            self.prod_path = tmp_path / "initial.dim"

        def ApplyOrbitFile(self, **_kwargs):
            return None

        def Calibration(self, **_kwargs):
            raise AssertionError("Calibration should not be called")

        def last_error_summary(self):
            return "forced orbit failure"

    with pytest.raises(RuntimeError, match="Apply-Orbit-File failed: forced orbit failure"):
        _sentinel_post_chain(op=FakeOp(), product_path=str(tmp_path / "input.SAFE"))


def test_pipeline_sentinel_strip_forwards_orbit_settings(tmp_path: Path):
    merge_calls: list[dict[str, object]] = []

    class FakeOp:
        def __init__(self):
            self.prod_path = tmp_path / "input.dim"
            self.apply_orbit_kwargs: dict[str, object] | None = None

        def ApplyOrbitFile(self, **kwargs):
            self.apply_orbit_kwargs = kwargs
            self.prod_path = tmp_path / "orb.dim"
            return str(self.prod_path)

        def Calibration(self, **_kwargs):
            self.prod_path = tmp_path / "cal.dim"
            return str(self.prod_path)

        def do_subaps(self, **_kwargs):
            return None

        def polarimetric_decomposition(self, **_kwargs):
            self.prod_path = tmp_path / "pdec.dim"
            return str(self.prod_path)

        def TerrainCorrection(self, **_kwargs):
            self.prod_path = tmp_path / "tc.dim"
            return str(self.prod_path)

        def last_error_summary(self):
            return "unused"

    fake_op = FakeOp()

    def fake_create_gpt_operator(*_args, **_kwargs):
        return fake_op

    def fake_merge(**kwargs):
        merge_calls.append(kwargs)

    pipeline_sentinel.__globals__["_create_gpt_operator"] = fake_create_gpt_operator
    pipeline_sentinel.__globals__["merge_iq_into_pdec"] = fake_merge
    pipeline_sentinel.__globals__["_sentinel_post_chain"] = _sentinel_post_chain

    result = pipeline_sentinel(
        product_path=str(tmp_path / "input.SAFE"),
        output_dir=tmp_path / "out",
        is_TOPS=False,
        orbit_type="Sentinel Restituted (Auto Download)",
        orbit_continue_on_fail=True,
    )

    assert Path(result) == tmp_path / "tc.dim"
    assert fake_op.apply_orbit_kwargs == {
        "orbit_type": "Sentinel Restituted (Auto Download)",
        "continue_on_fail": True,
    }
    assert len(merge_calls) == 1


def test_merge_iq_into_pdec_rejects_same_dim_product(tmp_path: Path):
    dim_path = _touch(tmp_path / "same.dim")

    with pytest.raises(ValueError, match="resolve to the same DIM product"):
        merge_iq_into_pdec(
            src_dim=str(dim_path),
            pdec_dim=str(dim_path),
            is_tops=True,
        )


def test_update_dim_add_bands_from_data_dir_backfills_geocoding_and_sa_expressions(tmp_path: Path):
    dim_path = tmp_path / "case.dim"
    data_dir = tmp_path / "case.data"
    data_dir.mkdir()

    _write_minimal_dim(dim_path)
    for band_name in (
        "i_IW1_VV",
        "q_IW1_VV",
        "i_IW1_VV_SA1",
        "q_IW1_VV_SA1",
        "i_IW1_VV_SA2",
        "q_IW1_VV_SA2",
    ):
        _write_envi_stub(data_dir, band_name)

    update_dim_add_bands_from_data_dir(str(dim_path), verbose=False)

    root = ET.parse(dim_path).getroot()
    sbis = _spectral_band_map(root)
    geo_band_indices = {
        int(geo.findtext("BAND_INDEX"))
        for geo in root.findall(".//Geoposition")
        if geo.findtext("BAND_INDEX") is not None
    }
    sbi_band_indices = {
        int(sbi.findtext("BAND_INDEX"))
        for sbi in root.findall(".//Image_Interpretation/Spectral_Band_Info")
    }

    assert "Intensity_IW1_VV_SA1" in sbis
    assert "Intensity_IW1_VV_SA2" in sbis
    assert sbis["Intensity_IW1_VV_SA1"].findtext("EXPRESSION") == (
        "i_IW1_VV_SA1 == 0.0 ? 0.0 : i_IW1_VV_SA1 * i_IW1_VV_SA1 + q_IW1_VV_SA1 * q_IW1_VV_SA1"
    )
    assert sbis["Intensity_IW1_VV_SA2"].findtext("EXPRESSION") == (
        "i_IW1_VV_SA2 == 0.0 ? 0.0 : i_IW1_VV_SA2 * i_IW1_VV_SA2 + q_IW1_VV_SA2 * q_IW1_VV_SA2"
    )
    assert sbi_band_indices.issubset(geo_band_indices)


def test_sentinel1_swath_wkt_extractor_safe_reads_annotation_geolocation_points(tmp_path: Path):
    safe_dir = tmp_path / "product.SAFE"
    _write_safe_annotation(
        safe_dir,
        "s1-test-iw1-vv-001.xml",
        [
            (12.0, 46.0),
            (12.4, 46.0),
            (12.4, 45.6),
            (12.0, 45.6),
        ],
    )

    assert _wkt_bounds(sentinel1_swath_wkt_extractor_safe(safe_dir, "IW1")) == pytest.approx(
        (12.0, 45.6, 12.4, 46.0)
    )


def test_resolve_tiling_wkt_prefers_swath_dim_footprint_and_falls_back(tmp_path: Path):
    safe_dir = tmp_path / "product.SAFE"
    swath_product = tmp_path / "iw1.dim"
    swath_product.write_text("placeholder", encoding="utf-8")

    _resolve_tiling_wkt.__globals__["sentinel1_swath_wkt_extractor_safe"] = lambda *_args, **_kwargs: "POLYGON ((1 1, 1 2, 2 2, 2 1, 1 1))"
    assert _resolve_tiling_wkt("FULL_WKT", safe_dir, swath_product, "S1TOPS", swath="IW1") == "POLYGON ((1 1, 1 2, 2 2, 2 1, 1 1))"

    _resolve_tiling_wkt.__globals__["sentinel1_swath_wkt_extractor_safe"] = lambda *_args, **_kwargs: None
    assert _resolve_tiling_wkt("FULL_WKT", safe_dir, swath_product, "S1TOPS", swath="IW1") == "FULL_WKT"
    assert _resolve_tiling_wkt("FULL_WKT", safe_dir, swath_product, "S1TOPS") == "FULL_WKT"
    assert _resolve_tiling_wkt("FULL_WKT", safe_dir, swath_product, "S1STRIP", swath="IW1") == "FULL_WKT"


def test_run_tops_swath_tiling_uses_swath_specific_wkt(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    calls: list[tuple[str, Path]] = []
    db_calls: list[tuple[tuple[str, ...], str, str | None, Path | None]] = []
    merge_calls: list[tuple[tuple[tuple[str, ...], ...], Path, str]] = []
    delete_calls: list[tuple[Path, tuple[str, ...], str]] = []
    verify_calls: list[dict[str, object]] = []
    swath_products = {
        "IW1": _touch(tmp_path / "IW1.dim"),
        "IW2": _touch(tmp_path / "IW2.dim"),
    }

    def fake_resolve(full_wkt, source_product, swath_product, product_mode, swath=None):
        assert Path(source_product) == tmp_path / "source.SAFE"
        assert product_mode == "S1TOPS"
        assert swath in {"IW1", "IW2"}
        return f"WKT::{Path(swath_product).stem}"

    def fake_run_tiling(product_wkt, _grid_path, _source_product, intermediate_product, _cuts_outdir, _product_mode, **_kwargs):
        calls.append((product_wkt, Path(intermediate_product)))
        assert Path(_cuts_outdir) == tmp_path / "cuts" / "source.SAFE"
        assert _kwargs["direct_cuts_dir"] is True
        return {
            "name": Path(intermediate_product).stem,
            "cut_failed": False,
            "report_path": _cuts_outdir / "cut_report.json",
            "cuts_dir": _cuts_outdir,
        }

    def fake_validate_tile_group(_cuts_dir, tiling_result, swath_product, swath=None):
        assert tiling_result is not None
        return {
            "name": Path(swath_product).stem,
            "rows": [f"row::{swath}"],
            "results": [{"status": "success"}],
        }

    def fake_run_db_indexing(validation_rows, name, swath=None, cuts_outdir=None):
        db_calls.append((tuple(validation_rows), name, swath, Path(cuts_outdir) if cuts_outdir else None))

    def fake_merge_database(validation_groups, output_db_folder, output_name):
        merge_calls.append((tuple(tuple(group["rows"]) for group in validation_groups), Path(output_db_folder), output_name))

    def fake_delete_swath_databases(output_db_folder, swaths, output_name):
        delete_calls.append((Path(output_db_folder), tuple(swaths), output_name))

    def fake_verify(product_wkt, _grid_path, cuts_outdir, intermediate, swath_wkts=None):
        verify_calls.append(
            {
                "product_wkt": product_wkt,
                "cuts_outdir": Path(cuts_outdir),
                "intermediate_keys": sorted(intermediate),
                "swath_wkts": dict(swath_wkts or {}),
            }
        )

    monkeypatch.setattr(tiling_runtime_mod.config, "tiling", True)
    monkeypatch.setattr(tiling_runtime_mod.config, "db_indexing", True)
    monkeypatch.setattr(tiling_runtime_mod.config, "DB_DIR", None)
    monkeypatch.setattr(tiling_runtime_mod, "_resolve_tiling_wkt", fake_resolve)
    monkeypatch.setattr(tiling_runtime_mod, "_run_tiling", fake_run_tiling)
    monkeypatch.setattr(tiling_runtime_mod, "validate_worldsar_zarr_tile_group", fake_validate_tile_group)
    monkeypatch.setattr(tiling_runtime_mod, "_run_db_indexing", fake_run_db_indexing)
    monkeypatch.setattr(tiling_runtime_mod, "create_merged_tile_database_from_groups", fake_merge_database)
    monkeypatch.setattr(tiling_runtime_mod, "delete_swath_tile_databases", fake_delete_swath_databases)
    monkeypatch.setattr(tiling_runtime_mod, "_verify_tops_tile_coverage", fake_verify)
    monkeypatch.setattr(tiling_runtime_mod, "_write_h5_validation_report_pdf", lambda *_args, **_kwargs: None)
    monkeypatch.setattr(tiling_runtime_mod, "_write_tiling_manifest", lambda *_args, **_kwargs: None)

    _run_tops_swath_tiling(
        product_wkt="FULL_WKT",
        official_cells={"cell-a": {"fixture": True}},
        product_path=tmp_path / "source.SAFE",
        intermediate=swath_products,
        cuts_outdir=tmp_path / "cuts",
        product_mode="S1TOPS",
        gpt_kwargs={"gpt_memory": None, "gpt_parallelism": None, "gpt_timeout": None},
    )

    assert calls == [
        ("WKT::IW1", swath_products["IW1"]),
        ("WKT::IW2", swath_products["IW2"]),
    ]
    assert db_calls == [
        (("row::IW1",), "IW1", "IW1", tmp_path / "cuts" / "source.SAFE"),
        (("row::IW2",), "IW2", "IW2", tmp_path / "cuts" / "source.SAFE"),
    ]
    assert merge_calls == [
        ((("row::IW1",), ("row::IW2",)), tmp_path / "cuts" / "_db", "source.SAFE"),
    ]
    assert delete_calls == [
        (tmp_path / "cuts" / "_db", ("IW1", "IW2"), "source.SAFE"),
    ]
    assert verify_calls == []


def test_run_tops_swath_tiling_validates_existing_tiles_when_tiling_disabled(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    validate_calls: list[tuple[Path, Path, str | None, dict | None]] = []
    db_calls: list[tuple[tuple[str, ...], str, str | None, Path | None]] = []
    merge_calls: list[tuple[tuple[tuple[str, ...], ...], Path, str]] = []
    delete_calls: list[tuple[Path, tuple[str, ...], str]] = []
    swath_products = {
        "IW1": _touch(tmp_path / "IW1.dim"),
        "IW2": _touch(tmp_path / "IW2.dim"),
    }

    def fake_validate_tile_group(cuts_dir, swath_product, swath=None, tiling_result=None):
        validate_calls.append((Path(cuts_dir), Path(swath_product), swath, tiling_result))
        return {
            "name": Path(swath_product).stem,
            "rows": [f"row::{swath}"],
            "results": [{"status": "success"}],
        }

    def fake_run_db_indexing(validation_rows, name, swath=None, cuts_outdir=None):
        db_calls.append((tuple(validation_rows), name, swath, Path(cuts_outdir) if cuts_outdir else None))

    def fake_merge_database(validation_groups, output_db_folder, output_name):
        merge_calls.append((tuple(tuple(group["rows"]) for group in validation_groups), Path(output_db_folder), output_name))

    def fake_delete_swath_databases(output_db_folder, swaths, output_name):
        delete_calls.append((Path(output_db_folder), tuple(swaths), output_name))

    monkeypatch.setattr(tiling_runtime_mod.config, "tiling", False)
    monkeypatch.setattr(tiling_runtime_mod.config, "db_indexing", True)
    monkeypatch.setattr(tiling_runtime_mod.config, "DB_DIR", None)
    monkeypatch.setattr(tiling_runtime_mod, "_resolve_tiling_wkt", lambda full_wkt, *_args, **_kwargs: full_wkt)
    monkeypatch.setattr(tiling_runtime_mod, "_validate_tile_group", fake_validate_tile_group)
    monkeypatch.setattr(tiling_runtime_mod, "_run_db_indexing", fake_run_db_indexing)
    monkeypatch.setattr(tiling_runtime_mod, "create_merged_tile_database_from_groups", fake_merge_database)
    monkeypatch.setattr(tiling_runtime_mod, "delete_swath_tile_databases", fake_delete_swath_databases)
    monkeypatch.setattr(tiling_runtime_mod, "_write_h5_validation_report_pdf", lambda *_args, **_kwargs: None)
    monkeypatch.setattr(
        tiling_runtime_mod,
        "_run_tiling",
        lambda *_args, **_kwargs: (_ for _ in ()).throw(AssertionError("_run_tiling should not be called when tiling is disabled")),
    )

    _run_tops_swath_tiling(
        product_wkt="FULL_WKT",
        official_cells={"cell-a": {"fixture": True}},
        product_path=tmp_path / "source.SAFE",
        intermediate=swath_products,
        cuts_outdir=tmp_path / "cuts",
        product_mode="S1TOPS",
        gpt_kwargs={"gpt_memory": None, "gpt_parallelism": None, "gpt_timeout": None},
    )

    assert validate_calls == [
            (
                tmp_path / "cuts" / "source.SAFE",
                swath_products["IW1"],
                "IW1",
                {
                    "pre_tc_wkt": "FULL_WKT",
                    "post_tc_wkt": "FULL_WKT",
                    "source_wkt": "FULL_WKT",
                    "report_source_wkt": "FULL_WKT",
                },
            ),
            (
                tmp_path / "cuts" / "source.SAFE",
                swath_products["IW2"],
                "IW2",
                {
                    "pre_tc_wkt": "FULL_WKT",
                    "post_tc_wkt": "FULL_WKT",
                    "source_wkt": "FULL_WKT",
                    "report_source_wkt": "FULL_WKT",
                },
            ),
        ]
    assert db_calls == [
        (("row::IW1",), "IW1", "IW1", tmp_path / "cuts" / "source.SAFE"),
        (("row::IW2",), "IW2", "IW2", tmp_path / "cuts" / "source.SAFE"),
    ]
    assert merge_calls == [
        ((("row::IW1",), ("row::IW2",)), tmp_path / "cuts" / "_db", "source.SAFE"),
    ]
    assert delete_calls == [
        (tmp_path / "cuts" / "_db", ("IW1", "IW2"), "source.SAFE"),
    ]


def test_tiling_step_derives_wkt_when_metadata_has_no_product_wkt(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    calls = {}
    intermediate = tmp_path / "terrain_corrected.dim"

    class Ctx:
        original_product = tmp_path / "master.SAFE"
        gpt_kwargs = {"gpt_memory": None, "gpt_parallelism": None, "gpt_timeout": None, "gpt_cache_size": None}
        metadata = {
            "official_cells": {"cell-a": {"fixture": True}},
            "cuts_outdir": tmp_path / "cuts",
            "product_mode": "S1INSAR",
            "tile_writer": "zarr",
        }

    def fake_resolve(product_wkt, source_product, intermediate_product, product_mode, swath=None):
        calls["resolve"] = (product_wkt, Path(source_product), Path(intermediate_product), product_mode, swath)
        return "POLYGON ((10 45, 10.1 45, 10.1 44.9, 10 44.9, 10 45))"

    def fake_run_tiling(product_wkt, official_cells, source_product, intermediate_product, cuts_outdir, product_mode, **kwargs):
        calls["tiling"] = (product_wkt, official_cells, Path(source_product), Path(intermediate_product), Path(cuts_outdir), product_mode, kwargs)
        return {
            "name": "terrain_corrected",
            "cut_failed": False,
            "report_path": tmp_path / "cuts" / "cut_report.json",
            "cuts_dir": tmp_path / "cuts",
            "actual_tiles": ["tile-a"],
        }

    monkeypatch.setattr(tiling_runtime_mod.config, "tiling", True)
    monkeypatch.setattr(tiling_runtime_mod, "_resolve_tiling_wkt", fake_resolve)
    monkeypatch.setattr(tiling_runtime_mod, "_run_tiling", fake_run_tiling)
    monkeypatch.setattr(
        tiling_runtime_mod,
        "validate_worldsar_zarr_tile_group",
        lambda *_args, **_kwargs: {"name": "terrain_corrected", "rows": [], "results": [{"status": "success"}], "tile_writer": "zarr"},
    )
    monkeypatch.setattr(tiling_runtime_mod, "_write_h5_validation_report_pdf", lambda *_args, **_kwargs: None)
    monkeypatch.setattr(tiling_runtime_mod, "_write_tiling_manifest", lambda *_args, **_kwargs: None)

    result = tiling_runtime_mod.run_tiling_step(Ctx(), intermediate)

    expected_wkt = "POLYGON ((10 45, 10.1 45, 10.1 44.9, 10 44.9, 10 45))"
    assert calls["resolve"] == (None, tmp_path / "master.SAFE", intermediate, "S1INSAR", None)
    assert calls["tiling"][:6] == (
        expected_wkt,
        {"cell-a": {"fixture": True}},
        tmp_path / "master.SAFE",
        intermediate,
        tmp_path / "cuts",
        "S1INSAR",
    )
    assert result["tiling_result"]["pre_tc_wkt"] == expected_wkt
    assert result["tiling_result"]["post_tc_wkt"] == expected_wkt


def test_finalize_tops_tiling_merges_swath_db_rows_with_product_name(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    merge_calls: list[tuple[tuple[tuple[dict[str, str], ...], ...], Path, str]] = []
    delete_calls: list[tuple[Path, tuple[str, ...], str]] = []
    product_name = "S1A_IW_SLC__1SDV_20250217T170559_20250217T170626_057939_072642_A1AB.SAFE"
    swath_results = [
        {
            "name": product_name,
            "swath": "IW1",
            "swath_wkt": "WKT::IW1",
            "validation_group": {"rows": [{"ID": "tile-iw1", "swath": "IW1"}], "results": [{"status": "success"}], "tile_writer": "zarr"},
        },
        {
            "name": product_name,
            "swath": "IW2",
            "swath_wkt": "WKT::IW2",
            "validation_group": {"rows": [{"ID": "tile-iw2", "swath": "IW2"}], "results": [{"status": "success"}], "tile_writer": "zarr"},
        },
        {
            "name": product_name,
            "swath": "IW3",
            "swath_wkt": "WKT::IW3",
            "validation_group": {"rows": [{"ID": "tile-iw3", "swath": "IW3"}], "results": [{"status": "success"}], "tile_writer": "zarr"},
        },
    ]

    def fake_merge_database(validation_groups, output_db_folder, output_name):
        merge_calls.append((tuple(tuple(group["rows"]) for group in validation_groups), Path(output_db_folder), output_name))

    def fake_delete_swath_databases(output_db_folder, swaths, output_name):
        delete_calls.append((Path(output_db_folder), tuple(swaths), output_name))

    monkeypatch.setattr(tiling_runtime_mod.config, "db_indexing", True)
    monkeypatch.setattr(tiling_runtime_mod.config, "DB_DIR", None)
    monkeypatch.setattr(tiling_runtime_mod, "create_merged_tile_database_from_groups", fake_merge_database)
    monkeypatch.setattr(tiling_runtime_mod, "delete_swath_tile_databases", fake_delete_swath_databases)
    monkeypatch.setattr(tiling_runtime_mod, "_write_h5_validation_report_pdf", lambda *_args, **_kwargs: None)

    tiling_runtime_mod.finalize_tops_tiling(
        product_wkt="FULL_WKT",
        official_cells={"cell-a": {"fixture": True}},
        cuts_outdir=tmp_path / "cuts",
        swath_products={"IW1": tmp_path / "IW1.dim", "IW2": tmp_path / "IW2.dim", "IW3": tmp_path / "IW3.dim"},
        swath_results=swath_results,
        report_outdir=tmp_path / "pdfs",
        product_name=product_name,
    )

    assert merge_calls == [
        (
            (
                ({"ID": "tile-iw1", "swath": "IW1"},),
                ({"ID": "tile-iw2", "swath": "IW2"},),
                ({"ID": "tile-iw3", "swath": "IW3"},),
            ),
            tmp_path / "cuts" / "_db",
            product_name,
        )
    ]
    assert delete_calls == [
        (tmp_path / "cuts" / "_db", ("IW1", "IW2", "IW3"), product_name),
    ]


def test_merged_tops_database_uses_product_parquet_and_deletes_swath_files(tmp_path: Path):
    db_dir = tmp_path / "db"
    product_name = "S1A_IW_SLC__1SDV_20250217T170559_20250217T170626_057939_072642_A1AB.SAFE"
    validation_groups = [
        {"rows": [{"ID": "tile-iw1", "swath": "IW1"}]},
        {"rows": [{"ID": "tile-iw2", "swath": "IW2"}]},
        {"rows": [{"ID": "tile-iw3", "swath": "IW3"}]},
    ]
    for swath in ("IW1", "IW2", "IW3"):
        swath_file = db_dir / f"{swath}_{product_name}_core_metadata.parquet"
        swath_file.parent.mkdir(parents=True, exist_ok=True)
        pd.DataFrame([{"ID": f"tile-{swath.lower()}", "swath": swath}]).to_parquet(swath_file, index=False)

    create_merged_tile_database_from_groups(validation_groups, db_dir, product_name)
    delete_swath_tile_databases(db_dir, ("IW1", "IW2", "IW3"), product_name)

    merged_file = db_dir / f"{product_name}.parquet"
    assert merged_file.exists()
    assert not (db_dir / f"IW1_{product_name}_core_metadata.parquet").exists()
    assert not (db_dir / f"IW2_{product_name}_core_metadata.parquet").exists()
    assert not (db_dir / f"IW3_{product_name}_core_metadata.parquet").exists()
    assert pd.read_parquet(merged_file)["swath"].tolist() == ["IW1", "IW2", "IW3"]


def test_run_tops_swath_tiling_raises_on_validation_failure(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    swath_products = {"IW1": _touch(tmp_path / "IW1.dim")}

    def fake_run_tiling(*_args, **_kwargs):
        return {
            "name": "IW1",
            "cut_failed": False,
            "report_path": tmp_path / "cuts" / "cut_report.json",
            "cuts_dir": tmp_path / "cuts" / "IW1" / "IW1",
            "expected_tiles": ["tile-a"],
            "actual_tiles": ["tile-a"],
        }

    def fake_validate_tile_group(*_args, **_kwargs):
        return {
            "name": "IW1",
            "rows": [{"ID": "tile-a"}],
            "results": [{"status": "failed"}],
        }

    monkeypatch.setattr(tiling_runtime_mod.config, "tiling", True)
    monkeypatch.setattr(tiling_runtime_mod, "_resolve_tiling_wkt", lambda full_wkt, *_args, **_kwargs: full_wkt)
    monkeypatch.setattr(tiling_runtime_mod, "_run_tiling", fake_run_tiling)
    monkeypatch.setattr(tiling_runtime_mod, "validate_worldsar_zarr_tile_group", fake_validate_tile_group)
    monkeypatch.setattr(tiling_runtime_mod, "_run_db_indexing", lambda *_args, **_kwargs: None)
    monkeypatch.setattr(tiling_runtime_mod, "_write_h5_validation_report_pdf", lambda *_args, **_kwargs: None)
    monkeypatch.setattr(tiling_runtime_mod, "_write_tiling_manifest", lambda *_args, **_kwargs: None)

    with pytest.raises(RuntimeError, match="ZARR validation failed; report:"):
        _run_tops_swath_tiling(
            product_wkt="FULL_WKT",
            official_cells={"cell-a": {"fixture": True}},
            product_path=tmp_path / "source.SAFE",
            intermediate=swath_products,
            cuts_outdir=tmp_path / "cuts",
            product_mode="S1TOPS",
            gpt_kwargs={"gpt_memory": None, "gpt_parallelism": None, "gpt_timeout": None},
        )


def test_pipeline_sentinel_tops_raises_when_split_output_is_missing(tmp_path: Path):
    class FakeBaseOp:
        def __init__(self):
            self.prod_path = tmp_path / "input.dim"

    class FakeSwathOp:
        def __init__(self, outdir: Path):
            self.outdir = outdir
            self.prod_path = tmp_path / "input.dim"

        def TopsarSplit(self, **_kwargs):
            return str(self.outdir / "missing_split.dim")

        def last_error_summary(self):
            return "unused"

    def fake_create_gpt_operator(_product_path, output_dir, *_args, **_kwargs):
        if Path(output_dir) == tmp_path / "out":
            return FakeBaseOp()
        return FakeSwathOp(Path(output_dir))

    pipeline_sentinel.__globals__["Path"] = Path
    pipeline_sentinel.__globals__["_create_gpt_operator"] = fake_create_gpt_operator
    pipeline_sentinel.__globals__["_sentinel_post_chain"] = lambda *_args, **_kwargs: (_ for _ in ()).throw(AssertionError("_sentinel_post_chain should not run after a split failure"))

    with pytest.raises(FileNotFoundError, match="TOPSAR-Split output missing for IW1:"):
        pipeline_sentinel(
            product_path=str(tmp_path / "input.SAFE"),
            output_dir=tmp_path / "out",
            is_TOPS=True,
        )


@pytest.mark.usefixtures("stub_tops_tc_inventory")
def test_pipeline_sentinel_tops_can_limit_swath_and_burst(tmp_path: Path):
    split_calls: list[tuple[Path, dict[str, object]]] = []
    subap_calls: list[dict[str, object]] = []

    class FakeBaseOp:
        def __init__(self):
            self.prod_path = tmp_path / "input.dim"

    class FakeSwathOp:
        def __init__(self, outdir: Path):
            self.outdir = outdir
            self.prod_path = tmp_path / "input.dim"

        def TopsarSplit(self, **kwargs):
            split_calls.append((self.outdir, kwargs))
            split_path = self.outdir / "split.dim"
            split_path.parent.mkdir(parents=True, exist_ok=True)
            split_path.write_text("split", encoding="utf-8")
            self.prod_path = split_path
            return str(split_path)

        def ApplyOrbitFile(self, **_kwargs):
            self.prod_path = self.outdir / "orb.dim"
            return str(self.prod_path)

        def Calibration(self, **_kwargs):
            self.prod_path = self.outdir / "cal.dim"
            return str(self.prod_path)

        def TopsarDerampDemod(self):
            self.prod_path = self.outdir / "deramp.dim"
            return str(self.prod_path)

        def Deburst(self):
            self.prod_path = self.outdir / "deb.dim"
            return str(self.prod_path)

        def do_subaps(self, **kwargs):
            subap_calls.append(kwargs)
            return str(self.prod_path)

        def polarimetric_decomposition(self, **_kwargs):
            self.prod_path = self.outdir / "pdec.dim"
            return str(self.prod_path)

        def TerrainCorrection(self, **_kwargs):
            self.prod_path = self.outdir / "tc.dim"
            return str(self.prod_path)

        def last_error_summary(self):
            return "unused"

    def fake_create_gpt_operator(_product_path, output_dir, *_args, **_kwargs):
        if Path(output_dir) == tmp_path / "out":
            return FakeBaseOp()
        return FakeSwathOp(Path(output_dir))

    pipeline_sentinel.__globals__["Path"] = Path
    pipeline_sentinel.__globals__["_create_gpt_operator"] = fake_create_gpt_operator
    pipeline_sentinel.__globals__["merge_iq_into_pdec"] = lambda **_kwargs: None

    result = pipeline_sentinel(
        product_path=str(tmp_path / "input.SAFE"),
        output_dir=tmp_path / "out",
        is_TOPS=True,
        sentinel_swath="IW2",
        sentinel_first_burst=3,
        sentinel_last_burst=3,
    )

    assert list(result) == ["IW2"]
    assert result["IW2"] == tmp_path / "out" / "IW2" / "tc.dim"
    assert split_calls == [
        (
            tmp_path / "out" / "IW2",
            {
                "subswath": "IW2",
                "first_burst_index": 3,
                "last_burst_index": 3,
            },
        )
    ]
    assert subap_calls[0]["safe_path"] == str(tmp_path / "input.SAFE")


@pytest.mark.usefixtures("stub_tops_tc_inventory")
def test_pipeline_sentinel_tops_uses_recipe_swath_and_burst_defaults(tmp_path: Path):
    split_calls: list[tuple[Path, dict[str, object]]] = []

    class FakeBaseOp:
        def __init__(self):
            self.prod_path = tmp_path / "input.dim"

    class FakeSwathOp:
        def __init__(self, outdir: Path):
            self.outdir = outdir
            self.prod_path = tmp_path / "input.dim"

        def TopsarSplit(self, **kwargs):
            split_calls.append((self.outdir, kwargs))
            split_path = self.outdir / "split.dim"
            split_path.parent.mkdir(parents=True, exist_ok=True)
            split_path.write_text("split", encoding="utf-8")
            self.prod_path = split_path
            return str(split_path)

        def ApplyOrbitFile(self, **_kwargs):
            self.prod_path = self.outdir / "orb.dim"
            return str(self.prod_path)

        def Calibration(self, **_kwargs):
            self.prod_path = self.outdir / "cal.dim"
            return str(self.prod_path)

        def TopsarDerampDemod(self):
            self.prod_path = self.outdir / "deramp.dim"
            return str(self.prod_path)

        def Deburst(self):
            self.prod_path = self.outdir / "deb.dim"
            return str(self.prod_path)

        def do_subaps(self, **_kwargs):
            return str(self.prod_path)

        def polarimetric_decomposition(self, **_kwargs):
            self.prod_path = self.outdir / "pdec.dim"
            return str(self.prod_path)

        def TerrainCorrection(self, **_kwargs):
            self.prod_path = self.outdir / "tc.dim"
            return str(self.prod_path)

        def last_error_summary(self):
            return "unused"

    def fake_create_gpt_operator(_product_path, output_dir, *_args, **_kwargs):
        if Path(output_dir) == tmp_path / "out":
            return FakeBaseOp()
        return FakeSwathOp(Path(output_dir))

    pipeline_sentinel.__globals__["Path"] = Path
    pipeline_sentinel.__globals__["_create_gpt_operator"] = fake_create_gpt_operator
    pipeline_sentinel.__globals__["merge_iq_into_pdec"] = lambda **_kwargs: None

    result = pipeline_sentinel(
        product_path=str(tmp_path / "input.SAFE"),
        output_dir=tmp_path / "out",
        is_TOPS=True,
    )

    swath = s1_tops.DEFAULT_SWATH
    expected_swaths = (swath,) if swath else s1_tops.DEFAULT_SWATHS
    assert tuple(result) == expected_swaths
    assert split_calls == [
        (
            tmp_path / "out" / swath,
            {
                "subswath": swath,
                "first_burst_index": s1_tops.DEFAULT_FIRST_BURST,
                "last_burst_index": s1_tops.DEFAULT_LAST_BURST,
            },
        )
        for swath in expected_swaths
    ]
