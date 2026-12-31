"""Offline tests for targeted orbit preparation; never contact ESA or run SNAP."""
from io import BytesIO
from pathlib import Path
import zipfile

import pytest

from sarpyx.utils import sentinel1_orbits as orbits


PRODUCT = "S1D_IW_SLC__1SDV_20261030T191722_20261030T191749_005249_009F8E_8BDC.SAFE"
ORBIT = "S1D_OPER_AUX_POEORB_OPOD_20261119T080000_V20261029T225942_20261031T005942.EOF.zip"


def product(tmp_path, name=PRODUCT, first="2026-10-30T19:17:22", last="2026-10-30T19:17:49"):
    path = tmp_path / name
    annotation = path / "annotation/test.xml"
    annotation.parent.mkdir(parents=True)
    annotation.write_text(
        f"<product><productFirstLineUtcTime>{first}</productFirstLineUtcTime>"
        f"<productLastLineUtcTime>{last}</productLastLineUtcTime></product>"
    )
    return path


def orbit_xml(first="2026-10-29T22:59:42", last="2026-10-31T00:59:42", mission="Sentinel-1D"):
    vectors = "".join(
        f"<OSV><UTC>UTC={time}</UTC><X>1</X><Y>2</Y><Z>3</Z>"
        "<VX>4</VX><VY>5</VY><VZ>6</VZ></OSV>" for time in (first, last)
    )
    return f"<Earth_Explorer_File><Mission>{mission}</Mission>{vectors}</Earth_Explorer_File>"


def archive(name=ORBIT, xml=None):
    buffer = BytesIO()
    with zipfile.ZipFile(buffer, "w") as output:
        output.writestr(zipfile.ZipInfo(Path(name).stem), orbit_xml() if xml is None else xml)
    return buffer.getvalue()


def cached(root, name=ORBIT, xml=None):
    path = root / "Sentinel-1/POEORB/S1D/2026/10" / name
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(archive(name, xml) if name.endswith(".zip") else (xml or orbit_xml()).encode())
    return path


@pytest.fixture(autouse=True)
def forbid_network(monkeypatch):
    def forbidden(*args, **kwargs):
        pytest.fail("Unexpected HTTP request")
    monkeypatch.setattr(orbits.request, "urlopen", forbidden)


@pytest.mark.parametrize("name", [ORBIT, ORBIT.removesuffix(".zip")])
def test_cached_orbit_is_reused_read_only(tmp_path, name):
    source = product(tmp_path)
    path = cached(tmp_path / "cache", name)
    before = path.read_bytes(), path.stat().st_mtime_ns
    assert orbits.prepare_orbits([source, source], tmp_path / "cache", download=True) == [path]
    assert (path.read_bytes(), path.stat().st_mtime_ns) == before


def test_missing_cache_fails_without_network_or_mutation(tmp_path):
    source = product(tmp_path)
    root = tmp_path / "cache"
    with pytest.raises(FileNotFoundError, match="--download"):
        orbits.prepare_orbits([source], root)
    assert not root.exists()


def test_download_is_targeted_and_reused(tmp_path, monkeypatch):
    source = product(tmp_path)
    wrong_satellite = ORBIT.replace("S1D_", "S1A_")
    wrong_interval = ORBIT.replace("20261029T225942_20261031T005942", "20261001T225942_20261003T005942")
    calls = []

    def fetch(url, timeout):
        calls.append(url)
        if url.endswith("/"):
            return BytesIO("".join(f'<a href="{name}">' for name in
                                   (wrong_satellite, wrong_interval, ORBIT)).encode())
        assert url.endswith("/" + ORBIT)
        return BytesIO(archive())

    monkeypatch.setattr(orbits.request, "urlopen", fetch)
    paths = orbits.prepare_orbits([source, source], tmp_path / "cache", download=True)
    assert paths[0].read_bytes() == archive()
    assert len(calls) == 2  # one monthly listing, one orbit; not a bulk mirror
    orbits.prepare_orbits([source], tmp_path / "cache")
    assert len(calls) == 2
    assert not list((tmp_path / "cache").rglob(".orbit-*"))


def test_month_boundary_uses_sensing_month_cache(tmp_path, monkeypatch):
    source = product(tmp_path, PRODUCT.replace("20261030T191722_20261030T191749",
                                             "20261101T000030_20261101T000050"),
                     first="2026-11-01T00:00:30", last="2026-11-01T00:00:50")
    name = ORBIT.replace("20261029T225942_20261031T005942", "20261031T225942_20261102T005942")
    data = archive(name, orbit_xml("2026-10-31T22:59:42", "2026-11-02T00:59:42"))

    def fetch(url, timeout):
        if url.endswith("/10/"):
            return BytesIO(f'<a href="{name}">'.encode())
        if url.endswith("/11/"):
            from urllib.error import HTTPError
            raise HTTPError(url, 404, "Not found", None, None)
        assert url.endswith("/" + name)
        return BytesIO(data)

    monkeypatch.setattr(orbits.request, "urlopen", fetch)
    path, = orbits.prepare_orbits([source], tmp_path / "cache", download=True)
    assert path.parent.parts[-3:] == ("S1D", "2026", "11")
    assert path.read_bytes() == data


def test_unavailable_orbit_fails(tmp_path, monkeypatch):
    source = product(tmp_path)
    monkeypatch.setattr(orbits.request, "urlopen", lambda *a, **k: BytesIO(b"<html/>"))
    with pytest.raises(FileNotFoundError, match="No published precise orbit"):
        orbits.prepare_orbits([source], tmp_path / "cache", download=True)
    assert not (tmp_path / "cache").exists()


def test_network_failure_propagates(tmp_path, monkeypatch):
    source = product(tmp_path)

    def fail(*args, **kwargs):
        raise OSError("network unavailable")

    monkeypatch.setattr(orbits.request, "urlopen", fail)
    with pytest.raises(OSError, match="network unavailable"):
        orbits.prepare_orbits([source], tmp_path / "cache", download=True)


@pytest.mark.parametrize("xml,error", [
    (orbit_xml(mission="Sentinel-1A"), "Wrong orbit satellite"),
    (orbit_xml("2026-10-30T19:17:22", "2026-10-30T19:17:49"), "do not cover"),
    (orbit_xml().replace("<X>1</X>", "<X>nan</X>"), "Nonfinite"),
])
def test_bad_cached_science_fails_without_repair(tmp_path, xml, error):
    source = product(tmp_path)
    path = cached(tmp_path / "cache", xml=xml)
    before = path.read_bytes()
    with pytest.raises(ValueError, match=error):
        orbits.prepare_orbits([source], tmp_path / "cache", download=True)
    assert path.read_bytes() == before


def test_corrupt_cached_archive_is_not_repaired(tmp_path):
    source = product(tmp_path)
    path = cached(tmp_path / "cache")
    path.write_bytes(b"corrupt")
    with pytest.raises(zipfile.BadZipFile):
        orbits.prepare_orbits([source], tmp_path / "cache", download=True)
    assert path.read_bytes() == b"corrupt"


def test_invalid_download_is_not_published(tmp_path, monkeypatch):
    source = product(tmp_path)
    root = tmp_path / "cache"

    def fetch(url, timeout):
        return BytesIO(f'<a href="{ORBIT}">'.encode() if url.endswith("/") else b"corrupt")

    monkeypatch.setattr(orbits.request, "urlopen", fetch)
    with pytest.raises(zipfile.BadZipFile):
        orbits.prepare_orbits([source], root, download=True)
    assert not list(root.rglob("*.EOF.zip"))
    assert not list(root.rglob(".orbit-*"))


def test_original_annotation_interval_is_required(tmp_path):
    source = product(tmp_path, first="2026-10-29T22:59:00")
    cached(tmp_path / "cache")
    with pytest.raises(FileNotFoundError, match="No cached precise orbit"):
        orbits.prepare_orbits([source], tmp_path / "cache")


def test_zipped_safe_and_command(tmp_path, capsys):
    source = product(tmp_path)
    zipped = source.with_suffix(".zip")
    with zipfile.ZipFile(zipped, "w") as output:
        output.write(source / "annotation/test.xml", source.name + "/annotation/test.xml")
    cached(tmp_path / "cache")
    orbits.main(["--orbit-root", str(tmp_path / "cache"), str(zipped)])
    assert "1 products, 1 orbit files" in capsys.readouterr().out
    with pytest.raises(FileNotFoundError):
        orbits.main(["--orbit-root", str(tmp_path / "missing"), str(zipped)])


def test_missing_annotations_fail(tmp_path):
    source = tmp_path / PRODUCT
    source.mkdir()
    with pytest.raises(ValueError, match="No Sentinel-1 annotations"):
        orbits.prepare_orbits([source], tmp_path / "cache")
