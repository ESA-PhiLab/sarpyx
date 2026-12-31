"""Prepare only the precise Sentinel-1 orbits required by local SAFE products."""
from __future__ import annotations

import argparse
import math
import re
import tempfile
import zipfile
from datetime import datetime, timedelta, timezone
from functools import lru_cache
from pathlib import Path
from urllib import request
from urllib.error import HTTPError
from xml.etree import ElementTree as ET

BASE_URL = "https://step.esa.int/auxdata/orbits/Sentinel-1/POEORB"
PRODUCT = re.compile(r"^(S1[ABCD])_.*?_(\d{8}T\d{6})_(\d{8}T\d{6})_")
ORBIT = re.compile(
    r"(S1[ABCD])_OPER_AUX_POEORB_.*_V(\d{8}T\d{6})_(\d{8}T\d{6})\.EOF(?:\.zip)?$"
)


def _time(value: str) -> datetime:
    value = datetime.fromisoformat(value.removeprefix("UTC=").replace("Z", "+00:00"))
    return value.astimezone(timezone.utc).replace(tzinfo=None) if value.tzinfo else value


def _product_interval(product: Path) -> tuple[str, datetime, datetime, datetime]:
    match = PRODUCT.match(product.name)
    if match is None:
        raise ValueError(f"Not a Sentinel-1 product name: {product}")
    satellite, first, last = match.groups()
    starts, stops = [_time(first)], [_time(last)]
    if product.is_dir():
        documents = [p.read_bytes() for p in (product / "annotation").glob("*.xml")]
    elif product.is_file() and product.suffix.lower() == ".zip":
        with zipfile.ZipFile(product) as archive:
            documents = [archive.read(name) for name in archive.namelist()
                         if "/annotation/" in name and name.count("/") == 2
                         and name.endswith(".xml")]
    else:
        raise FileNotFoundError(f"SAFE directory or ZIP not found: {product}")
    if not documents:
        raise ValueError(f"No Sentinel-1 annotations found: {product}")
    for document in documents:
        for node in ET.fromstring(document).iter():
            tag = node.tag.rsplit("}", 1)[-1]
            if tag in {"productFirstLineUtcTime", "productLastLineUtcTime"} and node.text:
                (starts if tag == "productFirstLineUtcTime" else stops).append(_time(node.text.strip()))
    # SNAP interpolates beyond sensing time; original annotations can also
    # extend beyond the interval encoded in a subset product's name.
    return satellite, _time(first), min(starts) - timedelta(seconds=120), max(stops) + timedelta(seconds=120)


def _covers(name: str, satellite: str, start: datetime, stop: datetime) -> bool:
    match = ORBIT.fullmatch(name)
    return (match is not None and match[1] == satellite
            and _time(match[2]) <= start and stop <= _time(match[3]))


def _validate(path: Path, satellite: str, start: datetime, stop: datetime) -> None:
    if path.suffix == ".zip":
        with zipfile.ZipFile(path) as archive:
            files = [name for name in archive.namelist() if name.endswith(".EOF")]
            if len(files) != 1 or archive.testzip() is not None:
                raise ValueError(f"Invalid precise-orbit archive: {path}")
            if Path(files[0]).name != path.stem:
                raise ValueError(f"Orbit archive filename mismatch: {path}")
            document = archive.read(files[0])
    else:
        document = path.read_bytes()
    root = ET.fromstring(document)
    times = []
    for node in root.iter():
        tag = node.tag.rsplit("}", 1)[-1]
        if tag == "Mission" and (node.text or "").strip() != f"Sentinel-1{satellite[-1]}":
            raise ValueError(f"Wrong orbit satellite: {path}")
        if tag == "OSV":
            fields = {child.tag.rsplit("}", 1)[-1]: child.text for child in node}
            values = [float(fields[name]) for name in ("X", "Y", "Z", "VX", "VY", "VZ")]
            if not all(math.isfinite(value) for value in values):
                raise ValueError(f"Nonfinite orbit state vector: {path}")
            times.append(_time(fields["UTC"]))
    if not times or min(times) > start or max(times) < stop:
        raise ValueError(f"Orbit state vectors do not cover the product: {path}")


def prepare_orbits(products, orbit_root: Path, *, download: bool = False) -> list[Path]:
    """Validate cached POEORB files, optionally downloading missing files.

    ``orbit_root`` is SNAP's ``auxdata/Orbits`` directory. Missing, invalid or
    unavailable inputs fail; existing files are never repaired or overwritten.
    """
    orbit_root = Path(orbit_root)

    @lru_cache(maxsize=None)
    def listing(satellite, year, month):
        url = f"{BASE_URL}/{satellite}/{year:04d}/{month:02d}/"
        try:
            with request.urlopen(url, timeout=60) as response:
                html = response.read().decode("utf-8")
        except HTTPError as exc:
            if exc.code != 404:
                raise
            return url, []
        return url, re.findall(r'href="([^"/]+\.EOF\.zip)"', html)

    found = []
    for product in dict.fromkeys(map(Path, products)):
        satellite, sensing, start, stop = _product_interval(product)
        # SNAP searches the sensing month's cache, even when orbit validity
        # starts in the preceding month.
        directory = orbit_root / "Sentinel-1" / "POEORB" / satellite / f"{sensing:%Y/%m}"
        candidates = sorted(p for p in directory.glob("*.EOF*")
                            if _covers(p.name, satellite, start, stop))
        if candidates:
            _validate(candidates[-1], satellite, start, stop)
            found.append(candidates[-1])
            continue
        if not download:
            raise FileNotFoundError(
                f"No cached precise orbit for {product.name} in {directory}; "
                "run with --download on an online host before processing"
            )
        options = []
        months = sorted({(day.year, day.month) for day in
                         (start - timedelta(days=1), start, stop)})
        for year, month in months:
            url, names = listing(satellite, year, month)
            options.extend((name, url + name) for name in names
                           if _covers(name, satellite, start, stop))
        if not options:
            raise FileNotFoundError(f"No published precise orbit covers {product.name}")
        name, url = sorted(options)[-1]
        directory.mkdir(parents=True, exist_ok=True)
        destination = directory / name
        with tempfile.TemporaryDirectory(prefix=".orbit-", dir=directory) as work:
            temporary = Path(work) / name
            with request.urlopen(url, timeout=60) as response:
                temporary.write_bytes(response.read())
            _validate(temporary, satellite, start, stop)
            try:
                destination.hardlink_to(temporary)
            except FileExistsError:
                _validate(destination, satellite, start, stop)
        found.append(destination)
    return found


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--orbit-root", required=True, type=Path,
                        help="SNAP auxdata/Orbits cache shared with the processing seed")
    parser.add_argument("--download", action="store_true",
                        help="Fetch missing precise orbits; otherwise only check the cache")
    parser.add_argument("products", nargs="+", type=Path, help="Local SAFE directories or ZIPs")
    args = parser.parse_args(argv)
    paths = prepare_orbits(args.products, args.orbit_root, download=args.download)
    print(f"Precise orbits ready: {len(paths)} products, {len(set(paths))} orbit files")


if __name__ == "__main__":
    main()
