"""Cell-named WorldSAR dataset writer with immutable observation identities.

Consumes validated native tiles. Does not change sampling or feature computation.
"""
from __future__ import annotations

import hashlib
import json
import re
import tempfile
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import zarr

POL_RE = re.compile(r"(?:^|_)(HH|HV|VH|VV)(?:_|$)", re.I)
IQ_RE = re.compile(r"^([iq])_(HH|HV|VH|VV)$", re.I)
PAIR_RE = re.compile(r"^(i_ifg|q_ifg|phase_ifg|coh|coherence)_(.+)$", re.I)
UNWRAPPED_RE = re.compile(r"^(?:unwrapped_phase|unw_phase)_(topo|defo)_(.+)$", re.I)


def normalize_pair_band_name(name):
    """Match SNAP aliases without changing polarization/date identity.

    TopoPhaseRemoval leaves materialized I/Q names unchanged but declares their
    virtual phase as Phase_ifg_srd_<pol>_<dates>. SRD is not another observation.
    """
    name = re.sub(r"(^|_)IW\d+_", r"\1", name, flags=re.I)
    return re.sub(r"^(phase_ifg)_srd_", r"\1_", name, flags=re.I)


def pair_source_bands(names):
    """Select core pair bands and any complete TOPO/DEFO unwrap pair before TC."""
    matched = {}
    unwrapped = {"topo": {}, "defo": {}}
    for name in sorted(names):
        unwrap_match = UNWRAPPED_RE.match(name)
        if unwrap_match:
            mode = unwrap_match[1].lower()
            pol = _pol(unwrap_match[2])
            if pol in unwrapped[mode]:
                raise ValueError(f"Ambiguous {mode} unwrapped phase for {pol}")
            unwrapped[mode][pol] = name
            continue
        match = PAIR_RE.match(normalize_pair_band_name(name))
        if match:
            parts = matched.setdefault(match[2].lower(), {})
            component = match[1].lower()
            component = "coh" if component == "coherence" else component
            if component in parts:
                raise ValueError(f"Ambiguous pair bands: {parts[component]} and {name}")
            parts[component] = name
    selected = []
    for suffix, parts in sorted(matched.items()):
        coherence = parts.get("coh") or parts.get("coherence")
        if not coherence:
            raise ValueError(f"No coherence for interferogram {suffix}")
        if ("i_ifg" in parts) != ("q_ifg" in parts):
            raise ValueError(f"Incomplete interferogram I/Q for {suffix}")
        if "i_ifg" in parts and "q_ifg" in parts:
            selected.extend([parts["i_ifg"], parts["q_ifg"]])
        elif "phase_ifg" in parts:
            selected.append(parts["phase_ifg"])
        else:
            raise ValueError(f"No complete interferogram for coherence {suffix}")
        selected.append(coherence)
    if any(unwrapped.values()):
        core_pols = {_pol(name) for name in selected}
        for mode, bands in unwrapped.items():
            if set(bands) != core_pols:
                raise ValueError(
                    f"{mode.upper()} unwrapped phase polarizations must match core pair bands"
                )
            selected.extend(bands[pol] for pol in sorted(bands))
    if not selected:
        raise ValueError("No interferogram/coherence bands found")
    return selected


def fingerprint(value, arrays=None):
    digest = hashlib.sha256(json.dumps(value, sort_keys=True, allow_nan=False).encode())
    for name, data in sorted((arrays or {}).items()):
        data = np.ascontiguousarray(data)
        digest.update(name.encode())
        digest.update(str((data.shape, data.dtype.str)).encode())
        digest.update(data.tobytes())
    return digest.hexdigest()[:24]


def relative_asset(target: Path, dataset: Path) -> str:
    return target.relative_to(dataset).as_posix()


def sensing_time_ns(identity, fallback=None):
    match = re.search(r"(?:^|_)(\d{8}T\d{6})(?:_|$)", identity)
    if match:
        value = datetime.strptime(match[1], "%Y%m%dT%H%M%S").replace(tzinfo=timezone.utc)
        return int(value.timestamp()) * 1_000_000_000
    if fallback:
        import pandas as pd
        value = pd.Timestamp(fallback)
        value = value.tz_localize("UTC") if value.tzinfo is None else value.tz_convert("UTC")
        return value.value
    raise ValueError(f"No sensing time for {identity}")


def write_store(target, attrs, fields):
    """Idempotent immutable store; stage beside target, then rename."""
    target = Path(target)
    if target.exists():
        existing = zarr.open_group(str(target), mode="r")
        if dict(existing.attrs) != attrs:
            raise ValueError(f"Conflicting existing asset: {target}")
        for name, (data, dims, field_attrs) in fields.items():
            array = existing[name]
            equal = (np.array_equal(array[:], data, equal_nan=True)
                     if data.dtype.kind in "fc" else np.array_equal(array[:], data))
            if (not equal or tuple(array.metadata.dimension_names) != tuple(dims)
                    or dict(array.attrs) != field_attrs):
                raise ValueError(f"Conflicting or corrupted existing field: {target}/{name}")
        return
    target.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".writing-", dir=target.parent) as temp:
        stage = Path(temp) / target.name
        group = zarr.create_group(str(stage), zarr_format=3)
        group.attrs.update(attrs)
        for name, (data, dims, field_attrs) in fields.items():
            parent, _, leaf = name.rpartition("/")
            owner = group.require_group(parent) if parent else group
            chunks = tuple(1 if dim not in {"x", "y"} else min(128, size)
                           for dim, size in zip(dims, data.shape))
            array = owner.create_array(
                leaf, data=data, chunks=chunks or "auto",
                dimension_names=dims, config={"write_empty_chunks": True},
            )
            array.attrs.update(field_attrs)
        # Read every field back before deleting any corresponding native tile.
        for name, (data, _, _) in fields.items():
            actual = group[name][...]
            equal = np.array_equal(actual, data, equal_nan=True) if data.dtype.kind in "fc" else np.array_equal(actual, data)
            if not equal:
                raise ValueError(f"Write verification failed: {name}")
        try:
            stage.rename(target)
        except OSError:
            if not target.exists():
                raise
            write_store(target, attrs, fields)


def _pol(name):
    match = POL_RE.search(name)
    if not match:
        raise ValueError(f"Missing polarization in {name}")
    return match[1].upper()


def _finite(data, attrs):
    valid = np.isfinite(data)
    nodata = attrs.get("nodata")
    if nodata is not None:
        valid &= data != nodata
    return valid


def normalized_fields(group, kind):
    """Return normalized arrays and optional elevation. Preserve feature names."""
    bands = group["bands"]
    names = set(bands.keys())
    shapes = {bands[name].shape for name in names}
    if len(shapes) != 1 or len(next(iter(shapes))) != 2:
        raise ValueError("Native tile must have uniformly shaped 2D bands")
    shape = next(iter(shapes))
    fields = {}
    elevation = None
    if kind == "pair":
        selected = pair_source_bands(names)
        by_pol = {}
        for name in selected:
            if UNWRAPPED_RE.match(name):
                continue
            pol = _pol(name)
            parts = by_pol.setdefault(pol, {})
            match = PAIR_RE.match(normalize_pair_band_name(name))
            key = match[1].lower()
            if key in parts:
                raise ValueError(f"Multiple pair observations for {pol}: preserve segment identity")
            parts[key] = np.asarray(bands[name][:], dtype=np.float32)
        pols = sorted(by_pol)
        complex_ifg = all("i_ifg" in by_pol[p] and "q_ifg" in by_pol[p] for p in pols)
        if not complex_ifg and not all("phase_ifg" in by_pol[p] for p in pols):
            raise ValueError("Mixed complex/phase pair representations are not supported")
        ifg, coh = [], []
        for pol in pols:
            parts = by_pol[pol]
            ifg.append(parts["i_ifg"] + 1j * parts["q_ifg"] if complex_ifg else parts["phase_ifg"])
            coh.append(parts["coh"] if "coh" in parts else parts["coherence"])
        dims = ("pair", "pol", "y", "x")
        signal = np.stack(ifg)[None]
        coherence = np.stack(coh)[None]
        fields["interferogram" if complex_ifg else "wrapped_phase"] = (
            signal, dims, {"unit": "complex_amplitude" if complex_ifg else "rad",
                           "phase_convention": "SNAP reference/secondary convention; unchanged"},
        )
        fields["coherence"] = (coherence, dims, {"unit": "1", "long_name": "pairwise interferometric coherence magnitude"})
        valid = np.isfinite(signal) & np.isfinite(coherence) & (coherence >= 0) & (coherence <= 1)
        fields["finite_support"] = (valid, dims, {"description": "Finite IFG and coherence in [0,1]; zero coherence is allowed, not a coverage mask"})
        unwraps = {}
        unwrap_attrs = {}
        for name in sorted(names):
            match = UNWRAPPED_RE.match(name)
            if not match:
                continue
            mode = match[1].lower()
            pol = _pol(match[2])
            if (mode, pol) in unwraps:
                raise ValueError(f"Ambiguous {mode} unwrapped phase for {pol}")
            unwraps[(mode, pol)] = np.asarray(bands[name][:], dtype=np.float32)
        for mode in ("topo", "defo"):
            available = {pol for candidate, pol in unwraps if candidate == mode}
            if available:
                if available != set(pols):
                    raise ValueError(f"{mode} unwrapped phase polarization set differs from core IFG")
                fields[f"unwrapped_phase_{mode}"] = (
                    np.stack([unwraps[(mode, pol)] for pol in pols])[None],
                    dims,
                    {
                        "unit": "rad", "unwrapping_run": mode.upper(),
                    },
                )
    else:
        pairs = {}
        consumed = set()
        for name in sorted(names):
            match = IQ_RE.match(name)
            if match:
                pairs.setdefault(match[2].upper(), {})[match[1].lower()] = name
                consumed.add(name)
        pols = sorted(pairs)
        if not pols or any(set(parts) != {"i", "q"} for parts in pairs.values()):
            raise ValueError("Acquisition requires complete full-aperture I/Q per polarization")
        iq, support = [], []
        for pol in pols:
            i_name, q_name = pairs[pol]["i"], pairs[pol]["q"]
            i, q = np.asarray(bands[i_name][:]), np.asarray(bands[q_name][:])
            iq.append((i + 1j * q).astype(np.complex64))
            support.append(_finite(i, bands[i_name].attrs) & _finite(q, bands[q_name].attrs))
        dims = ("time", "pol", "y", "x")
        fields["gslc"] = (np.stack(iq)[None], dims, {"description": "Calibrated full-aperture complex GSLC; original I/Q sampling"})
        fields["finite_support"] = (np.stack(support)[None], dims, {"description": "Finite source I/Q, excluding declared nodata; not a geometric coverage mask"})
        feature_names = set(group.attrs.get("subap_feature_bands", []))
        geometry = {
            "localincidenceangle": "local_incidence_angle",
            "incidenceanglefromellipsoid": "incidence_angle_ellipsoid",
            "projectedlocalincidenceangle": "projected_local_incidence_angle",
            "layovershadowmask": "layover_shadow_mask",
        }
        for name in sorted(names - consumed):
            compact = re.sub(r"[^a-z]", "", name.lower())
            attrs = dict(bands[name].attrs)
            if name not in feature_names:
                attrs.pop("polarization", None)
            data = np.asarray(bands[name][:])
            if compact == "elevation":
                elevation = (data.astype(np.float32), attrs)
            elif name in feature_names:
                fields[f"features/subaperture/{name}"] = (data[None], ("time", "y", "x"), attrs)
            elif compact in {"entropy", "alpha", "anisotropy"}:
                fields[f"features/polarimetry/{compact}"] = (data[None], ("time", "y", "x"), attrs)
            elif compact in geometry:
                fields[f"geometry/{geometry[compact]}"] = (data[None], ("time", "y", "x"), attrs)
            elif name.lower().startswith(("intensity_", "amplitude_", "phase_", "sigma0_")):
                # These views are redundant with full-aperture complex I/Q here.
                if _pol(name) not in pols:
                    raise ValueError(f"Unmatched derived signal band: {name}")
            else:
                raise ValueError(f"Unclassified acquisition band {name!r}; refusing silent data loss")
    fields["pol"] = (np.asarray(pols, dtype="U2"), ("pol",), {})
    return fields, elevation, shape


def terrain_track(attrs, metadata):
    """Use source orbit/pass metadata, never series labels or filename guesses."""
    source = attrs.get("source_metadata", {})
    orbits = [source.get("REL_ORBIT")]
    directions = [attrs.get("pass_direction")]
    for row in metadata:
        if row.get("section") != "summary" or row.get("role") != "acquisition":
            continue
        if row.get("field") == "relative_orbit":
            orbits.append(row.get("numeric_value") or row.get("value"))
        elif row.get("field") == "pass_direction":
            directions.append(row.get("value"))
    orbit_numbers = set()
    for value in orbits:
        if value is None:
            continue
        number = float(value)
        if not number.is_integer() or not 1 <= number <= 175:
            raise ValueError(f"Invalid Sentinel-1 relative orbit: {value}")
        orbit_numbers.add(int(number))
    aliases = {"ASC": "ASCENDING", "DESC": "DESCENDING",
               "ASCENDING": "ASCENDING", "DESCENDING": "DESCENDING"}
    passes = {aliases.get(str(value).strip().upper(), str(value).strip().upper())
              for value in directions if value is not None}
    if len(orbit_numbers) != 1 or len(passes) != 1 or not passes <= {"ASCENDING", "DESCENDING"}:
        raise ValueError("Terrain requires unambiguous source relative orbit and pass direction")
    return f"{passes.pop()}_R{orbit_numbers.pop():03d}"


def _safe_dataset_path(dataset, uri):
    dataset = Path(dataset).resolve(strict=True)
    if not isinstance(uri, str) or not uri or Path(uri).is_absolute():
        raise ValueError("Dataset asset URI must be a non-empty relative path")
    relative = Path(uri)
    if any(part in {"", ".", ".."} for part in relative.parts):
        raise ValueError("Dataset asset URI contains an unsafe path component")
    target = dataset / relative
    current = dataset
    for part in relative.parts:
        current = current / part
        if current.is_symlink():
            raise ValueError("Dataset asset URI may not traverse symlinks")
    resolved = target.resolve(strict=True)
    if not resolved.is_relative_to(dataset):
        raise ValueError("Dataset asset URI escapes the dataset root")
    return resolved


def load_observation(dataset, asset_record):
    """Load a selector-addressed shared observation; arrays stay lazy."""
    import pyarrow.parquet as pq
    import pyarrow.dataset as ds
    import pyarrow as pa

    dataset = Path(dataset)
    record = dict(asset_record)
    uri = record.get("uri")
    if not uri:
        raise ValueError("Indexed asset record has no store URI")
    group = zarr.open_group(str(_safe_dataset_path(dataset, uri)), mode="r",
                            use_consolidated=True)
    cell = str(record.get("cell_id", ""))
    frozen_grid = group.attrs.get("grid_records", {}).get(cell)
    if not isinstance(frozen_grid, dict):
        raise ValueError(f"Index cell identity {cell} has no official grid record in store")
    provenance = group.attrs.get("grid_provenance") or {}
    from sarpyx.utils.timeseries_grid import GRID_REVISION, GRID_SHA256

    expected_transform = json.loads(record.get("grid_transform_gdal") or "null")
    if (record.get("grid_source_identity") != frozen_grid.get("source_identity")
            or int(record.get("grid_epsg", -1)) != int(frozen_grid.get("epsg", -2))
            or int(record.get("grid_height", -1)) != int(frozen_grid.get("height", -2))
            or int(record.get("grid_width", -1)) != int(frozen_grid.get("width", -2))
            or expected_transform != frozen_grid.get("transform_gdal")
            or record.get("grid_revision") != GRID_REVISION
            or provenance.get("revision") != GRID_REVISION
            or provenance.get("sha256") != GRID_SHA256):
        raise ValueError("Index official grid identity disagrees with shared store")
    sequence = record.get("sequence_index")
    kind = record.get("kind")
    slot = record.get("step_index") if kind == "acquisition" else record.get("edge_index")
    if (kind not in {"acquisition", "pair"} or sequence is None or slot is None
            or not 0 <= int(sequence) < group["cell_id"].shape[0]):
        raise ValueError("Invalid selector for indexed acquisition/pair")
    sequence, slot = int(sequence), int(slot)
    x0, dx, rx, y0, ry, dy = expected_transform
    if (int(group["epsg"][sequence]) != int(frozen_grid["epsg"])
            or not np.array_equal(
                group["transform"][sequence, :], (dx, rx, x0, ry, dy, y0),
            )):
        raise ValueError("Stored sequence geometry disagrees with official grid")
    count_name = "step_count" if kind == "acquisition" else "edge_count"
    if not 0 <= slot < int(group[count_name][sequence]):
        raise ValueError("Invalid slot selector for this acquisition/pair sequence")
    if str(group["cell_id"][sequence]) != str(record.get("cell_id")):
        raise ValueError("Index cell identity disagrees with shared coordinates")
    if str(group["swath"][sequence]) != str(record.get("swath")):
        raise ValueError("Index swath identity disagrees with shared coordinates")
    if str(group["series_id"][sequence]) != str(record.get("series_id")):
        raise ValueError("Index series identity disagrees with shared coordinates")
    if str(group["modality_id"][sequence]) != str(record.get("modality_id")):
        raise ValueError("Index modality identity disagrees with shared coordinates")
    presence_name = "observation_present" if kind == "acquisition" else "pair_present"
    if not bool(group[presence_name][sequence, slot]):
        raise ValueError("Indexed slot is not present")
    expected = (str(group["product_name"][sequence, slot]) if kind == "acquisition"
                else f"{group['reference_product'][sequence, slot]}__"
                     f"{group['secondary_product'][sequence, slot]}")
    if expected != str(record.get("observation_id")):
        raise ValueError("Index observation identity disagrees with stored coordinates")
    metadata_name = ("acquisition_metadata.parquet" if kind == "acquisition"
                     else "pair_metadata.parquet")
    table = ds.dataset(str(_safe_dataset_path(dataset, f"S1/{metadata_name}")),
                       format="parquet").to_table(filter=(
        (ds.field("sequence_index") == sequence) &
        (ds.field("step_index" if kind == "acquisition" else "edge_index") == slot)
    ))
    products = ([record.get("product_name")] if kind == "acquisition" else
                [record.get("master_product_name"), record.get("slave_product_name")])
    source_path = dataset / "S1/source_metadata.parquet"
    source_table = (
        ds.dataset(str(_safe_dataset_path(dataset, "S1/source_metadata.parquet")),
                   format="parquet").to_table(
            filter=ds.field("product_name").isin([name for name in products if name]))
        if source_path.exists() else None
    )
    source_role = "acquisition" if kind == "acquisition" else None
    metadata_rows = table.to_pylist()
    for row in source_table.to_pylist() if source_table is not None else ():
        role = (source_role if kind == "acquisition" else
                "reference" if row["product_name"] == products[0] else "secondary")
        metadata_rows.append({
            **{key: value for key, value in row.items()
               if key in {"observation_id", "section", "source", "record_index",
                          "path", "unit", "field", "value", "numeric_value"}},
            "role": role, "sequence_index": sequence,
            "step_index": slot if kind == "acquisition" else None,
            "edge_index": slot if kind == "pair" else None,
            "terrain_sample_index": record.get("terrain_sample_index"),
            "cell_id": record.get("cell_id"), "swath": record.get("swath"),
        })
    table = pa.Table.from_pylist(metadata_rows, schema=table.schema)
    terrain = None
    terrain_index = record.get("terrain_sample_index")
    terrain_uri = record.get("terrain_uri")
    if kind == "pair":
        if terrain_index is not None or terrain_uri is not None:
            raise ValueError("Pair records cannot address terrain")
    elif terrain_index is not None:
        if not terrain_uri:
            raise ValueError("Terrain selector has no terrain store URI")
        terrain_group = zarr.open_group(
            str(_safe_dataset_path(dataset, terrain_uri)), mode="r",
            use_consolidated=True)
        terrain_index = int(terrain_index)
        if not 0 <= terrain_index < terrain_group["cell_id"].shape[0]:
            raise ValueError("Terrain selector is out of range")
        if (not terrain_group["terrain_present"][terrain_index]
                or str(terrain_group["cell_id"][terrain_index]) != str(record["cell_id"])
                or str(terrain_group["track"][terrain_index]) !=
                   str(group["track"][sequence, slot])
                or str(terrain_group["swath"][terrain_index]) != str(record["swath"])
                or int(terrain_group["epsg"][terrain_index]) != int(group["epsg"][sequence])
                or not np.array_equal(terrain_group["transform"][terrain_index, :],
                                      group["transform"][sequence, :])):
            raise ValueError("Terrain identity or grid disagrees with acquisition")
        terrain = {"data": terrain_group, "sample_index": terrain_index}
    return {
        "data": group, "metadata": table, "terrain": terrain,
        "sequence_index": sequence,
        "step_index": slot if kind == "acquisition" else None,
        "edge_index": slot if kind == "pair" else None,
    }


def find_assets(dataset, cell_id, *, kind=None, swath=None, series_id=None, modality="S1"):
    """Query the two top-level indexes without copying arrays."""
    import pyarrow.dataset as ds

    paths = [str(Path(dataset) / name) for name in ("database.parquet", "pairs.parquet")
             if (Path(dataset) / name).exists()]
    if not paths:
        return []
    predicate = ds.field("cell_id") == cell_id
    if kind is not None:
        predicate &= ds.field("kind") == kind
    if swath is not None:
        predicate &= ds.field("swath") == swath
    if series_id is not None:
        predicate &= ds.field("series_id") == str(series_id)
    predicate &= ds.field("modality") == modality
    table = ds.dataset(paths, format="parquet").to_table(filter=predicate)
    # Two observation batches can reference the same immutable asset.
    unique = {}
    for row in table.to_pylist():
        address = (row["uri"], row.get("sequence_index"), row.get("step_index"),
                   row.get("edge_index"), row.get("terrain_sample_index"))
        unique[address] = row
    return sorted(unique.values(), key=lambda row: (
        row.get("step_index") if row.get("step_index") is not None else
        row.get("edge_index") if row.get("edge_index") is not None else -1,
        row["observation_id"], row["swath"], row["asset_id"],
    ))
