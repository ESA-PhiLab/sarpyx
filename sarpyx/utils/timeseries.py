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

SCHEMA = "worldsar-timeseries-v3"
POL_RE = re.compile(r"(?:^|_)(HH|HV|VH|VV)(?:_|$)", re.I)
IQ_RE = re.compile(r"^([iq])_(HH|HV|VH|VV)$", re.I)
PAIR_RE = re.compile(r"^(i_ifg|q_ifg|phase_ifg|coh|coherence|unw_phase_topo|unw_phase_defo)_(.+)$", re.I)
UNWRAPPED_FIELDS = {
    "unw_phase_topo": ("unwrapped_phase_topographic", "SNAPHU TOPO on the flat-earth-corrected interferogram"),
    "unw_phase_defo": ("unwrapped_phase_deformation", "SNAPHU DEFO after DEM phase removal"),
}


def normalize_pair_band_name(name):
    """Match SNAP aliases without changing polarization/date identity.

    TopoPhaseRemoval leaves materialized I/Q names unchanged but declares their
    virtual phase as Phase_ifg_srd_<pol>_<dates>. SRD is not another observation.
    """
    name = re.sub(r"(^|_)IW\d+_", r"\1", name, flags=re.I)
    return re.sub(r"^(phase_ifg)_srd_", r"\1_", name, flags=re.I)


def pair_source_bands(names):
    """Select complex IFG (or wrapped phase), coherence and any unwrapped phase."""
    matched = {}
    for name in sorted(names):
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
        selected.extend(parts[key] for key in UNWRAPPED_FIELDS if key in parts)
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
    for name, (data, _, field_attrs) in fields.items():
        if data.dtype.kind in "fc" and not np.isfinite(data).all():
            raise ValueError(f"Nonfinite samples in {target}/{name}")
        json.dumps(field_attrs, allow_nan=False)
    json.dumps(attrs, allow_nan=False)
    if target.exists():
        existing = zarr.open_group(str(target), mode="r")
        if dict(existing.attrs) != attrs:
            raise ValueError(f"Conflicting existing asset: {target}")
        for name, (data, dims, field_attrs) in fields.items():
            array = existing[name]
            equal = np.array_equal(array[...], data)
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
            if not np.array_equal(actual, data):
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


def _encode_finite_fields(fields):
    """Keep model inputs finite and record which samples were replaced."""
    for name, (data, dims, attrs) in list(fields.items()):
        if data.dtype.kind not in "fc":
            continue
        valid = np.isfinite(data)
        if valid.all() and not name.startswith("unwrapped_phase_"):
            continue
        mask = f"validity/{name}"
        fields[name] = (np.where(valid, data, 0), dims, {**attrs, "validity_mask": mask, "invalid_fill": 0})
        fields[mask] = (valid, dims, {"description": f"Finite source samples in {name}; false means zero fill"})


def normalized_fields(group, kind):
    """Return normalized arrays and optional elevation. Preserve feature names."""
    from sarpyx.snapflow.radar_coverage import GAP_REASON, SUPPORT_BAND

    bands = group["bands"]
    names = set(bands.keys())
    shapes = {bands[name].shape for name in names}
    if len(shapes) != 1 or len(next(iter(shapes))) != 2:
        raise ValueError("Native tile must have uniformly shaped 2D bands")
    shape = next(iter(shapes))
    fields = {}
    elevation = None
    if SUPPORT_BAND in names:
        support = np.asarray(bands[SUPPORT_BAND][:])
        if not np.isin(support, (1, 2)).all() or not (support == 1).any():
            raise ValueError(f"{GAP_REASON}: cannot publish cell {group.attrs.get('tile')}")
        fields["radar_sample_support"] = (
            support == 1, ("y", "x"),
            {"description": "Nearest original radar sample has nonzero finite I/Q in all processed polarizations"},
        )
        names.remove(SUPPORT_BAND)
    if kind == "pair":
        selected = pair_source_bands(names)
        by_pol = {}
        for name in selected:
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
        for key, (field, description) in UNWRAPPED_FIELDS.items():
            available = [key in by_pol[pol] for pol in pols]
            if any(available):
                if not all(available):
                    raise ValueError(f"Incomplete polarization coverage for {field}")
                data = np.stack([by_pol[pol][key] for pol in pols])[None]
                fields[field] = (data, dims, {"unit": "rad", "description": description})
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


def shared_terrain(target, attrs, fields):
    """First published full-cell terrain wins; retain its actual source grid."""
    if not target.exists():
        write_store(target, attrs, fields)
        return
    existing = zarr.open_group(str(target), mode="r")
    # Accept repeat-pass origin/elevation differences, not a different DEM,
    # cell, track, CRS, resolution, shape or raster orientation.
    for key in ("schema", "kind", "cell_id", "grid_id", "track", "swath",
                "epsg", "crs_wkt", "pixel_spacing", "shape", "dem_provenance",
                "source_band_attributes"):
        if existing.attrs.get(key) != attrs.get(key):
            raise ValueError(f"Incompatible shared terrain {key}: {target}")
    if any(existing.attrs["transform"][i] != attrs["transform"][i] for i in (0, 1, 3, 4)):
        raise ValueError(f"Incompatible shared terrain pixel basis: {target}")
    if np.any(fields["valid"][0] & ~existing["valid"][:]):
        raise ValueError(f"Existing shared terrain lacks required valid DEM samples: {target}")


def publish_tile(source, dataset, *, kind, identity, swath, grid_id,
                 acquisition_ids, metadata, processing):
    source, dataset = Path(source), Path(dataset)
    if (dataset / "sar").exists():
        raise ValueError("Legacy sar/ layout: use a fresh dataset root")
    for component in (identity, swath, grid_id):
        if not re.fullmatch(r"[A-Za-z0-9_.-]+", component) or component in {".", ".."}:
            raise ValueError(f"Unsafe dataset path component: {component!r}")
    native = zarr.open_group(str(source), mode="r")
    attrs = dict(native.attrs)
    cell = attrs.get("tile")
    if not cell or not re.fullmatch(r"[A-Za-z0-9_.-]+", cell) or cell in {".", ".."}:
        raise ValueError(f"Unsafe cell ID: {cell!r}")
    fields, elevation, shape = normalized_fields(native, kind)
    _encode_finite_fields(fields)
    time_attrs = {"units": "nanoseconds since 1970-01-01 00:00:00", "calendar": "proleptic_gregorian", "time_scale": "UTC"}
    if kind == "acquisition":
        fields["time"] = (np.array([sensing_time_ns(acquisition_ids[0], attrs.get("acquisition_time"))], dtype=np.int64), ("time",), time_attrs)
    else:
        reference, secondary = map(sensing_time_ns, acquisition_ids)
        fields["pair"] = (np.array([identity]), ("pair",), {})
        fields["reference_time"] = (np.array([reference], dtype=np.int64), ("pair",), time_attrs)
        fields["secondary_time"] = (np.array([secondary], dtype=np.int64), ("pair",), time_attrs)
        fields["temporal_baseline"] = (np.array([(secondary - reference) / 1e9]), ("pair",), {"unit": "s"})
    transform = attrs.get("transform")
    if not transform or len(transform) != 6:
        raise ValueError("Missing source affine transform")
    spatial = {key: attrs[key] for key in ("epsg", "crs_wkt", "transform", "pixel_spacing") if key in attrs}
    spatial["shape"] = list(shape)
    a, b, c, d, e, f = map(float, transform)
    if not np.isfinite([a, b, c, d, e, f]).all():
        raise ValueError("Nonfinite source affine transform")
    # Coordinates describe original sampling; no snapping or resampling.
    if b == 0 and d == 0:
        fields["x"] = (c + (np.arange(shape[1]) + .5) * a, ("x",), {"unit": "m"})
        fields["y"] = (f + (np.arange(shape[0]) + .5) * e, ("y",), {"unit": "m"})
    attrs_out = {
        "schema": SCHEMA, "kind": kind, "cell_id": cell, "grid_id": grid_id,
        "observation_id": identity, "acquisition_ids": acquisition_ids, "swath": swath,
        "metadata_id": fingerprint(metadata), "processing": processing,
        "processing_fingerprint": fingerprint(processing),
        "pass_direction": attrs.get("pass_direction"), "mission": attrs.get("mission"),
        "acquisition_time": attrs.get("acquisition_time"),
        **spatial,
    }
    data_root = dataset / "S1"
    target = data_root / ("pairs" if kind == "pair" else "acquisitions") / identity / swath / f"{cell}.zarr"
    sidecar = target.with_suffix(".parquet")
    attrs_out["metadata_ref"] = relative_asset(sidecar, dataset)
    if elevation is not None:
        data, dem_attrs = elevation
        track = terrain_track(attrs, metadata)
        static_attrs = {"schema": SCHEMA, "kind": "static", "cell_id": cell,
                        "grid_id": grid_id, **spatial,
                        "track": track, "swath": swath,
                        "source_acquisition_id": acquisition_ids[0],
                        "sampling_policy": "first_published_full_cell; repeat-pass origin/value differences accepted",
                        "dem_provenance": processing.get("dem", {}),
                        "source_band_attributes": dem_attrs}
        terrain_id = fingerprint(static_attrs, {"elevation": data})
        static_attrs["asset_id"] = terrain_id
        terrain = data_root / "terrain" / track / swath / f"{cell}.zarr"
        valid = _finite(data, dem_attrs)
        static_fields = {
            "elevation": (np.where(valid, data, 0), ("y", "x"),
                          {"unit": "m", **dem_attrs, "validity_mask": "valid", "invalid_fill": 0}),
            "valid": (valid, ("y", "x"), {}),
            **{k: v for k, v in fields.items() if k in {"x", "y"}},
        }
        shared_terrain(terrain, static_attrs, static_fields)
        attrs_out["terrain_ref"] = relative_asset(terrain, dataset)
    # Observation samples/metadata remain immutable. Terrain sharing follows
    # the explicit repeat-pass policy above, without moving observation pixels.
    field_metadata = {
        name: {"dimensions": dims, "attributes": field_attrs}
        for name, (_, dims, field_attrs) in fields.items()
    }
    asset_id = fingerprint(
        {"attributes": attrs_out, "fields": field_metadata},
        {k: v[0] for k, v in fields.items()},
    )
    attrs_out["asset_id"] = asset_id
    from sarpyx.utils.timeseries_metadata import write_metadata_sidecar
    sidecar_rows = list(metadata)
    for name, value in (
        ("asset_id", asset_id), ("processing_fingerprint", attrs_out["processing_fingerprint"]),
        ("cell_id", cell), ("swath", swath), ("grid_id", grid_id),
        ("terrain_ref", attrs_out.get("terrain_ref")),
        ("processing", json.dumps(processing, sort_keys=True)),
    ):
        sidecar_rows.append({
            "role": kind, "observation_id": identity, "section": "publication",
            "record_index": 0, "field": name, "value": value,
        })
    # Check both parts for collisions; neither may silently replace a version.
    if sidecar.exists():
        write_metadata_sidecar(sidecar, sidecar_rows)
    write_store(target, attrs_out, fields)
    write_metadata_sidecar(sidecar, sidecar_rows)
    return {"cell_id": cell, "swath": swath, "kind": kind, "observation_id": identity,
             "asset_id": asset_id, "uri": relative_asset(target, dataset),
             "metadata_uri": relative_asset(sidecar, dataset),
             "terrain_uri": attrs_out.get("terrain_ref"),
             "processing_fingerprint": attrs_out["processing_fingerprint"],
             "product_name": acquisition_ids[0] if kind == "acquisition" else None,
             "master_product_name": acquisition_ids[0] if kind == "pair" else None,
             "slave_product_name": acquisition_ids[1] if kind == "pair" else None,
             "height": shape[0], "width": shape[1]}


def load_observation(dataset, uri):
    """Load one observation plus referenced metadata (arrays remain lazy Zarr arrays)."""
    import pyarrow.parquet as pq

    dataset = Path(dataset)
    group = zarr.open_group(str(dataset / uri), mode="r")
    metadata = pq.read_table(dataset / group.attrs["metadata_ref"])
    terrain = group.attrs.get("terrain_ref")
    return {"data": group, "metadata": metadata,
            "terrain": zarr.open_group(str(dataset / terrain), mode="r") if terrain else None}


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
    unique = {row["uri"]: row for row in table.to_pylist()}
    return sorted(unique.values(), key=lambda row: (row["observation_id"], row["swath"], row["asset_id"]))
