"""Low-level shared arrays with per-sequence lengths and stable slot selectors.

All records are slots in common arrays. This module intentionally contains no
per-cell or per-sequence store creation.
"""
from __future__ import annotations

from pathlib import Path
import re

import numpy as np
import zarr
from zarr.codecs import ZstdCodec

from sarpyx.utils.timeseries import sensing_time_ns
from sarpyx.utils.timeseries_membership import planned_edges

POLARIZATIONS = ("HH", "HV", "VH", "VV")


def _create(group, name, shape, dtype, dims, *, chunks, fill_value,
            shards=None, attrs=None):
    kwargs = dict(
        shape=shape, dtype=dtype, chunks=chunks, dimension_names=dims,
        fill_value=fill_value, config={"write_empty_chunks": False},
        attributes=attrs or {},
    )
    if shards is not None:
        kwargs["shards"] = shards
        kwargs["compressors"] = [ZstdCodec(level=3)]
    return group.create_array(name, **kwargs)


def _spatial_layout(size):
    chunk = min(256, size)
    shard = min(1024, ((size + chunk - 1) // chunk) * chunk)
    return chunk, shard


def _arrays(group):
    for name, array in group.arrays():
        yield name, array
    for name in group.group_keys():
        for child_name, array in _arrays(group[name]):
            yield f"{name}/{child_name}", array


def _write_coordinate_slot(array, row, slot, value):
    """Write and read back one coordinate slot."""
    array[row, slot, ...] = value
    if not np.array_equal(array[row, slot, ...], value, equal_nan=True):
        raise ValueError(f"Coordinate read-back failed: {array.name}")


def _write_raster_slot(array, row, slot, pol, plane):
    """Write one shard-addressed plane and verify the new values."""
    array[row, slot, pol, :, :] = plane
    if not np.array_equal(array[row, slot, pol, :, :], plane, equal_nan=True):
        raise ValueError(f"Raster shard read-back failed: {array.name}")


def create_shared_store(path, kind, height, width, *, resolution=10.0):
    """Create an empty shared acquisition/pair/terrain Zarr v3 store."""
    if kind not in {"acquisitions", "pairs", "terrain"}:
        raise ValueError(f"Unknown shared store kind: {kind}")
    if min(height, width) <= 0:
        raise ValueError("Raster dimensions must be positive")
    path = Path(path)
    if path.exists():
        raise FileExistsError(f"Refusing to overwrite an existing shared store: {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    root = zarr.open_group(str(path), mode="w", zarr_format=3)
    root.attrs.update({"role": kind, "height": height, "width": width,
                       "resolution_m": float(resolution)})
    root.attrs["shape"] = [height, width]
    root.attrs["polarizations"] = list(POLARIZATIONS)
    if kind == "terrain":
        cy, sy = _spatial_layout(height)
        cx, sx = _spatial_layout(width)
        _create(root, "elevation", (0, height, width), "float32",
                ("terrain_sample", "y", "x"),
                chunks=(1, cy, cx), shards=(4, sy, sx),
                fill_value=np.nan, attrs={"unit": "m"})
        _create(root, "valid", (0, height, width), "bool",
                ("terrain_sample", "y", "x"),
                chunks=(1, cy, cx), shards=(4, sy, sx),
                fill_value=False)
        _create(root, "terrain_present", (0,), "bool", ("terrain_sample",),
                chunks=(1024,), fill_value=False)
        for name in ("cell_id", "track", "swath", "source_acquisition_id"):
            _create(root, name, (0,), "str", ("terrain_sample",),
                    chunks=(1024,), fill_value="")
        _create(root, "epsg", (0,), "int32", ("terrain_sample",),
                chunks=(1024,), fill_value=-1)
        _create(root, "transform", (0, 6), "float64",
                ("terrain_sample", "affine_coefficient"),
                chunks=(1024, 6), fill_value=np.nan)
        _coordinates(root, "terrain_sample")
        return root

    axis = "sequence"
    cy, sy = _spatial_layout(height)
    cx, sx = _spatial_layout(width)
    if kind == "acquisitions":
        _create(root, "gslc", (0, 0, 4, height, width), "complex64",
                (axis, "step", "pol", "y", "x"),
                chunks=(1, 1, 1, cy, cx), shards=(1, 4, 1, sy, sx),
                fill_value=complex(np.nan, np.nan))
        _create(root, "finite_support", (0, 0, 4, height, width), "bool",
                (axis, "step", "pol", "y", "x"),
                chunks=(1, 1, 1, cy, cx), shards=(1, 4, 1, sy, sx),
                fill_value=False)
        _create(root, "time", (0, 0), "int64", (axis, "step"),
                chunks=(128, 64), fill_value=-1,
                attrs={"units": "nanoseconds since 1970-01-01 00:00:00",
                       "calendar": "proleptic_gregorian", "time_scale": "UTC"})
        for name in ("product_name", "track", "series_id", "modality_id", "cell_id", "swath"):
            dims = (axis, "step") if name in {"product_name", "track"} else (axis,)
            chunks = (128, 64) if len(dims) == 2 else (1024,)
            _create(root, name, (0, 0) if len(dims) == 2 else (0,), "str",
                    dims, chunks=chunks, fill_value="")
        _create(root, "observation_present", (0, 0), "bool",
                (axis, "step"), chunks=(128, 64), fill_value=False)
        _create(root, "terrain_sample_index", (0, 0), "int64",
                (axis, "step"), chunks=(128, 64), fill_value=-1)
        _create(root, "pol_present", (0, 0, 4), "bool",
                (axis, "step", "pol"), chunks=(128, 64, 4), fill_value=False)
        _create(root, "epsg", (0,), "int32", (axis,), chunks=(1024,), fill_value=-1)
        _create(root, "transform", (0, 6), "float64", (axis, "affine_coefficient"),
                chunks=(1024, 6), fill_value=np.nan)
        root.require_group("availability")
    else:
        for name, dtype, fill in (
            ("interferogram", "complex64", complex(np.nan, np.nan)),
            ("coherence", "float32", np.nan), ("finite_support", "bool", False),
            ("unwrapped_phase_topo", "float32", np.nan),
            ("unwrapped_phase_defo", "float32", np.nan),
        ):
            _create(root, name, (0, 0, 4, height, width), dtype,
                    (axis, "edge", "pol", "y", "x"),
                    chunks=(1, 1, 1, cy, cx), shards=(1, 4, 1, sy, sx),
                    fill_value=fill)
        _create(root, "pair_present", (0, 0), "bool",
                (axis, "edge"), chunks=(128, 64), fill_value=False)
        _create(root, "pol_present", (0, 0, 4), "bool",
                (axis, "edge", "pol"), chunks=(128, 64, 4), fill_value=False)
        for name in ("reference_product", "secondary_product"):
            _create(root, name, (0, 0), "str", (axis, "edge"),
                    chunks=(128, 64), fill_value="")
        for name in ("reference_step", "secondary_step"):
            _create(root, name, (0, 0), "int64", (axis, "edge"),
                    chunks=(128, 64), fill_value=-1)
        _create(root, "edge_count", (0,), "int64", (axis,),
                chunks=(1024,), fill_value=0)
        for name in ("series_id", "modality_id", "cell_id", "swath"):
            _create(root, name, (0,), "str", (axis,), chunks=(1024,), fill_value="")
        _create(root, "epsg", (0,), "int32", (axis,), chunks=(1024,), fill_value=-1)
        _create(root, "transform", (0, 6), "float64", (axis, "affine_coefficient"),
                chunks=(1024, 6), fill_value=np.nan)
    _create(root, "step_count", (0,), "int64", (axis,),
            chunks=(1024,), fill_value=0)
    _coordinates(root, "step" if kind == "acquisitions" else "edge", resolution=resolution)
    return root


def allocate_sequence(
    acquisitions, pairs, plan, *, epsg, transform, tracks=None, validate_only=False,
):
    """Append or resolve a stable source-tuple row in both shared stores."""
    for group, role in ((acquisitions, "acquisitions"), (pairs, "pairs")):
        if group.attrs.get("role") != role:
            raise ValueError(f"Expected shared {role} store")
    key = tuple(str(plan[name]) for name in ("series_id", "modality_id", "cell_id", "swath"))
    aq_keys = [tuple(str(acquisitions[name][row]) for name in ("series_id", "modality_id", "cell_id", "swath"))
               for row in range(acquisitions["cell_id"].shape[0])]
    pair_keys = [tuple(str(pairs[name][row]) for name in ("series_id", "modality_id", "cell_id", "swath"))
                 for row in range(pairs["cell_id"].shape[0])]
    if aq_keys != pair_keys:
        raise ValueError("Acquisition/pair source sequence rows disagree")
    products = [str(row["product_name"]) for row in plan["products"]]
    times = [int(row["time_ns"]) if "time_ns" in row else
             sensing_time_ns(row["product_name"], row.get("time")) for row in plan["products"]]
    count = len(products)
    if not count or len(set(products)) != count:
        raise ValueError("A source plan requires one or more distinct products")
    edges = planned_edges(plan)
    track_values = list(tracks) if tracks is not None else [""] * count
    if len(track_values) != count:
        raise ValueError("Expected actual track coordinates for every planned product")
    index = aq_keys.index(key) if key in aq_keys else next((
        row for row, existing in enumerate(aq_keys)
        if existing[2:] == key[2:]
        and acquisitions["product_name"][row, :int(acquisitions["step_count"][row])].tolist() == products
    ), None)
    if index is not None:
        if (int(acquisitions["step_count"][index]) != count
                or acquisitions["product_name"][index, :count].tolist() != products
                or acquisitions["time"][index, :count].tolist() != times
                or int(pairs["step_count"][index]) != count
                or int(pairs["edge_count"][index]) != len(edges)
                or pairs["reference_step"][index, :len(edges)].tolist() !=
                   [edge["reference_step"] for edge in edges]
                or pairs["secondary_step"][index, :len(edges)].tolist() !=
                   [edge["secondary_step"] for edge in edges]):
            raise ValueError("Existing sequence conflicts with its frozen source plan")
        for group in (acquisitions, pairs):
            if int(group["epsg"][index]) != int(epsg) or not np.array_equal(
                    group["transform"][index, :], transform):
                raise ValueError("Existing sequence has conflicting canonical geometry")
        return index
    for existing in aq_keys:
        if existing[2:] == key[2:]:
            prior = set(acquisitions["product_name"][aq_keys.index(existing), :].tolist())
            overlap = prior.intersection(products)
            if overlap:
                raise ValueError(f"Overlapping (product,cell,swath) ownership: {sorted(overlap)}")
    if validate_only:
        return None
    index = len(aq_keys)
    for group, axis, extent in ((acquisitions, "step", count), (pairs, "edge", len(edges))):
        capacity = max(group[axis].shape[0], extent)
        for _, array in _arrays(group):
            dims = tuple(array.metadata.dimension_names or ())
            shape = list(array.shape)
            if axis in dims:
                shape[dims.index(axis)] = capacity
            if dims and dims[0] == "sequence":
                shape[0] = index + 1
            if tuple(shape) != array.shape:
                array.resize(tuple(shape))
        group[axis][:] = np.arange(capacity, dtype=np.int64)
    for group in (acquisitions, pairs):
        for name, value in zip(("series_id", "modality_id", "cell_id", "swath"), key):
            group[name][index] = value
        group["epsg"][index] = int(epsg)
        group["transform"][index, :] = transform
        group["step_count"][index] = count
    acquisitions["product_name"][index, :count] = products
    acquisitions["track"][index, :count] = track_values
    acquisitions["time"][index, :count] = times
    pairs["edge_count"][index] = len(edges)
    for edge in edges:
        e, ref, sec = edge["edge_index"], edge["reference_step"], edge["secondary_step"]
        pairs["reference_step"][index, e] = ref
        pairs["secondary_step"][index, e] = sec
        pairs["reference_product"][index, e] = products[ref]
        pairs["secondary_product"][index, e] = products[sec]
        # Endpoint identity and time remain derivable from acquisition coordinates.
    if (acquisitions["product_name"][index, :count].tolist() != products
            or acquisitions["time"][index, :count].tolist() != times
            or pairs["reference_step"][index, :len(edges)].tolist() !=
               [edge["reference_step"] for edge in edges]
            or pairs["secondary_step"][index, :len(edges)].tolist() !=
               [edge["secondary_step"] for edge in edges]):
        raise ValueError("Sequence allocation read-back verification failed")
    return index


def allocate_terrain(terrain, *, cell_id, track, swath, source_acquisition_id,
                     epsg, transform):
    """Resolve or append a stable terrain row keyed by cell/track/swath."""
    if terrain.attrs.get("role") != "terrain":
        raise ValueError("Expected the shared terrain store")
    keys = list(zip(terrain["cell_id"][:].tolist(), terrain["track"][:].tolist(),
                    terrain["swath"][:].tolist()))
    key = (str(cell_id), str(track), str(swath))
    if key in keys:
        index = keys.index(key)
        if (int(terrain["epsg"][index]) != int(epsg)
                or tuple(terrain["transform"][index, :]) != tuple(transform)):
            raise ValueError("Terrain origin/shape/CRS differs from its fixed grid")
        return index
    index = len(keys)
    for _, array in _arrays(terrain):
        dims = tuple(array.metadata.dimension_names or ())
        if dims and dims[0] == "terrain_sample":
            array.resize((index + 1, *array.shape[1:]))
    for name, value in (
        ("cell_id", cell_id), ("track", track), ("swath", swath),
        ("source_acquisition_id", source_acquisition_id),
    ):
        terrain[name][index] = str(value)
    terrain["epsg"][index] = int(epsg)
    terrain["transform"][index, :] = transform
    return index


def publish_terrain(terrain, *, sample_index, elevation, valid):
    """Publish first terrain values once; later compatible observations reuse them."""
    data = np.asarray(elevation, dtype=np.float32)
    support = np.asarray(valid, dtype=bool)
    expected_shape = tuple(terrain["elevation"].shape[-2:])
    if data.shape != expected_shape or support.shape != expected_shape:
        raise ValueError("Terrain raster shape differs from canonical cell")
    if not 0 <= sample_index < terrain["terrain_present"].shape[0]:
        raise IndexError("Terrain row selector is out of range")
    if terrain["terrain_present"][sample_index]:
        previous_support = terrain["valid"][sample_index]
        if np.any(support & ~previous_support):
            raise ValueError("Existing shared terrain lacks required valid DEM samples")
        return False
    terrain["elevation"][sample_index] = data
    terrain["valid"][sample_index] = support
    if (not np.array_equal(terrain["elevation"][sample_index], data, equal_nan=True)
            or not np.array_equal(terrain["valid"][sample_index], support)):
        raise ValueError("Terrain read-back verification failed")
    terrain["terrain_present"][sample_index] = True
    return True


def publish_slot(group, *, row, slot, kind, polarization_data, required_arrays,
                 identity, terrain_sample_index=None):
    """Write one acquisition step or pair edge and set its presence last.

    ``polarization_data`` maps array names to polarization-indexed plane arrays.
    It is intentionally strict and only supports the core arrays defined by the
    shared schema; optional variable registration is handled separately.
    """
    if kind not in {"acquisition", "pair"}:
        raise ValueError("kind must be acquisition or pair")
    if not 0 <= int(row) < group["cell_id"].shape[0]:
        raise IndexError("Shared-array sequence selector is outside the planned axes")
    limit = int(group["step_count" if kind == "acquisition" else "edge_count"][row])
    if not 0 <= int(slot) < limit:
        raise IndexError("Shared-array selector is outside the planned axes")
    expected_identity = (
        group["product_name"][row, slot] if kind == "acquisition"
        else f"{group['reference_product'][row, slot]}__{group['secondary_product'][row, slot]}"
    )
    if str(identity) != str(expected_identity):
        raise ValueError(f"Slot identity mismatch: expected {expected_identity!r}, got {identity!r}")
    presence_name = "observation_present" if kind == "acquisition" else "pair_present"
    if bool(group[presence_name][row, slot]):
        for name, pol_planes in polarization_data.items():
            array = group[name]
            for pol_index, plane in pol_planes.items():
                selector = ((row, slot, int(pol_index), slice(None), slice(None)))
                if not np.array_equal(array[selector], plane, equal_nan=True):
                    raise ValueError(f"Conflicting already-published slot data: {name}")
        return False
    missing = set(required_arrays) - set(polarization_data)
    if missing:
        raise ValueError(f"Required slot arrays were not supplied: {sorted(missing)}")
    if kind == "acquisition":
        if not {"gslc", "finite_support"} <= set(polarization_data):
            raise ValueError("An acquisition requires GSLC and finite-support arrays")
        if set(polarization_data["gslc"]) != set(polarization_data["finite_support"]):
            raise ValueError("GSLC and support polarization sets differ")
    else:
        if "interferogram" not in polarization_data:
            raise ValueError("A pair requires a complex interferogram")
        pair_required = {"interferogram", "coherence", "finite_support",
                         "unwrapped_phase_topo", "unwrapped_phase_defo"}
        if not pair_required <= set(polarization_data):
            raise ValueError("A pair requires core signal, coherence, and both unwrap outputs")
        pol_sets = [set(polarization_data[name]) for name in pair_required]
        if any(pols != pol_sets[0] for pols in pol_sets[1:]):
            raise ValueError("Pair science polarization sets differ")
    for name, pol_planes in polarization_data.items():
        if name not in group:
            raise ValueError(f"Shared variable is not registered: {name}")
        array = group[name]
        for pol_index, plane in pol_planes.items():
            selector = (row, slot, int(pol_index), slice(None), slice(None))
            _write_raster_slot(array, row, slot, int(pol_index), plane)
    mask_slot = group["pol_present"][row, slot]
    mask_slot[:] = False
    for pol_planes in polarization_data.values():
        for pol_index in pol_planes:
            mask_slot[int(pol_index)] = True
    _write_coordinate_slot(group["pol_present"], row, slot, mask_slot)
    if kind == "acquisition" and terrain_sample_index is not None:
        _write_coordinate_slot(
            group["terrain_sample_index"], row, slot, int(terrain_sample_index),
        )
    _write_coordinate_slot(group[presence_name], row, slot, True)
    return True


def _optional_attributes(attributes):
    """Keep declarations swath-independent; swath is a sequence coordinate."""
    attributes = dict(attributes or {})
    # Native TOPS feature suffixes carry the swath used to generate the band.
    # A shared variable spans IW1/IW2/IW3 rows, so this is not a global property.
    # Preserve the polarization and every scientific estimator parameter.
    match = re.fullmatch(r"IW[123]_(HH|HV|VH|VV)", str(attributes.get("subap_group", "")))
    if match:
        attributes["subap_group"] = match[1]
    return attributes


def register_optional_array(group, variable_path, *, dtype, attributes=None):
    """Register a late optional raster and production mask in one store.

    Earlier sequence slots inherit the declared fill and false availability;
    no historical values are fabricated.
    """
    role = group.attrs.get("role")
    if role not in {"acquisitions", "pairs"}:
        raise ValueError("Optional science fields belong to acquisition or pair stores")
    parts = str(variable_path).split("/")
    if not parts or any(part in {"", ".", ".."} for part in parts):
        raise ValueError("Unsafe optional variable path")
    attributes = _optional_attributes(attributes)
    availability_path = "/".join(("availability", *parts))
    for path, is_mask in ((variable_path, False), (availability_path, True)):
        parent_name, _, leaf = path.rpartition("/")
        parent = group.require_group(parent_name) if parent_name else group
        if leaf in parent:
            array = parent[leaf]
            expected = attributes if not is_mask else {}
            if dict(array.attrs) != expected:
                raise ValueError(f"Conflicting optional field declaration: {path}")
            if np.dtype(array.dtype) != np.dtype("bool" if is_mask else dtype):
                raise ValueError(f"Conflicting optional field dtype: {path}")
            continue
        count = group["cell_id"].shape[0]
        if is_mask:
            shape = (count, group["step" if role == "acquisitions" else "edge"].shape[0])
            dims = ("sequence", "step" if role == "acquisitions" else "edge")
            chunks = (128, 64)
            fill = False
        elif role == "acquisitions":
            h, w = group.attrs["shape"]
            shape = (count, group["step"].shape[0], h, w)
            dims = ("sequence", "step", "y", "x")
            cy, sy = _spatial_layout(h)
            cx, sx = _spatial_layout(w)
            chunks, shards, fill = (1, 1, cy, cx), (1, 4, sy, sx), np.nan
        else:
            raise ValueError("Pair optional raster registration requires explicit polarization semantics")
        kwargs = dict(shape=shape, dtype="bool" if is_mask else dtype,
                      dimension_names=dims, chunks=chunks,
                      fill_value=fill, attributes={} if is_mask else (attributes or {}),
                      config={"write_empty_chunks": False})
        if not is_mask:
            kwargs["shards"] = shards
            kwargs["compressors"] = [ZstdCodec(level=3)]
        parent.create_array(leaf, **kwargs)
    return variable_path, availability_path


def write_optional_slot(group, variable_path, *, row, slot, data):
    """Write/read-back an optional acquisition raster, then mark production."""
    if variable_path not in group:
        variable_path, availability_path = register_optional_array(
            group, variable_path, dtype=np.asarray(data).dtype)
    else:
        availability_path = "/".join(("availability", *str(variable_path).split("/")))
    if group.attrs.get("role") != "acquisitions":
        raise ValueError("This writer currently supports acquisition optional fields only")
    if (not 0 <= row < group["cell_id"].shape[0]
            or not 0 <= slot < int(group["step_count"][row])):
        raise IndexError("Optional raster selector is outside the sequence")
    target = group[variable_path]
    value = np.asarray(data)
    if value.shape != tuple(target.shape[-2:]):
        raise ValueError("Optional raster shape differs from the canonical patch")
    availability = group[availability_path]
    if availability[row, slot]:
        if not np.array_equal(target[row, slot, :, :], value, equal_nan=True):
            raise ValueError(f"Conflicting produced optional raster: {variable_path}")
        return
    target[row, slot, :, :] = value
    if not np.array_equal(target[row, slot, :, :], value, equal_nan=True):
        raise ValueError(f"Optional raster read-back failed: {variable_path}")
    availability[row, slot] = True


def consolidate_store(path):
    """Consolidate native Zarr node metadata for readers."""
    zarr.consolidate_metadata(str(path), zarr_format=3)
    return zarr.open_group(str(path), mode="r", use_consolidated=True)


def _coordinates(group, axis, *, resolution=10.0):
    if axis != "terrain_sample":
        _create(group, "pol", (4,), "str", ("pol",), chunks=(4,), fill_value="")
        group["pol"][:] = POLARIZATIONS
    _create(group, "x", (group.attrs["shape"][1],), "float64", ("x",),
            chunks=(group.attrs["shape"][1],), fill_value=np.nan,
            attrs={"description": "cell-local pixel-centre offsets in metres"})
    _create(group, "y", (group.attrs["shape"][0],), "float64", ("y",),
            chunks=(group.attrs["shape"][0],), fill_value=np.nan,
            attrs={"description": "cell-local pixel-centre offsets in metres"})
    group["x"][:] = (np.arange(group.attrs["shape"][1]) + 0.5) * resolution
    group["y"][:] = -(np.arange(group.attrs["shape"][0]) + 0.5) * resolution
    if axis == "step":
        _create(group, "step", (0,), "int64", ("step",), chunks=(1024,), fill_value=-1)
    elif axis == "edge":
        _create(group, "edge", (0,), "int64", ("edge",), chunks=(1024,), fill_value=-1)
