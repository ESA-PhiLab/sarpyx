"""Use WorldSAR database.parquet/pairs.parquet grouping without copying rasters."""
from __future__ import annotations

from collections import defaultdict
from pathlib import Path
import re
import tempfile

import pyarrow as pa
import pyarrow.parquet as pq

from sarpyx.utils.timeseries_metadata import product_id

def pair_graph(step_count, pairing="both"):
    """Return requested first-reference/consecutive edges for any sequence length.

    Edges are zero-based, ordered by (reference, secondary). Network membership
    is derived from these endpoints.
    """
    if isinstance(step_count, bool) or not isinstance(step_count, int) or step_count < 1:
        raise ValueError("A sequence requires a positive integer number of steps")
    if pairing not in {"both", "reference", "adjacent"}:
        raise ValueError("pairing must be both, reference or adjacent")
    edges = set()
    if pairing in {"both", "reference"}:
        edges.update((0, secondary) for secondary in range(1, step_count))
    if pairing in {"both", "adjacent"}:
        edges.update((step, step + 1) for step in range(step_count - 1))
    result = [
        {
            "edge_index": index,
            "reference_step": reference,
            "secondary_step": secondary,
        }
        for index, (reference, secondary) in enumerate(sorted(edges))
    ]
    return result


def planned_edges(plan):
    """Validate a sequence's stable, explicitly addressed pair endpoints."""
    count = len(plan.get("products", []))
    if count < 1:
        raise ValueError("A sequence requires at least one product")
    edges = plan.get("edges", pair_graph(count))
    seen = set()
    for index, edge in enumerate(edges):
        ref, sec = edge.get("reference_step"), edge.get("secondary_step")
        if (edge.get("edge_index") != index
                or isinstance(ref, bool) or not isinstance(ref, int)
                or isinstance(sec, bool) or not isinstance(sec, int)
                or not 0 <= ref < sec < count or (ref, sec) in seen):
            raise ValueError("Invalid or duplicate planned pair endpoints/selectors")
        seen.add((ref, sec))
    return edges


def plan_sequence(products, *, series_id, modality_id, cell_id, swath,
                  grid, pairing="both"):
    """Resolve stable selectors for a nonempty ordered acquisition sequence.

    Each item is a mapping with ``product_name`` and ``time``. Ordering is
    preserved when supplied by source membership; callers without source order
    must sort by UTC time and product identity before calling.
    """
    if not all((series_id, modality_id, cell_id, swath)):
        raise ValueError("Source sequence keys are required")
    from sarpyx.utils.timeseries_grid import grid_from_plan_record

    resolved_grid = grid_from_plan_record(grid)
    if resolved_grid.grid_cell != str(cell_id):
        raise ValueError("Frozen official grid cell ID differs from sequence cell")
    grid = resolved_grid.to_plan_record()
    products = list(products)
    if not products:
        raise ValueError("A sequence requires at least one product")
    names = [product_id(row["product_name"]) for row in products]
    if len(set(names)) != len(names):
        raise ValueError("A sequence must contain distinct product identities")
    times = [row.get("time") for row in products]
    if any(value is None for value in times):
        raise ValueError("Every planned product requires its expected sensing time")
    identity = {
        "series_id": str(series_id), "modality_id": str(modality_id),
        "cell_id": str(cell_id), "swath": str(swath), "grid": dict(grid),
    }
    return {
        **identity,
        "products": [
            {"step_index": index, "product_name": name, "time": times[index]}
            for index, name in enumerate(names)
        ],
        "edges": pair_graph(len(products), pairing),
    }


def plan_source_sequences(database, *, modality_id, grid, swaths=None,
                          source_order=None, pairing="both", cell_ids=None):
    """Resolve source membership/order before workers launch.

    The source database remains read-only. When no explicit source order mapping
    is supplied, products are sorted by UTC sensing time and then product ID.
    """
    columns = ["major_tom_id", "modality_id", "product_name", "datetime",
               "acquisition_mode"]
    if source_order is None:
        source_order_column = next(
            (name for name in ("sequence_order", "step_index", "sequence_index", "order")
             if name in pq.read_schema(database).names),
            None,
        )
    else:
        source_order_column = None
    if source_order_column:
        columns.append(source_order_column)
    filters = [
        ("modality", "=", "S1"), ("modality_id", "=", str(modality_id)),
    ]
    if cell_ids is not None:
        filters.append(("major_tom_id", "in", list(cell_ids)))
    table = pq.read_table(database, columns=columns, filters=filters)
    rows = table.to_pylist()
    if not rows:
        raise ValueError(f"No source memberships for modality {modality_id}")
    series_id = str(modality_id).split("_", 1)[-1]
    grouped = defaultdict(dict)
    modes = defaultdict(set)
    observed_order = {}
    for row in rows:
        cell = _safe(row["major_tom_id"])
        modes[cell].add(str(row.get("acquisition_mode") or "").upper())
        name = product_id(row["product_name"])
        time = row["datetime"]
        record = {"product_name": name, "time": time}
        if source_order_column:
            order = row.get(source_order_column)
            if order is None:
                raise ValueError(f"Missing explicit source order for {name}")
            prior_order = observed_order.setdefault(name, order)
            if prior_order != order:
                raise ValueError(f"Conflicting source order for product {name}")
        prior = grouped[cell].get(name)
        if prior is not None and prior != record:
            raise ValueError(f"Ambiguous source membership for {cell}/{name}")
        grouped[cell][name] = record
    plans = []
    seen_ownership = set()
    for cell in sorted(grouped):
        if len(modes[cell]) != 1:
            raise ValueError(f"Ambiguous acquisition mode for source cell {cell}")
        products = list(grouped[cell].values())
        if source_order is not None:
            try:
                products.sort(key=lambda product: source_order[product["product_name"]])
            except KeyError as error:
                raise ValueError(f"Missing explicit source order for {error.args[0]}") from error
        elif source_order_column:
            products.sort(key=lambda product: observed_order[product["product_name"]])
            order_values = [observed_order[product["product_name"]] for product in products]
            if len(set(order_values)) != len(order_values):
                raise ValueError(f"Ambiguous source sequence order for {modality_id}/{cell}")
        else:
            products.sort(key=lambda product: (product["time"], product["product_name"]))
        mode = next(iter(modes[cell]))
        planned_swaths = swaths or (("IW1", "IW2", "IW3") if mode == "IW" else (mode,))
        for swath in planned_swaths:
            if cell not in grid:
                raise ValueError(f"No frozen official grid record for membership cell {cell}")
            plan = plan_sequence(
                products, series_id=series_id, modality_id=modality_id,
                cell_id=cell, swath=swath, grid=grid[cell], pairing=pairing,
            )
            for product in products:
                owner = (product["product_name"], cell, swath)
                if owner in seen_ownership:
                    raise ValueError(f"Overlapping sequence ownership: {owner}")
                seen_ownership.add(owner)
            plans.append(plan)
    return plans


def plan_products_from_source(database, products, *, grid, swaths=None, pairing="both"):
    """Resolve only requested products, using their ordinary source order."""
    identifiers = [product_id(value) for value in products]
    if not identifiers or len(set(identifiers)) != len(identifiers):
        raise ValueError("Task input must contain one or more distinct products")
    spellings = [item + suffix for item in identifiers
                 for suffix in ("", ".SAFE", ".zip", ".SAFE.zip")]
    rows = pq.read_table(
        database, columns=["modality_id", "product_name"],
        filters=[("modality", "=", "S1"), ("product_name", "in", spellings)],
    ).to_pylist()
    modality_ids = sorted({row["modality_id"] for row in rows})
    if not modality_ids:
        raise ValueError("No task products have source memberships")
    missing = set(identifiers) - {product_id(row["product_name"]) for row in rows}
    if missing:
        raise ValueError(f"Task products have no source memberships: {sorted(missing)}")
    plans = []
    ownership = {}
    for modality_id in modality_ids:
        for plan in plan_source_sequences(
            database, modality_id=modality_id, grid=grid,
            swaths=swaths, pairing=pairing, cell_ids=grid.keys(),
        ):
            selected = [row for row in plan["products"] if row["product_name"] in identifiers]
            if not selected:
                continue
            plan = plan_sequence(
                selected, series_id=plan["series_id"], modality_id=plan["modality_id"],
                cell_id=plan["cell_id"], swath=plan["swath"],
                grid=grid[plan["cell_id"]],
                pairing=pairing,
            )
            planned = [row["product_name"] for row in plan["products"]]
            for product in planned:
                owner = (product, plan["cell_id"], plan["swath"])
                previous = ownership.setdefault(owner, (
                    plan["series_id"], plan["modality_id"], plan["cell_id"], plan["swath"]))
                if previous != (plan["series_id"], plan["modality_id"], plan["cell_id"], plan["swath"]):
                    raise ValueError(f"Overlapping source sequence ownership: {owner}")
            plans.append(plan)
    if not plans:
        raise ValueError("No sequence plans resolved from source memberships")
    return plans


SERIES_SCHEMA = pa.schema([
    *[(name, pa.string()) for name in (
        "cell_id", "swath", "kind", "observation_id", "asset_id", "uri",
        "series_id", "modality_id", "modality", "acquisition_mode",
        "source_datetime", "pair_name", "master_datetime", "slave_datetime",
        "source_relative_path", "membership_source",
        "metadata_uri", "terrain_uri", "processing_fingerprint",
        "product_name", "master_product_name", "slave_product_name",
        "grid_source_identity", "grid_transform_gdal", "grid_revision",
    )],
    ("sequence_index", pa.int64()), ("step_index", pa.int64()),
    ("edge_index", pa.int64()), ("terrain_sample_index", pa.int64()),
    ("height", pa.int64()), ("width", pa.int64()),
    ("grid_epsg", pa.int64()), ("grid_height", pa.int64()),
    ("grid_width", pa.int64()),
])


def _safe(value):
    value = str(value)
    if not re.fullmatch(r"[A-Za-z0-9_.-]+", value) or value in {".", ".."}:
        raise ValueError(f"Unsafe source grouping ID: {value!r}")
    return value


class MembershipIndex:
    """Small projected index for the input acquisitions, not a spatial inference."""

    def __init__(self, database, pairs, acquisition_ids):
        self.ids = list(acquisition_ids)
        spellings = [name + suffix for name in self.ids for suffix in ("", ".SAFE", ".zip", ".SAFE.zip")]
        rows = pq.read_table(
            database,
            columns=["major_tom_id", "modality_id", "modality", "acquisition_mode",
                     "product_name", "datetime"],
            filters=[("modality", "=", "S1"), ("product_name", "in", spellings)],
        ).to_pylist()
        if not rows:
            raise ValueError("Input acquisitions have no memberships in database.parquet")
        found_ids = {product_id(row["product_name"]) for row in rows}
        missing = set(self.ids) - found_ids
        if missing:
            raise ValueError(f"Acquisitions missing from database.parquet: {sorted(missing)}")
        modality_ids = sorted({row["modality_id"] for row in rows})
        pair_rows = pq.read_table(
            pairs,
            columns=["series_id", "major_tom_id", "modality_id", "modality",
                     "acquisition_mode", "pair_name", "master_product_name",
                     "slave_product_name", "master_datetime", "slave_datetime",
                     "relative_path"],
            filters=[("modality", "=", "S1"), ("modality_id", "in", modality_ids)],
        ).to_pylist()
        series = {}
        for row in pair_rows:
            group = _safe(row["series_id"])
            previous = series.setdefault(row["modality_id"], group)
            if previous != group:
                raise ValueError(f"Conflicting series IDs for {row['modality_id']}")
        self.acquisitions = defaultdict(dict)
        self.pairs = defaultdict(dict)
        for row in rows:
            modality_id = _safe(row["modality_id"])
            group = series.get(modality_id)
            if group is None:
                # database.parquet has modality_id, not series_id. The source
                # schema encodes it as <modality>_<series_id>.
                prefix = row["modality"] + "_"
                if not modality_id.startswith(prefix):
                    raise ValueError(f"Cannot resolve source series for {modality_id}")
                group = _safe(modality_id[len(prefix):])
            membership = {
                "series_id": group, "modality_id": modality_id,
                "modality": _safe(row["modality"]),
                "acquisition_mode": row["acquisition_mode"],
                "source_datetime": row["datetime"].isoformat(),
            }
            key = (product_id(row["product_name"]), row["major_tom_id"])
            self.acquisitions[key][modality_id] = membership
        for row in pair_rows:
            reference, secondary = product_id(row["master_product_name"]), product_id(row["slave_product_name"])
            if [reference, secondary] != self.ids:
                continue
            key = (reference, secondary, row["major_tom_id"])
            self.pairs[key][row["modality_id"]] = {
                "series_id": _safe(row["series_id"]),
                "modality_id": _safe(row["modality_id"]),
                "modality": _safe(row["modality"]),
                "acquisition_mode": row["acquisition_mode"],
                "pair_name": row["pair_name"],
                "master_datetime": row["master_datetime"].isoformat(),
                "slave_datetime": row["slave_datetime"].isoformat(),
                "source_relative_path": row["relative_path"],
                "membership_source": "pairs.parquet",
            }

    def for_cell(self, cell):
        reference = self.acquisitions.get((self.ids[0], cell), {})
        if len(self.ids) == 1:
            return [{**row, "membership_source": "database.parquet"} for row in reference.values()]
        secondary = self.acquisitions.get((self.ids[1], cell), {})
        memberships = {}
        for modality_id in reference.keys() & secondary.keys():
            left, right = reference[modality_id], secondary[modality_id]
            memberships[modality_id] = {
                **{key: left[key] for key in ("series_id", "modality_id", "modality", "acquisition_mode")},
                "pair_name": "__".join(self.ids),
                "master_datetime": left["source_datetime"],
                "slave_datetime": right["source_datetime"],
                "source_relative_path": None,
                "membership_source": "database.parquet:endpoint_intersection",
            }
        # Explicit source pair membership takes precedence over inferred
        # membership for newly requested edges of the same source timeseries.
        memberships.update(self.pairs.get((*self.ids, cell), {}))
        return list(memberships.values())


def update_dataset_index(dataset, kind, rows):
    """Single finalizer, under dataset_lock; atomic replacement, stable row keys."""
    target = Path(dataset) / ("pairs.parquet" if kind == "pair" else "database.parquet")
    previous = pq.read_table(target).to_pylist() if target.exists() else []
    records = {}
    for row in [*previous, *rows]:
        key = tuple(row.get(name) for name in (
            "modality", "series_id", "observation_id", "swath", "cell_id"))
        normalized = {field.name: row.get(field.name) for field in SERIES_SCHEMA}
        if key in records and records[key] != normalized:
            raise ValueError(f"Conflicting dataset index row: {key}")
        records[key] = normalized
    table = pa.Table.from_pylist([records[key] for key in sorted(records)], schema=SERIES_SCHEMA)
    with tempfile.NamedTemporaryFile(dir=target.parent, delete=False) as stage:
        temporary = Path(stage.name)
    try:
        pq.write_table(table, temporary, compression="zstd")
        temporary.replace(target)
    finally:
        temporary.unlink(missing_ok=True)
    return target
