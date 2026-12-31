"""Use WorldSAR database.parquet/pairs.parquet grouping without copying rasters."""
from __future__ import annotations

from collections import defaultdict
from pathlib import Path
import re

import pyarrow as pa
import pyarrow.parquet as pq

from sarpyx.utils.timeseries_metadata import product_id
from sarpyx.utils._parquet import replace_parquet_atomically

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
    edges = plan.get("edges")
    if not isinstance(edges, list):
        raise ValueError("A frozen sequence plan must contain its requested edge list")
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
                  pairing="both", edges=None):
    """Resolve stable selectors for a nonempty ordered acquisition sequence.

    Each item is a mapping with ``product_name`` and ``time``. Ordering is
    preserved when supplied by source membership; callers without source order
    must sort by UTC time and product identity before calling.
    """
    if not all((series_id, modality_id, cell_id, swath)):
        raise ValueError("Source sequence keys are required")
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
        "cell_id": str(cell_id), "swath": str(swath),
    }
    planned_products = []
    for index, row in enumerate(products):
        planned_products.append({
            **row, "series_id": str(series_id),
            "modality_id": str(modality_id), "cell_id": str(cell_id),
            "swath": str(swath), "step_index": index,
            "modality": str(row.get("modality", "S1")),
            "acquisition_mode": str(row.get(
                "acquisition_mode", "IW" if "_IW_" in names[index] else "",
            )),
            "source_datetime": times[index].isoformat()
            if hasattr(times[index], "isoformat") else str(times[index]),
            "product_name": names[index], "time": times[index],
        })
    if edges is None:
        edges = []
        for edge in pair_graph(len(products), pairing):
            reference = planned_products[edge["reference_step"]]
            secondary = planned_products[edge["secondary_step"]]
            edges.append({
                **edge, "series_id": str(series_id),
                "modality_id": str(modality_id),
                "modality": str(reference.get("modality", "S1")),
                "acquisition_mode": str(reference.get("acquisition_mode", "")),
                "pair_name": f"{names[edge['reference_step']]}__{names[edge['secondary_step']]}",
                "master_product_name": names[edge["reference_step"]],
                "slave_product_name": names[edge["secondary_step"]],
                "master_datetime": planned_products[edge["reference_step"]]["source_datetime"],
                "slave_datetime": planned_products[edge["secondary_step"]]["source_datetime"],
                "source_relative_path": None,
                "membership_source": "database.parquet:endpoint_intersection",
            })
    return {
        **identity,
        "products": planned_products,
        "edges": edges,
    }


def plan_source_sequences(database, pairs, *, modality_id, grid, swaths=None,
                          source_order=None, pairing="both", cell_ids=None,
                          product_names=None):
    """Resolve source membership/order before workers launch.

    The source database remains read-only. When no explicit source order mapping
    is supplied, products are sorted by UTC sensing time and then product ID.
    """
    available = set(pq.read_schema(database).names)
    columns = ["major_tom_id", "modality_id", "modality", "product_name",
               "datetime", "acquisition_mode"]
    if "relative_path" in available:
        columns.append("relative_path")
    if source_order is None:
        source_order_column = next(
            (name for name in ("sequence_order", "step_index", "sequence_index", "order")
             if name in available),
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
    if product_names is not None:
        identifiers = [product_id(value) for value in product_names]
        spellings = [name + suffix for name in identifiers
                     for suffix in ("", ".SAFE", ".zip", ".SAFE.zip")]
        filters.append(("product_name", "in", spellings))
    table = pq.read_table(database, columns=columns, filters=filters)
    rows = table.to_pylist()
    if not rows:
        raise ValueError(f"No source memberships for modality {modality_id}")
    pair_schema = set(pq.read_schema(pairs).names)
    pair_columns = ["series_id", "major_tom_id", "modality_id", "modality",
                    "acquisition_mode", "pair_name", "master_product_name",
                    "slave_product_name", "master_datetime", "slave_datetime"]
    relative_path_column = "relative_path" if "relative_path" in pair_schema else None
    if relative_path_column:
        pair_columns.append(relative_path_column)
    pair_filters = [
        ("modality", "=", "S1"), ("modality_id", "=", str(modality_id)),
    ]
    if cell_ids is not None:
        pair_filters.append(("major_tom_id", "in", list(cell_ids)))
    if product_names is not None:
        pair_filters.extend([
            ("master_product_name", "in", spellings),
            ("slave_product_name", "in", spellings),
        ])
    pair_rows = pq.read_table(
        pairs, columns=pair_columns, filters=pair_filters,
    ).to_pylist()
    series_by_modality = {}
    pair_memberships = {}
    for pair in pair_rows:
        group = _safe(pair["series_id"])
        previous = series_by_modality.setdefault(pair["modality_id"], group)
        if previous != group:
            raise ValueError(f"Conflicting series IDs for {pair['modality_id']}")
        key = (
            str(pair["major_tom_id"]), product_id(pair["master_product_name"]),
            product_id(pair["slave_product_name"]),
        )
        normalized = {
            "pair_name": pair["pair_name"],
            "master_datetime": pair["master_datetime"].isoformat(),
            "slave_datetime": pair["slave_datetime"].isoformat(),
            "source_relative_path": pair.get(relative_path_column),
            "membership_source": "pairs.parquet",
        }
        previous_pair = pair_memberships.setdefault(key, normalized)
        if previous_pair != normalized:
            raise ValueError(f"Conflicting explicit pair membership for {key}")
    series_id = series_by_modality.get(
        str(modality_id), str(modality_id).split("_", 1)[-1],
    )
    grouped = defaultdict(dict)
    modes = defaultdict(set)
    observed_order = {}
    for row in rows:
        cell = _safe(row["major_tom_id"])
        modes[cell].add(str(row.get("acquisition_mode") or "").upper())
        name = product_id(row["product_name"])
        time = row["datetime"]
        record = {
            "product_name": name, "time": time,
            "modality": str(row["modality"]),
            "acquisition_mode": str(row["acquisition_mode"]),
            "source_relative_path": row.get("relative_path"),
            "membership_source": "database.parquet",
        }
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
            grid_cell = grid[cell]
            if getattr(grid_cell, "grid_cell", None) != cell:
                raise ValueError(f"Planning requires decoded grid object for {cell}")
            owner_products = products
            owner_names = [product["product_name"] for product in owner_products]
            base_edges = pair_graph(len(owner_products), pairing)
            resolved_edges = []
            for edge in base_edges:
                reference = owner_products[edge["reference_step"]]
                secondary = owner_products[edge["secondary_step"]]
                pair_key = (cell, reference["product_name"], secondary["product_name"])
                resolved = pair_memberships.get(pair_key)
                edge_membership = {
                    "series_id": series_id, "modality_id": str(modality_id),
                    "modality": str(reference["modality"]),
                    "acquisition_mode": str(reference["acquisition_mode"]),
                    "pair_name": f"{reference['product_name']}__{secondary['product_name']}",
                    "master_product_name": reference["product_name"],
                    "slave_product_name": secondary["product_name"],
                    "master_datetime": reference["time"].isoformat(),
                    "slave_datetime": secondary["time"].isoformat(),
                    "source_relative_path": None,
                    "membership_source": "database.parquet:endpoint_intersection",
                }
                if resolved is not None:
                    edge_membership.update(resolved)
                resolved_edges.append({**edge, **edge_membership})
            plan = plan_sequence(
                products, series_id=series_id, modality_id=modality_id,
                cell_id=cell, swath=swath, pairing=pairing, edges=resolved_edges,
            )
            for product in products:
                owner = (product["product_name"], cell, swath)
                if owner in seen_ownership:
                    raise ValueError(f"Overlapping sequence ownership: {owner}")
                seen_ownership.add(owner)
            plans.append(plan)
    return plans


def plan_products_from_source(database, pairs, products, *, grid, swaths=None, pairing="both"):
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
    for modality_id in modality_ids:
        for plan in plan_source_sequences(
            database, pairs, modality_id=modality_id, grid=grid,
            swaths=swaths, pairing=pairing, cell_ids=grid.keys(),
            product_names=identifiers,
        ):
            plans.append(plan)
    if not plans:
        raise ValueError("No sequence plans resolved from source memberships")
    return coalesce_source_sequences(plans)


def coalesce_source_sequences(plans):
    """Share compatible physical sequences; retain each AOI as an index membership."""
    sequences, owners = {}, {}
    for plan in plans:
        names = tuple(row["product_name"] for row in plan["products"])
        key = (plan["cell_id"], plan["swath"], names)
        for name in names:
            owner = (name, plan["cell_id"], plan["swath"])
            if owners.setdefault(owner, key) != key:
                raise ValueError(f"Overlapping observations have incompatible frozen sequences: {owner}")
        membership = {name: plan[name] for name in ("series_id", "modality_id")}
        if key not in sequences:
            sequences[key] = {**plan, "memberships": [membership]}
            continue
        previous = sequences[key]
        for field in ("products", "edges"):
            def science_rows(rows):
                return [{name: value for name, value in row.items()
                         if name not in {"series_id", "modality_id"}} for row in rows]
            if science_rows(previous[field]) != science_rows(plan[field]):
                raise ValueError(f"Incompatible shared source {field} for {key[:2]}")
        if membership not in previous["memberships"]:
            previous["memberships"].append(membership)
    for sequence in sequences.values():
        if len(sequence["memberships"]) == 1:
            sequence.pop("memberships")
    return list(sequences.values())


def full_swath_sequences(plans, products, grids):
    """Keep whole sequences covered by one common swath at every acquisition."""
    from sarpyx.snapflow.tile_selection import fully_covered_swath_cells

    paths = {product_id(path): Path(path) for path in products}
    for path in paths.values():
        if not path.exists():
            raise FileNotFoundError(f"Coverage metadata product not found: {path}")
    coverage = {}
    eligible = []
    for plan in plans:
        if plan["swath"] not in {"IW1", "IW2", "IW3"}:
            raise ValueError("Full single-swath selection requires Sentinel-1 IW products")
        for product in plan["products"]:
            name, swath = product["product_name"], plan["swath"]
            if name not in paths:
                raise ValueError(f"Coverage metadata is missing for {name}")
            if (name, swath) not in coverage:
                coverage[name, swath] = fully_covered_swath_cells(paths[name], swath, grids)
            if plan["cell_id"] not in coverage[name, swath]:
                break
        else:
            eligible.append(plan)
    # A full cell is represented in one swath only, consistently over time.
    # IW order breaks a tie deterministically; swaths are never mosaicked.
    selected = {}
    for plan in sorted(eligible, key=lambda value: value["swath"]):
        names = tuple(row["product_name"] for row in plan["products"])
        selected.setdefault((plan["cell_id"], names), plan)
    retained = list(selected.values())
    excluded = sorted({plan["cell_id"] for plan in plans} -
                      {plan["cell_id"] for plan in retained})
    return retained, excluded


SERIES_SCHEMA = pa.schema([
    *[(name, pa.string()) for name in (
        "cell_id", "swath", "kind", "observation_id", "uri",
        "series_id", "modality_id", "modality", "acquisition_mode",
        "physical_series_id", "physical_modality_id",
        "source_datetime", "pair_name", "master_datetime", "slave_datetime",
        "source_relative_path", "membership_source",
        "metadata_uri", "terrain_uri",
        "product_name", "master_product_name", "slave_product_name",
    )],
    ("sequence_index", pa.int64()), ("step_index", pa.int64()),
    ("edge_index", pa.int64()), ("terrain_sample_index", pa.int64()),
])


def _safe(value):
    value = str(value)
    if not re.fullmatch(r"[A-Za-z0-9_.-]+", value) or value in {".", ".."}:
        raise ValueError(f"Unsafe source grouping ID: {value!r}")
    return value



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
    replace_parquet_atomically(target, table)
    return target
