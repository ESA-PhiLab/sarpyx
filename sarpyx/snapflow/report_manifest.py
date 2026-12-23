"""Structured metadata for WorldSAR tiling results and report rendering."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from sarpyx.snapflow import config

TILING_MANIFEST_KEYS = (
    "name",
    "cuts_dir",
    "report_path",
    "grid_path",
    "cut_failed",
    "tile_writer",
    "source_wkt",
    "pre_tc_wkt",
    "post_tc_wkt",
    "report_source_wkt",
    "candidate_tile_geometries",
    "expected_tile_geometries",
    "candidate_tiles",
    "expected_tiles",
    "actual_tiles",
    "skipped_tiles",
    "partial_tiles",
    "failed_tiles",
    "missing_tiles",
    "extra_tiles",
    "crs_groups",
    "skipped_tile_reasons",
    "partial_tile_reasons",
)


def _json_safe(value):
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, dict):
        return {str(key): _json_safe(item) for key, item in value.items()}
    if isinstance(value, (list, tuple, set)):
        return [_json_safe(item) for item in value]
    return value


def _tiling_manifest_path(report_path: Path) -> Path:
    return report_path.with_suffix(".json")


def write_tiling_manifest(report_path, tiling_result: dict[str, Any]):
    report_path = Path(report_path)
    manifest = {
        key: _json_safe(tiling_result[key])
        for key in TILING_MANIFEST_KEYS
        if key in tiling_result
    }
    manifest["cut_report_path"] = str(report_path)
    path = _tiling_manifest_path(report_path)
    path.write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return path


def _load_tiling_manifest(report_path) -> dict[str, Any]:
    if not report_path:
        return {}
    path = _tiling_manifest_path(Path(report_path))
    if not path.exists():
        return {}
    try:
        manifest = json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as error:
        raise ValueError(f"Invalid tiling manifest JSON: {path}") from error
    if not isinstance(manifest, dict):
        raise ValueError(f"Tiling manifest must contain a JSON object: {path}")
    return manifest


def hydrate_tiling_result(tiling_result):
    """Merge structured manifest facts into the current in-memory result."""
    if tiling_result is None:
        return None
    merged = dict(tiling_result)
    report_path = merged.get("report_path") or merged.get("cut_report_path")
    persisted = _load_tiling_manifest(report_path)
    for key, value in persisted.items():
        if key not in merged or merged[key] in (None, [], {}, ""):
            merged[key] = value
    if "report_path" not in merged and merged.get("cut_report_path"):
        merged["report_path"] = merged["cut_report_path"]
    return merged
