"""Cleanup helpers for successfully finalized processing intermediates."""
from __future__ import annotations

import shutil
from pathlib import Path

from sarpyx.snapflow.preprocessing import ISOLATED_PREPROCESSING_PREFIX


def _cleanup_final_intermediates(intermediate, output_dir: Path) -> None:
    products = list(intermediate.values()) if isinstance(intermediate, dict) else [intermediate]
    for path in products:
        _delete_dimap_product(path, output_dir)
    _delete_generated_tiling_intermediates(output_dir, products)
    _delete_nonfinal_report_artifacts(output_dir)

def _cleanup_generated_roots(products, output_dir: Path) -> list[Path]:
    output_root = Path(output_dir).resolve()
    roots: set[Path] = set()
    for product in products:
        try:
            resolved = Path(product).resolve()
        except TypeError:
            continue
        try:
            relative = resolved.relative_to(output_root)
        except ValueError:
            continue
        if not relative.parts:
            continue
        candidate = output_root / relative.parts[0]
        if candidate.name.startswith(ISOLATED_PREPROCESSING_PREFIX):
            roots.add(candidate)
        else:
            roots.add(resolved.parent)
    return sorted(roots)

def _delete_generated_tiling_intermediates(output_dir: Path, products) -> None:
    output_root = Path(output_dir).resolve()
    for root in _cleanup_generated_roots(products, output_dir):
        if output_root != root and output_root not in root.parents:
            continue
        for folder_name in ("worldsar_tc_epsg", "worldsar_reprojected", "worldsar_subap_tc"):
            for folder in root.rglob(folder_name):
                resolved = folder.resolve()
                if root == resolved or root not in resolved.parents:
                    continue
                if folder.is_dir():
                    import shutil

                    shutil.rmtree(folder)

def _delete_nonfinal_report_artifacts(output_dir: Path) -> None:
    pdf_root = Path(output_dir) / "pdfs"
    if not pdf_root.is_dir():
        return
    for path in pdf_root.rglob("*"):
        if path.is_file() and path.suffix.lower() in {".txt", ".json"}:
            path.unlink()
    for folder in sorted((path for path in pdf_root.rglob("*") if path.is_dir()), key=lambda path: len(path.parts), reverse=True):
        try:
            folder.rmdir()
        except OSError:
            pass

def _delete_dimap_product(product_path, output_dir: Path) -> None:
    product = Path(product_path)
    if product.suffix.lower() != ".dim":
        return
    output_root = Path(output_dir).resolve()
    resolved = product.resolve()
    if output_root != resolved.parent and output_root not in resolved.parents:
        return
    data_dir = resolved.with_suffix(".data")
    if data_dir.exists() and data_dir.is_dir():
        import shutil

        shutil.rmtree(data_dir)
    resolved.unlink(missing_ok=True)
