"""Serialized dataset updates and exact SHA-256 verification of stored files."""
from __future__ import annotations

from contextlib import contextmanager
import fcntl
import hashlib
from pathlib import Path
import tempfile


@contextmanager
def dataset_lock(dataset):
    """All publishers/finalizers must share this lock (outside the dataset)."""
    root = Path(dataset).resolve()
    root.parent.mkdir(parents=True, exist_ok=True)
    with (root.parent / f".{root.name}.publish.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        yield


def sha256_file(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as source:
        for block in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def dataset_files(dataset):
    root = Path(dataset)
    files = {}
    for path in sorted(root.rglob("*")):
        if path.is_symlink():
            raise ValueError(f"Dataset symlinks are not supported: {path}")
        if path.is_file() and path != root / "checksums.sha256":
            relative = path.relative_to(root).as_posix()
            if "\n" in relative or "\\" in relative or "\r" in relative:
                raise ValueError(f"Unsupported checksum filename: {relative!r}")
            files[relative] = path
    return files


def write_checksums(dataset):
    """Call under dataset_lock, after indexes and assets have been finalized."""
    root = Path(dataset)
    lines = [f"{sha256_file(path)}  {name}\n"
             for name, path in dataset_files(root).items()]
    with tempfile.NamedTemporaryFile(mode="w", dir=root, delete=False) as stage:
        stage.writelines(lines)
        temporary = Path(stage.name)
    temporary.replace(root / "checksums.sha256")


def verify_checksums(dataset, *, strict=True):
    """Raise on missing/modified files and, by default, unlisted files."""
    root = Path(dataset)
    files = dataset_files(root)
    listed = set()
    for line in (root / "checksums.sha256").read_text().splitlines():
        digest, separator, name = line.partition("  ")
        if (not separator or len(digest) != 64
                or any(c not in "0123456789abcdef" for c in digest)
                or name in listed or name not in files):
            raise ValueError(f"Invalid inventory entry or missing file: {line}")
        listed.add(name)
        if sha256_file(files[name]) != digest:
            raise ValueError(f"Checksum mismatch: {name}")
    if strict and set(files) != listed:
        raise ValueError(f"Unlisted dataset files: {sorted(set(files) - listed)}")
    return len(listed)


def verify_finite_samples(dataset):
    """Verify every numeric Zarr array and floating-point Parquet column."""
    import numpy as np
    import pyarrow as pa
    import pyarrow.compute as pc
    import pyarrow.parquet as pq
    import zarr

    def check_group(group, path):
        count = 0
        for name, array in group.arrays():
            if array.dtype.kind in "fc":
                if not np.isfinite(array.fill_value) or not np.isfinite(array[...]).all():
                    raise ValueError(f"Nonfinite samples or fill value in {path}/{name}")
            count += 1
        for name, child in group.groups():
            count += check_group(child, path / name)
        return count

    root = Path(dataset)
    arrays = sum(check_group(zarr.open_group(str(path), mode="r"), path)
                 for path in root.rglob("*.zarr"))
    for path in root.rglob("*.parquet"):
        parquet = pq.ParquetFile(path)
        columns = [field.name for field in parquet.schema_arrow if pa.types.is_floating(field.type)]
        if columns:
            for batch in parquet.iter_batches(columns=columns):
                for name, column in zip(columns, batch.columns, strict=True):
                    if pc.any(pc.invert(pc.is_finite(column))).as_py():
                        raise ValueError(f"Nonfinite values in {path}/{name}")
    return arrays
