"""Shared low-level processor utilities used by legacy modules."""
from __future__ import annotations

import gc
import os
import shutil
import subprocess
import time
from functools import wraps
from pathlib import Path
from typing import Any, Callable
from zipfile import ZipFile

import numpy as np


def timing_decorator_factory(is_enabled: Callable[[], bool]):
    def timing_decorator(func):
        @wraps(func)
        def wrapper(*args, **kwargs):
            start_time = time.time()
            result = func(*args, **kwargs)
            elapsed_time = time.time() - start_time
            if is_enabled():
                print(f"Elapsed time for {func.__name__}: {elapsed_time:.4f} seconds")
            return result
        return wrapper
    return timing_decorator


def print_memory() -> None:
    import psutil

    print(f"RAM memory usage: {psutil.virtual_memory().percent}%")


def flush_mem(func: Callable) -> Callable:
    @wraps(func)
    def wrapper(*args, **kwargs):
        import psutil

        initial_memory = psutil.virtual_memory().percent
        result = func(*args, **kwargs)
        gc.collect()
        final_memory = psutil.virtual_memory().percent
        if args and hasattr(args[0], "_verbose") and args[0]._verbose:
            print(
                f"Memory usage: {initial_memory:.1f}% -> {final_memory:.1f}% "
                f"(Δ{final_memory - initial_memory:+.1f}%)"
            )
        return result
    return wrapper


def cleanup_variables(*variables: Any) -> None:
    for var in variables:
        del var
    gc.collect()


def initialize_params(
    device=None, slant_range_vec=None, D=None, c=None, len_range_line=None,
    range_sample_freq=None, wavelength=None,
):
    return {key: value for key, value in locals().items()}


def multiply_inplace(a, b):
    if hasattr(a, "shape") and hasattr(b, "shape"):
        if a.shape != b.shape and b.size != 1 and a.size != 1:
            if len(a.shape) == 2 and len(b.shape) == 1:
                if b.shape[0] == a.shape[1]:
                    pass
                elif b.shape[0] == a.shape[0]:
                    b = b.reshape(-1, 1)
                else:
                    raise ValueError(
                        f"1D array length ({b.shape[0]}) does not match either "
                        f"dimension of 2D array {a.shape}"
                    )
    try:
        if isinstance(a, np.ndarray):
            np.multiply(a, b, out=a)
        else:
            a.mul_(b)
        return a
    except (ValueError, RuntimeError) as error:
        raise ValueError(
            f"Arrays have incompatible shapes for in-place broadcasting: "
            f"{a.shape} and {b.shape}. Original error: {error}"
        ) from error


def multiply(a, b, debug: bool = False):
    if hasattr(a, "shape") and hasattr(b, "shape"):
        if a.shape != b.shape and b.size != 1 and a.size != 1:
            if debug:
                print(f"Debug: Attempting to multiply arrays with shapes {a.shape} and {b.shape}")
            if len(a.shape) == 2 and len(b.shape) == 1:
                if debug:
                    if b.shape[0] == a.shape[1]:
                        print("Debug: Broadcasting 1D array along range dimension (axis=1)")
                    elif b.shape[0] == a.shape[0]:
                        print("Debug: Need to reshape 1D array for azimuth dimension (axis=0)")
                        b = b.reshape(-1, 1)
                    else:
                        raise ValueError(
                            f"1D array length ({b.shape[0]}) does not match either "
                            f"dimension of 2D array {a.shape}"
                        )
            try:
                result = a * b
                if debug:
                    print(f"Debug: Broadcasting successful, result shape: {result.shape}")
                return result
            except (ValueError, RuntimeError) as error:
                print(f"Debug: Broadcasting failed with error: {error}")
                raise ValueError(
                    f"Arrays have incompatible shapes for broadcasting: "
                    f"{a.shape} and {b.shape}. Original error: {error}"
                ) from error
    return a * b


def delete(path_to_delete):
    if isinstance(path_to_delete, str):
        path_to_delete = Path(path_to_delete)
    if path_to_delete.is_dir():
        shutil.rmtree(path_to_delete.as_posix())
    else:
        os.remove(path_to_delete.as_posix())


def unzip(path_to_zip_file):
    zip_path = Path(path_to_zip_file)
    with ZipFile(path_to_zip_file, "r") as zip_ref:
        zip_ref.extractall(zip_path.parent.as_posix())


def delProd(prodToDelete):
    if isinstance(prodToDelete, Path):
        prodToDelete = prodToDelete.as_posix()
    delete(prodToDelete)
    delete(prodToDelete.replace(".dim", ".data"))


def command_line(cmd: str):
    print(
        subprocess.Popen(
            cmd.split(" "), stdout=subprocess.PIPE, universal_newlines=True,
        ).communicate()[0]
    )


def iterNodes(root, Val_Dict=None):
    if Val_Dict is None:
        Val_Dict = {}
    for child in root:
        if len(child):
            iterNodes(child, Val_Dict)
        else:
            Val_Dict[child.tag] = child.text
    return Val_Dict
