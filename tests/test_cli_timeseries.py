"""Publication commands work in sarpyx without an enclosing WorldSAR checkout."""
import os
from pathlib import Path
import subprocess
import sys

import pytest

from sarpyx.cli.main import create_parser, main
from sarpyx.cli.timeseries import publication_main, verification_main
from sarpyx.utils import timeseries_publication as publication
from sarpyx.utils.timeseries_integrity import write_checksums


def test_publication_parser_rejects_retired_grid_flag():
    with pytest.raises(SystemExit):
        create_parser().parse_args(["publish-timeseries", "--grid", "grid.geojson"])


def _flags(tmp_path):
    return [
        "--tiles", str(tmp_path / "run/tiles"), "--run-dir", str(tmp_path / "run"),
        "--dataset", str(tmp_path / "02-GSLC"),
        "--kind", "pair", "--product", str(tmp_path / "reference.SAFE"),
        "--product", str(tmp_path / "secondary.SAFE"), "--swath", "IW2",
        "--sequence-plan", str(tmp_path / "sequence-plan.json"),
        "--required-cell", "cell-a", "--required-cell", "cell-b", "--discard-intermediates",
    ]


def test_publication_cli_and_compatibility_adapter_delegate_to_package(monkeypatch, tmp_path):
    calls = []
    monkeypatch.setattr(publication, "publish", lambda options: calls.append(options) or {"assets": []})
    for invoke in (lambda flags: main(["publish-timeseries", *flags]), publication_main):
        assert invoke(_flags(tmp_path)) == 0
    assert calls[0] == calls[1]
    options = calls[0]
    assert isinstance(options, publication.PublicationOptions)
    assert options.product == (tmp_path / "reference.SAFE", tmp_path / "secondary.SAFE")
    assert options.required_cell == ("cell-a", "cell-b")
    assert options.kind == "pair" and options.swath == "IW2"
    assert options.discard_intermediates
    assert options.dataset == tmp_path / "02-GSLC"


def test_verification_commands_and_corruption(tmp_path, capsys):
    dataset = tmp_path / "dataset"
    dataset.mkdir()
    content = dataset / "file"
    content.write_text("data")
    with pytest.raises(ValueError, match="--write-checksums"):
        main(["verify-timeseries", str(dataset)])
    assert main(["verify-timeseries", str(dataset), "--write-checksums"]) == 0
    write_checksums(dataset)
    assert main(["verify-timeseries", str(dataset)]) == 0
    assert verification_main([str(dataset)]) == 0
    assert capsys.readouterr().out.count("Verified 1 files") == 2
    content.write_text("changed")
    with pytest.raises(ValueError, match="Checksum mismatch"):
        main(["verify-timeseries", str(dataset)])


def test_checksum_verification_rejects_missing_and_unexpected_files(tmp_path):
    dataset = tmp_path / "dataset"
    dataset.mkdir()
    (dataset / "expected").write_text("ok")
    write_checksums(dataset)
    (dataset / "expected").unlink()
    with pytest.raises(ValueError, match="missing file"):
        verification_main([str(dataset)])
    (dataset / "expected").write_text("ok")
    write_checksums(dataset)
    (dataset / "unexpected").write_text("not indexed")
    with pytest.raises(ValueError, match="Unlisted"):
        verification_main([str(dataset)])


def test_nan_fill_shared_store_is_checksum_only_valid(tmp_path):
    import numpy as np
    import zarr

    dataset = tmp_path / "dataset"
    group = zarr.open_group(dataset / "S1" / "acquisitions.zarr", mode="w", zarr_format=3)
    group.create_array("gslc", shape=(1, 12, 1, 2, 2), dtype="complex64",
                       fill_value=np.nan + 1j * np.nan)
    write_checksums(dataset)
    assert main(["verify-timeseries", str(dataset)]) == 0


def test_publication_help_keeps_optional_runtime_imports_lazy(tmp_path):
    source = Path(__file__).resolve().parents[1]
    script = """
import importlib.abc
import sys
class BlockPublicationRuntime(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path=None, target=None):
        if fullname.startswith(('pyarrow', 'zarr', 'scipy')) or fullname == 'sarpyx.utils.timeseries_publication':
            raise RuntimeError('unexpected runtime import: ' + fullname)
sys.meta_path.insert(0, BlockPublicationRuntime())
from sarpyx.cli.main import main
main(['publish-timeseries', '--help'])
"""
    env = {**os.environ, "PYTHONPATH": str(source)}
    result = subprocess.run([sys.executable, "-c", script], cwd=tmp_path, env=env,
                            capture_output=True, text=True)
    assert result.returncode == 0, result.stderr
    assert "--required-cell" in result.stdout


def test_publication_options_validate_kind_and_normalize_paths(tmp_path):
    args = create_parser().parse_args(["publish-timeseries", *_flags(tmp_path)])
    options = publication.PublicationOptions(**{
        key: value for key, value in vars(args).items()
        if key not in {"func", "command", "version", "grid"}
    })
    assert options.dataset == tmp_path / "02-GSLC"
    with pytest.raises(ValueError, match="kind"):
        publication.PublicationOptions(**{**vars(options), "kind": "unknown"})
