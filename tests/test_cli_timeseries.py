"""Publication commands work in sarpyx without an enclosing WorldSAR checkout."""
import importlib.util
import os
from pathlib import Path
import subprocess
import sys

import pytest

from sarpyx.cli.main import create_parser, main
from sarpyx.cli.timeseries import publication_main, verification_main
from sarpyx.utils import timeseries_publication as publication
from sarpyx.utils.timeseries_integrity import write_checksums


def _flags(tmp_path):
    return [
        "--tiles", str(tmp_path / "run/tiles"), "--run-dir", str(tmp_path / "run"),
        "--dataset", str(tmp_path / "02-GSLC"), "--database", str(tmp_path / "database.parquet"),
        "--pairs", str(tmp_path / "pairs.parquet"), "--grid", str(tmp_path / "grid.geojson"),
        "--kind", "pair", "--product", str(tmp_path / "reference.SAFE"),
        "--product", str(tmp_path / "secondary.SAFE"), "--swath", "IW2",
        "--use-esd", "false", "--run-id", "fixture",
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
    assert options.use_esd is False and options.discard_intermediates
    assert options.dataset == tmp_path / "02-GSLC"


def test_verification_commands_and_corruption(tmp_path, capsys):
    dataset = tmp_path / "dataset"
    dataset.mkdir()
    content = dataset / "file"
    content.write_text("data")
    write_checksums(dataset)
    assert main(["verify-timeseries", str(dataset)]) == 0
    assert verification_main([str(dataset)]) == 0
    assert capsys.readouterr().out.count("Verified 1 files") == 2
    content.write_text("changed")
    with pytest.raises(ValueError, match="Checksum mismatch"):
        main(["verify-timeseries", str(dataset)])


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
        key: value for key, value in vars(args).items() if key not in {"func", "command", "version"}
    })
    assert options.dataset == tmp_path / "02-GSLC"
    with pytest.raises(ValueError, match="kind"):
        publication.PublicationOptions(**{**vars(options), "kind": "unknown"})


def test_legacy_outer_wrapper_reexports_package_api():
    wrapper = Path(__file__).resolve().parents[2] / "scripts/publish_worldsar_timeseries.py"
    if not wrapper.exists():
        pytest.skip("Compatibility wrapper is owned by the optional outer WorldSAR checkout")
    spec = importlib.util.spec_from_file_location("publication_wrapper_fixture", wrapper)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    assert module.publish is publication.publish
    assert module.main is publication_main


def test_code_provenance_does_not_depend_on_external_checkout(monkeypatch, tmp_path):
    before = publication._code_digest()
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("SARPYX_SOURCE_ROOT", str(tmp_path / "nonexistent"))
    assert publication._code_digest() == before
