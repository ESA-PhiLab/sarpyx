import json
import importlib.util
import os
import subprocess
import sys
from pathlib import Path

import pytest

from sarpyx.cli.main import create_parser as create_main_parser
from sarpyx.cli import pipeline as pipeline_cli
from sarpyx.cli.pipeline import create_parser, parse_params, run
from sarpyx.pipelines import runner as pipeline_runner


def test_tile_selection_rejects_registry_paths():
    from sarpyx.snapflow.tile_selection import select_intersecting_grid_rectangles

    with pytest.raises(ValueError, match="resolved official-cell definitions"):
        select_intersecting_grid_rectangles(
            "POLYGON ((0 0,1 0,1 1,0 1,0 0))", Path("/tmp/registry.sqlite"),
        )


def test_registry_replacement_backup_preserves_entire_bundle(tmp_path):
    root = Path(__file__).resolve().parents[2]
    script = root / "scripts" / "prepare_major_tom_grid.py"
    spec = importlib.util.spec_from_file_location("prepare_major_tom_grid_fixture", script)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)

    registry = tmp_path / "major-tom-10m-v2.sqlite"
    old_bundle = {
        registry: b"old sqlite",
        tmp_path / "manifest.json": b"old manifest",
        tmp_path / "checksums.sha256": b"old checksums",
        tmp_path / "ATTRIBUTION.txt": b"old attribution",
    }
    for path, content in old_bundle.items():
        path.write_bytes(content)

    backup = module._backup_registry_bundle(registry)

    assert backup.is_dir()
    assert {
        path.name: path.read_bytes() for path in backup.iterdir()
    } == {
        path.name: content for path, content in old_bundle.items()
    }
    assert registry.read_bytes() == b"old sqlite"


def test_parse_params_coerces_json_values():
    assert parse_params(["subswath=IW2", "use_esd=false", "selected_polarisations=[\"VV\"]", "count=2"]) == {
        "subswath": "IW2",
        "use_esd": False,
        "selected_polarisations": ["VV"],
        "count": 2,
    }


def test_parse_params_accepts_python_style_bool_values():
    assert parse_params(["use_esd=False", "orbit_continue_on_fail=True"]) == {
        "use_esd": False,
        "orbit_continue_on_fail": True,
    }


def test_top_level_parser_exposes_pipeline_command():
    args = create_main_parser().parse_args(["pipeline", "--list"])

    assert args.command == "pipeline"
    assert args.list_pipelines is True


def test_top_level_cli_help_does_not_import_worldsar_runtime():
    repo = Path(__file__).resolve().parents[1]
    env = os.environ.copy()
    env["PYTHONPATH"] = f"{repo}{os.pathsep}{env.get('PYTHONPATH', '')}"
    script = """
import importlib.abc
import sys

class BlockHeavyRuntime(importlib.abc.MetaPathFinder):
    blocked = {
        "sarpyx.snapflow.runner",
        "sarpyx.hooks.subap_features",
        "sarpyx.hooks.worldsar",
    }

    def find_spec(self, fullname, path=None, target=None):
        if fullname in self.blocked or fullname.startswith("scipy"):
            raise RuntimeError(f"blocked heavy import: {fullname}")
        return None

sys.meta_path.insert(0, BlockHeavyRuntime())
from sarpyx.cli.main import create_parser

help_text = create_parser().format_help()
assert "worldsar" in help_text
assert "pipeline" in help_text
"""
    result = subprocess.run(
        [sys.executable, "-c", script],
        cwd=repo,
        env=env,
        text=True,
        capture_output=True,
        check=False,
    )

    assert result.returncode == 0, result.stderr


def test_pipeline_cli_rejects_direct_registry_tiling_before_gpt(monkeypatch, tmp_path: Path):
    master = tmp_path / "master.SAFE"
    slave = tmp_path / "slave.SAFE"
    master.mkdir()
    slave.mkdir()
    (tmp_path / "grid.sqlite").touch()
    captured = {}

    def fake_run_insar_pipeline(master_path, slave_path, outdir, **kwargs):
        captured["master"] = Path(master_path)
        captured["slave"] = Path(slave_path)
        captured["outdir"] = Path(outdir)
        captured["gpt_path"] = kwargs["gpt_path"]
        captured["cache_size"] = kwargs["cache_size"]
        captured["recipe"] = kwargs["recipe"]
        captured["metadata"] = kwargs["metadata"]
        return Path(outdir) / "pair" / "tc.dim"

    monkeypatch.setattr(pipeline_runner, "run_insar_pipeline", fake_run_insar_pipeline)
    args = create_parser().parse_args(
        [
            "s1_insar",
            "--master",
            str(master),
            "--slave",
            str(slave),
            "--output",
            str(tmp_path / "out"),
            "--product-wkt",
            "POLYGON ((0 0, 1 0, 1 1, 0 1, 0 0))",
            "--grid-registry",
            str(tmp_path / "grid.sqlite"),
            "--gpt-path",
            sys.executable,
            "--param",
            "subswath=IW2",
            "--param",
            "use_esd=false",
        ]
    )

    with pytest.raises(ValueError, match="Registry-only S1 tiling is unsupported"):
        run(args)
    assert captured == {}


def test_pipeline_cli_prints_warnings_at_end(monkeypatch, tmp_path: Path, capsys):
    master = tmp_path / "master.SAFE"
    slave = tmp_path / "slave.SAFE"
    master.mkdir()
    slave.mkdir()

    monkeypatch.setattr(pipeline_cli, "run_pipeline_target", lambda *_, **__: tmp_path / "out" / "pair" / "tc.dim")
    args = create_parser().parse_args(
        [
            "s1_insar",
            "--master",
            str(master),
            "--slave",
            str(slave),
            "--output",
            str(tmp_path / "out"),
            "--cuts-outdir",
            str(tmp_path / "cuts"),
            "--gpt-path",
            sys.executable,
        ]
    )

    assert run(args) == 0
    lines = capsys.readouterr().out.splitlines()
    assert lines[0].startswith("Pipeline result:")
    assert lines[1] == "Pipeline warnings:"
    assert "WARNING: No --grid-registry or --sequence-plan was supplied; tiling will fail rather than use a legacy grid." in lines
    assert "WARNING: --product-wkt was not supplied; sarpyx will derive the tiling footprint from the processed raster when possible." in lines


def test_insar_pipeline_rejects_direct_grid_before_gpt(monkeypatch, tmp_path: Path):
    master = tmp_path / "master.SAFE"
    slave = tmp_path / "slave.SAFE"
    grid = tmp_path / "grid.sqlite"
    master.mkdir()
    slave.mkdir()
    grid.write_text("{}", encoding="utf-8")
    captured = {}

    def fake_run_insar_pipeline(master_path, slave_path, outdir, **kwargs):
        captured["master"] = Path(master_path)
        captured["slave"] = Path(slave_path)
        captured["recipe"] = kwargs["recipe"]
        captured["metadata"] = kwargs["metadata"]
        return Path(outdir) / "pair" / "tc.dim"

    monkeypatch.setattr(pipeline_runner, "run_insar_pipeline", fake_run_insar_pipeline)

    with pytest.raises(ValueError, match="Registry-only S1 tiling is unsupported") as caught:
        pipeline_runner.run_pipeline_target(
            "s1_insar",
            master=master,
            slave=slave,
            output_dir=tmp_path / "out",
            gpt_path=sys.executable,
            grid_registry=grid,
            cuts_outdir=tmp_path / "cuts",
        )
    assert "automatic preparation with --grid-registry" in str(caught.value)
    assert "then process with --sequence-plan" in str(caught.value)
    assert captured == {}


def test_retired_grid_path_recommends_preparation_then_frozen_plan(tmp_path: Path):
    with pytest.raises(ValueError) as caught:
        pipeline_runner.run_pipeline_target(
            "s1_insar",
            master=tmp_path / "master.SAFE",
            slave=tmp_path / "slave.SAFE",
            output_dir=tmp_path / "out",
            grid_path=tmp_path / "retired.geojson",
        )
    message = str(caught.value)
    assert "automatic preparation" in message
    assert "--grid-registry" in message
    assert "--sequence-plan" in message
    assert "--grid-registry is not a processing argument" in message


def test_sequence_plan_supplies_recipe_resolution_and_runtime_grid(monkeypatch, tmp_path: Path):
    master = tmp_path / "master.SAFE"
    slave = tmp_path / "slave.SAFE"
    master.mkdir()
    slave.mkdir()
    plan = tmp_path / "sequence-plan.json"
    plan.write_text(json.dumps({"grid": {"height": 1068}, "plans": []}))
    with pytest.raises(ValueError, match="schema"):
        pipeline_runner.run_pipeline_target(
            "s1_insar", master=master, slave=slave,
            output_dir=tmp_path / "out", cuts_outdir=tmp_path / "cuts",
            params={"timeseries_output": True}, sequence_plan=plan,
        )


def test_timeseries_selection_and_cutter_receive_explicit_grid_settings():
    from sarpyx.snapflow.tile_selection import select_intersecting_grid_rectangles

    with pytest.raises(ValueError, match="obsolete"):
        select_intersecting_grid_rectangles(
            "POLYGON ((0 0,1 0,1 1,0 1,0 0))", {},
            timeseries_grid_settings={"height": 1000},
        )


def test_pipeline_without_sequence_plan_does_not_use_stale_environment_plan(monkeypatch, tmp_path: Path):
    master = tmp_path / "master.SAFE"
    slave = tmp_path / "slave.SAFE"
    master.mkdir()
    slave.mkdir()
    monkeypatch.setenv("SEQUENCE_PLAN", str(tmp_path / "stale-plan.json"))
    with pytest.raises(ValueError, match="does not freeze"):
        pipeline_runner.run_pipeline_target(
            "s1_insar", master=master, slave=slave,
            output_dir=tmp_path / "out", cuts_outdir=tmp_path / "cuts",
        )


def test_insar_pipeline_with_cuts_outdir_rejects_without_plan(monkeypatch, tmp_path: Path):
    master = tmp_path / "master.SAFE"
    slave = tmp_path / "slave.SAFE"
    master.mkdir()
    slave.mkdir()
    with pytest.raises(ValueError, match="does not freeze"):
        pipeline_runner.run_pipeline_target(
            "s1_insar", master=master, slave=slave,
            output_dir=tmp_path / "out", gpt_path=sys.executable,
            cuts_outdir=tmp_path / "cuts",
        )


def test_timeseries_pair_worker_uses_registry_and_frozen_plan_not_geojson():
    script = (Path(__file__).resolve().parents[2] /
              "scripts/worldsar_process_timeseries_pair.sh").read_text()
    assert "GRID_REGISTRY_PATH" not in script
    assert "--sequence-plan" in script
    assert "GRID_PATH" not in script


def test_cli_warning_inspection_does_not_construct_unresolved_timeseries_recipe():
    # The frozen grid/probe is resolved later by the runner, not by warnings.
    assert pipeline_cli._has_worldsar_tiling_step(
        "s1_insar", {"timeseries_output": True},
    )


def test_pipeline_runner_loads_external_single_product_file(tmp_path: Path):
    pipeline_file = tmp_path / "custom_pipeline.py"
    pipeline_file.write_text(
        "\n".join(
            [
                "INPUT_KIND = 'single'",
                "OUTPUT_FORMAT = 'BEAM-DIMAP'",
                "def steps(label='ok'):",
                "    return []",
            ]
        ),
        encoding="utf-8",
    )
    product = tmp_path / "product.dim"
    product.write_text("<Dimap_Document/>", encoding="utf-8")

    result = pipeline_runner.run_pipeline_target(
        str(pipeline_file),
        input_path=product,
        output_dir=tmp_path / "out",
        gpt_path=sys.executable,
        params={"label": "custom"},
    )

    assert result == product
