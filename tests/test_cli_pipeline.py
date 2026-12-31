import json
import importlib.util
import os
import subprocess
import sys
from pathlib import Path

import pytest

from sarpyx.cli.main import create_parser as create_main_parser
from sarpyx.cli import convert as convert_cli
from sarpyx.cli import pipeline as pipeline_cli
from sarpyx.cli.pipeline import create_parser, parse_params, run
from sarpyx.pipelines import runner as pipeline_runner


def test_tile_selection_rejects_registry_paths():
    from sarpyx.snapflow.tile_selection import select_intersecting_cells

    with pytest.raises(ValueError, match="decoded official-cell definitions"):
        select_intersecting_cells(
            "POLYGON ((0 0,1 0,1 1,0 1,0 0))", Path("/tmp/registry.sqlite"),
        )


def test_registry_builder_refuses_existing_destination_before_download(tmp_path):
    root = Path(__file__).resolve().parents[2]
    script = root / "scripts" / "prepare_major_tom_grid.py"
    spec = importlib.util.spec_from_file_location("prepare_major_tom_grid_fixture", script)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)

    registry = tmp_path / "major-tom-10m-v2.sqlite"
    registry.write_bytes(b"existing registry")
    artifact = tmp_path / "missing-artifact.parquet"
    with pytest.raises(FileExistsError, match="Refusing to overwrite"):
        module.prepare(artifact, registry, download=True)
    assert registry.read_bytes() == b"existing registry"
    assert not artifact.exists()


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
assert "worldsar" not in help_text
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


def test_pipeline_cli_records_the_executed_recipe_once(monkeypatch, tmp_path: Path, capsys):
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
            "--gpt-parallelism",
            "3",
            "--param",
            "subswath=IW2",
        ]
    )

    assert run(args) == 0
    assert capsys.readouterr().out.startswith("Pipeline result:")
    record = json.loads((tmp_path / "out" / "execution.json").read_text())
    assert record["pipeline"] == "s1_insar"
    assert record["parameters"] == {"subswath": "IW2"}
    assert record["gpt"]["parallelism"] == 3
    assert "result" not in record
    assert "sequence_plan" not in record
    assert "grid_registry" not in record


def test_convert_h5_to_zarr_command_calls_existing_converter(monkeypatch, tmp_path: Path):
    from sarpyx.utils import worldsar_tiles

    captured = {}

    def convert(**kwargs):
        captured.update(kwargs)
        return tmp_path / "converted.zarr"

    monkeypatch.setattr(worldsar_tiles, "convert_tile_h5_to_zarr", convert)
    assert create_main_parser().parse_args([
        "convert-h5-to-zarr", "--input", "source.h5",
        "--chunk-size", "12", "17", "--overwrite",
    ]).func.__name__ == "convert_h5_to_zarr"
    args = create_main_parser().parse_args([
        "convert-h5-to-zarr", "--input", "source.h5",
        "--chunk-size", "12", "17", "--overwrite",
    ])
    assert convert_cli.convert_h5_to_zarr(args) == 0
    assert captured == {
        "input_path": "source.h5", "output_path": None,
        "chunk_size": (12, 17), "overwrite": True,
    }


def test_pipeline_parser_rejects_retired_grid_path():
    with pytest.raises(SystemExit):
        create_parser().parse_args(["s1_insar", "--grid-path", "grid.json"])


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


def test_acquisition_plan_selects_all_tasks_and_rejects_unknown_or_conflicting_swath(
    monkeypatch, tmp_path: Path
):
    from sarpyx.utils import timeseries_grid

    product = tmp_path / "product.SAFE"
    product.mkdir()
    plan_path = tmp_path / "plan.json"
    plan_path.write_text("{}", encoding="utf-8")
    plans = [
        {"swath": "IW1", "cell_id": "cell-a",
         "products": [{"product_name": "product", "step_index": 0}]},
        {"swath": "IW2", "cell_id": "cell-b",
         "products": [{"product_name": "product", "step_index": 0}]},
    ]
    monkeypatch.setattr(
        timeseries_grid, "read_plan_grid",
        lambda _: ({"plans": plans}, {"cell-a": object(), "cell-b": object()}),
    )
    captured = {}
    monkeypatch.setattr(pipeline_runner, "_configure_snap", lambda *_: None)

    def fake_run_single(*args):
        captured["official_cells"] = args[-1]
        captured["bindings"] = args[3]["official_cells_by_swath"]
        return tmp_path / "result.dim"

    monkeypatch.setattr(
        pipeline_runner, "_run_single", fake_run_single,
    )

    pipeline_runner.run_pipeline_target(
        "s1_tops", input_path=product, output_dir=tmp_path / "out",
        cuts_outdir=tmp_path / "cuts", sequence_plan=plan_path,
        params={"timeseries_output": True},
    )
    assert set(captured["official_cells"]) == {"cell-a", "cell-b"}
    assert {key: set(value) for key, value in captured["bindings"].items()} == {
        "IW1": {"cell-a"}, "IW2": {"cell-b"},
    }

    ambiguous = {"plans": [
        plans[0],
        {
            "swath": "IW2", "cell_id": "cell-b",
            "products": [{"product_name": "product.SAFE", "step_index": 0}],
        },
    ]}
    with pytest.raises(ValueError, match="ambiguous product representations"):
        timeseries_grid.select_acquisition_tasks(ambiguous, product)

    unknown = tmp_path / "unknown.SAFE"
    unknown.mkdir()
    with pytest.raises(ValueError, match="not represented"):
        pipeline_runner.run_pipeline_target(
            "s1_tops", input_path=unknown,
            output_dir=tmp_path / "out", cuts_outdir=tmp_path / "cuts",
            sequence_plan=plan_path, params={"timeseries_output": True},
        )
    with pytest.raises(ValueError, match="not planned"):
        pipeline_runner.run_pipeline_target(
            "s1_tops", input_path=product, output_dir=tmp_path / "out",
            cuts_outdir=tmp_path / "cuts", sequence_plan=plan_path,
            params={"timeseries_output": True, "sentinel_swath": "IW3"},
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


def test_timeseries_worker_uses_frozen_plan_without_execution_registry():
    script = (Path(__file__).resolve().parents[2] /
              "scripts/worldsar_process_timeseries_pair.sh").read_text()
    assert "GRID_REGISTRY_PATH" not in script
    assert "--grid-registry" not in script
    assert "--sequence-plan" in script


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
