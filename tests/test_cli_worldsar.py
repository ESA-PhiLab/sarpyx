import sys
from pathlib import Path

import pytest

from sarpyx.cli.worldsar import create_parser, main


WORLDSAR_DEFAULT_FIELDS = (
    'output_dir',
    'cuts_outdir',
    'gpt_path',
    'grid_path',
    'db_dir',
    'gpt_memory',
    'gpt_cache_size',
    'gpt_parallelism',
    'gpt_timeout',
    'lock_timeout',
    'snap_userdir',
    'orbit_type',
)


def test_create_parser_formats_help() -> None:
    parser = create_parser()
    help_text = parser.format_help()

    assert '--input' in help_text
    assert '--orbit-continue-on-fail' in help_text


def test_create_parser_parses_worldsar_arguments() -> None:
    parser = create_parser()

    args = parser.parse_args(
        [
            '--input',
            '/tmp/product.SAFE',
            '--output',
            '/tmp/output',
            '--cuts-outdir',
            '/tmp/cuts',
            '--db-dir',
            '/tmp/db',
            '--h5-to-zarr-only',
            '--zarr-chunk-size',
            '64',
            '64',
            '--sentinel-subap-feature-window-size',
            '7',
            '--orbit-continue-on-fail',
            '--lock-timeout',
            '15',
        ]
    )

    assert args.product_path == '/tmp/product.SAFE'
    assert args.output_dir == '/tmp/output'
    assert args.cuts_outdir == '/tmp/cuts'
    assert args.db_dir == '/tmp/db'
    assert args.h5_to_zarr_only is True
    assert args.zarr_chunk_size == [64, 64]
    assert args.sentinel_subap_feature_window_size == 7
    assert args.orbit_continue_on_fail is True
    assert args.lock_timeout == 15


def test_create_parser_defaults_are_stable() -> None:
    args = create_parser().parse_args(['--input', '/tmp/product.SAFE'])

    for field in WORLDSAR_DEFAULT_FIELDS:
        assert '/shared/home/vmarsocci' not in str(getattr(args, field))
    assert args.gpt_memory == '16G'
    assert args.gpt_cache_size == '8G'
    assert args.gpt_parallelism == 6
    assert args.tile_writer == "zarr"


def test_validate_runtime_args_rejects_even_subap_feature_window() -> None:
    from sarpyx.snapflow import config

    args = create_parser().parse_args(["--input", "/tmp/product.SAFE", "--sentinel-subap-feature-window-size", "4"])

    with pytest.raises(ValueError, match="sentinel-subap-feature-window-size"):
        config.validate_runtime_args(args)


def test_validate_runtime_args_rejects_negative_lock_timeout() -> None:
    from sarpyx.snapflow import config

    args = create_parser().parse_args(["--input", "/tmp/product.SAFE", "--lock-timeout", "-1"])

    with pytest.raises(ValueError, match="lock-timeout"):
        config.validate_runtime_args(args)


@pytest.mark.parametrize("value", ["0", "4", "101"])
def test_validate_runtime_args_rejects_invalid_shared_window(value) -> None:
    from sarpyx.snapflow import config

    args = create_parser().parse_args(["--input", "/tmp/product.SAFE", "--sentinel-window-size", value])
    with pytest.raises(ValueError, match="sentinel-window-size"):
        config.validate_runtime_args(args)


def test_main_dispatches_to_run(monkeypatch: pytest.MonkeyPatch) -> None:
    from sarpyx.cli import worldsar as worldsar_module

    calls = []

    monkeypatch.setattr(worldsar_module, 'run', lambda args: calls.append(args) or 7)
    monkeypatch.setattr(
        sys,
        'argv',
        [
            'sarpyx',
            '--input',
            '/tmp/product.SAFE',
            '--output',
            '/tmp/output',
            '--gpt-path',
            '/tmp/gpt',
        ],
    )

    with pytest.raises(SystemExit) as excinfo:
        main()

    assert excinfo.value.code == 7
    assert len(calls) == 1
    assert calls[0].product_path == '/tmp/product.SAFE'
    assert calls[0].output_dir == '/tmp/output'
    assert calls[0].gpt_path == '/tmp/gpt'


def test_standalone_s1_registry_tiling_is_rejected_before_pipeline(tmp_path: Path) -> None:
    from sarpyx.snapflow import runner

    product = tmp_path / "product.SAFE"
    product.mkdir()
    args = create_parser().parse_args(["--input", str(product)])

    with pytest.raises(ValueError, match="Standalone registry-based WorldSAR tiling is retired"):
        runner.run(args)
    assert not (product.parent / "output").exists()


def test_standalone_runner_rejects_registry_route_before_lock_or_output(tmp_path: Path) -> None:
    from sarpyx.snapflow import runner

    product = tmp_path / "product.SAFE"
    product.mkdir()
    output_dir = tmp_path / "output"
    args = create_parser().parse_args(["--input", str(product), "--output", str(output_dir)])
    with pytest.raises(ValueError, match="Standalone registry-based WorldSAR tiling is retired"):
        runner.run(args)
    assert not output_dir.exists()
