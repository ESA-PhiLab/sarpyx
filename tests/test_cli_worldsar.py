"""Verify that the retired WorldSAR command is not registered."""

import pytest

from sarpyx.cli.main import create_parser


def test_top_level_parser_exposes_supported_commands_only():
    parser = create_parser()
    help_text = parser.format_help()
    assert "pipeline" in help_text
    assert "plan-timeseries" in help_text
    assert "publish-timeseries" in help_text
    assert "worldsar" not in help_text


def test_retired_worldsar_command_is_rejected():
    parser = create_parser()
    with pytest.raises(SystemExit) as error:
        parser.parse_args(["worldsar", "--help"])
    assert error.value.code == 2
