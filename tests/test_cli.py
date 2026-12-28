"""CLI smoke tests using Typer's CliRunner (offline)."""

from __future__ import annotations

from typer.testing import CliRunner

from r15_dance_forge.cli import app

runner = CliRunner()


def test_cli_help() -> None:
    result = runner.invoke(app, ["--help"])
    assert result.exit_code == 0
    assert "convert" in result.stdout
    assert "doctor" in result.stdout


def test_cli_convert_help() -> None:
    result = runner.invoke(app, ["convert", "--help"])
    assert result.exit_code == 0
    for flag in (
        "--name",
        "--rig",
        "--start",
        "--duration",
        "--fps",
        "--smooth",
        "--loop-blend",
        "--model",
        "--debug-video",
        "--no-preview",
    ):
        assert flag in result.stdout


def test_cli_doctor_runs_cleanly() -> None:
    result = runner.invoke(app, ["doctor"])
    assert result.exit_code == 0
    assert "Python" in result.stdout
    assert "ffmpeg" in result.stdout
    assert "model: heavy" in result.stdout
    assert "model: full" in result.stdout
