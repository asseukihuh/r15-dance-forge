"""Typer + Rich command-line interface for r15-dance-forge."""

from __future__ import annotations

import importlib.metadata
import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Annotated

import typer
from rich.console import Console
from rich.panel import Panel
from rich.progress import Progress, SpinnerColumn, TextColumn
from rich.table import Table

from r15_dance_forge import __version__
from r15_dance_forge.luau_export import write_luau_script
from r15_dance_forge.pose import PoseTrackingError, extract_pose_sequence, is_pose_model_cached
from r15_dance_forge.retarget import retarget_pose_to_r15
from r15_dance_forge.validator import ValidationReport, validate_animation
from r15_dance_forge.video import (
    DEFAULT_FPS,
    MAX_EMOTE_DURATION_SEC,
    FFmpegNotFoundError,
    VideoNormalizationError,
    normalize_video,
)

app = typer.Typer(
    name="dance-forge",
    help="Convert local dance videos (.mp4) into smoothed, looping Roblox R15 emotes.",
    no_args_is_help=True,
    add_completion=False,
)

console = Console()

REQUIRED_PACKAGES: tuple[str, ...] = (
    "mediapipe",
    "opencv-python",
    "numpy",
    "scipy",
    "huggingface_hub",
    "typer",
    "rich",
)


def _derive_emote_name(video_path: Path) -> str:
    """Convert a video filename stem into a clean PascalCase Roblox identifier."""
    tokens = [tok for tok in re.split(r"[^A-Za-z0-9]+", video_path.stem) if tok]
    if not tokens:
        return "ForgedDance"
    name = "".join(tok[:1].upper() + tok[1:] for tok in tokens)
    if name[0].isdigit():
        name = f"Emote{name}"
    return name


def _status_badge(status: str) -> str:
    colors = {
        "PASS": "bold green",
        "OK": "bold green",
        "CACHED": "bold green",
        "WARN": "bold yellow",
        "INFO": "bold cyan",
        "FAIL": "bold red",
        "MISSING": "bold red",
    }
    style = colors.get(status, "white")
    return f"[{style}]{status}[/{style}]"


def _render_validation_table(report: ValidationReport) -> None:
    table = Table(title="Pre-Flight Roblox Marketplace Emote Validation", show_lines=False)
    table.add_column("Check", style="bold")
    table.add_column("Status", justify="center")
    table.add_column("Measured", justify="right")
    table.add_column("Threshold", style="dim")
    table.add_column("Details")

    for check in report.checks:
        table.add_row(
            check.name,
            _status_badge(check.status),
            check.measured,
            check.threshold,
            check.detail,
        )

    console.print(table)

    if report.suggestions:
        tips = "\n".join(f"• {tip}" for tip in report.suggestions)
        console.print(
            Panel(
                tips,
                title=f"Tuning Recommendations (Overall: {report.overall_status})",
                border_style="yellow" if report.overall_status == "WARN" else "red",
            )
        )


@app.command("convert")
def convert(
    video: Annotated[Path, typer.Argument(help="Path to input dance video (.mp4).")],
    name: Annotated[
        str | None,
        typer.Option("--name", "-n", help="Emote KeyframeSequence name (defaults to video stem)."),
    ] = None,
    rig: Annotated[
        str,
        typer.Option("--rig", "-r", help="Target R15 rig Model name inside workspace."),
    ] = "Rig",
    start: Annotated[
        float,
        typer.Option("--start", "-s", min=0.0, help="Trim start offset in seconds."),
    ] = 0.0,
    duration: Annotated[
        float,
        typer.Option(
            "--duration",
            "-d",
            help=f"Clip duration in seconds (hard-clamped to <= {MAX_EMOTE_DURATION_SEC}s).",
        ),
    ] = MAX_EMOTE_DURATION_SEC,
    fps: Annotated[
        int,
        typer.Option("--fps", min=12, max=30, help="Constant output FPS (12-30)."),
    ] = DEFAULT_FPS,
    smooth: Annotated[
        int,
        typer.Option(
            "--smooth",
            min=0,
            help="Savitzky-Golay smoothing window in frames (odd >= 3, or 0 to disable).",
        ),
    ] = 7,
    loop_blend: Annotated[
        float,
        typer.Option(
            "--loop-blend",
            min=0.0,
            help="Smoothstep tail-to-start loop cross-fade window in seconds (0 to disable).",
        ),
    ] = 0.6,
    model: Annotated[
        str,
        typer.Option("--model", help="MediaPipe PoseLandmarker model variant ('heavy' or 'full')."),
    ] = "heavy",
    output_dir: Annotated[
        Path,
        typer.Option("--output-dir", "-o", help="Directory for generated .luau and debug outputs."),
    ] = Path("output"),
    debug_video: Annotated[
        bool,
        typer.Option(
            "--debug-video",
            help="Write tracked-skeleton overlay MP4 to output/<name>_debug.mp4.",
        ),
    ] = False,
    no_preview: Annotated[
        bool,
        typer.Option(
            "--no-preview",
            help="Skip attaching the Studio-only _EmotePreview auto-play script.",
        ),
    ] = False,
) -> None:
    """Convert a dance video into a smoothed, looping Roblox R15 Luau emote script."""
    emote_name = name.strip() if name else _derive_emote_name(video)
    luau_path = output_dir / f"{emote_name}.luau"
    debug_path = output_dir / f"{emote_name}_debug.mp4" if debug_video else None

    console.print(
        Panel.fit(
            f"[bold cyan]r15-dance-forge[/bold cyan] v{__version__}\n"
            f"Input: [bold]{video}[/bold]  →  "
            f"Emote: [bold green]{emote_name}[/bold green] on [bold]workspace.{rig}[/bold]",
            border_style="cyan",
        )
    )

    try:
        with tempfile.TemporaryDirectory(prefix="dance_forge_") as tmp_dir:
            norm_path = Path(tmp_dir) / "normalized.mp4"

            with Progress(
                SpinnerColumn(),
                TextColumn("[progress.description]{task.description}"),
                console=console,
                transient=True,
            ) as progress:
                t1 = progress.add_task("Normalizing video with ffmpeg...", total=None)
                norm = normalize_video(
                    video,
                    norm_path,
                    start=start,
                    duration=duration,
                    fps=fps,
                )
                progress.remove_task(t1)

                if norm.was_clamped:
                    console.print(
                        f"[yellow]Note:[/yellow] Requested duration {duration:.2f}s exceeded "
                        f"Roblox's 10s emote ceiling; clamped to {MAX_EMOTE_DURATION_SEC:.1f}s."
                    )

                t2 = progress.add_task(
                    f"Extracting 3D pose landmarks (MediaPipe {model})...",
                    total=None,
                )
                pose_seq = extract_pose_sequence(
                    norm.path,
                    fps=float(norm.fps),
                    model_variant=model,
                    debug_video_path=debug_path,
                )
                progress.remove_task(t2)

                t3 = progress.add_task(
                    "Solving R15 joints, smoothing, and loop blending...",
                    total=None,
                )
                anim = retarget_pose_to_r15(
                    pose_seq,
                    smooth_window=smooth,
                    loop_blend_sec=loop_blend,
                )
                progress.remove_task(t3)

                t4 = progress.add_task(
                    "Validating Marketplace constraints & exporting Luau...",
                    total=None,
                )
                report = validate_animation(
                    anim,
                    current_smooth=smooth,
                    current_loop_blend=loop_blend,
                )
                write_luau_script(
                    anim,
                    luau_path,
                    emote_name=emote_name,
                    rig_name=rig,
                    include_preview=not no_preview,
                )
                progress.remove_task(t4)

    except (
        FFmpegNotFoundError,
        VideoNormalizationError,
        PoseTrackingError,
        FileNotFoundError,
        ValueError,
    ) as exc:
        console.print(Panel(str(exc), title="Conversion Failed", border_style="red"))
        raise typer.Exit(code=1) from None

    console.print(
        f"[green]Pose coverage:[/green] {pose_seq.coverage_ratio * 100:.1f}% valid frames | "
        f"[green]Mean core visibility:[/green] {pose_seq.mean_core_visibility:.2f} | "
        f"[green]Frames:[/green] {len(anim.timestamps)} @ {int(anim.fps)} FPS"
    )
    _render_validation_table(report)

    summary_lines = [
        f"Luau script: [bold green]{luau_path}[/bold green]",
    ]
    if debug_path is not None:
        summary_lines.append(f"Debug video: [bold cyan]{debug_path}[/bold cyan]")
    summary_lines.append(
        "Next step: Execute the Luau file in Roblox Studio Command Bar or via MCP "
        "`execute_luau` (`datamodel_type: \"Edit\"`)."
    )

    border = "green" if report.overall_status == "PASS" else (
        "yellow" if report.overall_status == "WARN" else "red"
    )
    console.print(
        Panel(
            "\n".join(summary_lines),
            title=f"Export Complete — Validation {report.overall_status}",
            border_style=border,
        )
    )

    if report.overall_status == "FAIL":
        raise typer.Exit(code=2)


@app.command("doctor")
def doctor() -> None:
    """Check Python runtime, ffmpeg on PATH, required packages, and model cache status."""
    table = Table(title=f"r15-dance-forge Doctor (v{__version__})", show_lines=False)
    table.add_column("Component", style="bold")
    table.add_column("Status", justify="center")
    table.add_column("Details")

    # 1. Python version check
    py_ver = f"{sys.version_info.major}.{sys.version_info.minor}.{sys.version_info.micro}"
    py_minor = (sys.version_info.major, sys.version_info.minor)
    if py_minor < (3, 10):
        table.add_row("Python", _status_badge("FAIL"), f"{py_ver} (requires Python 3.10+)")
    elif sys.platform == "win32" and py_minor >= (3, 13):
        table.add_row(
            "Python",
            _status_badge("WARN"),
            f"{py_ver} (Windows: Python 3.10-3.12 recommended for official MediaPipe wheels)",
        )
    else:
        table.add_row("Python", _status_badge("OK"), f"{py_ver} ({sys.executable})")

    # 2. FFmpeg check
    ffmpeg_bin = shutil.which("ffmpeg")
    if ffmpeg_bin:
        ver_proc = subprocess.run(
            [ffmpeg_bin, "-version"],
            capture_output=True,
            text=True,
            check=False,
        )
        first_line = (
            ver_proc.stdout.splitlines()[0].strip()
            if ver_proc.returncode == 0 and ver_proc.stdout
            else ffmpeg_bin
        )
        table.add_row("ffmpeg", _status_badge("OK"), first_line)
    else:
        install_hint = (
            "winget install Gyan.FFmpeg"
            if sys.platform == "win32"
            else ("brew install ffmpeg" if sys.platform == "darwin" else "sudo apt install ffmpeg")
        )
        table.add_row(
            "ffmpeg",
            _status_badge("MISSING"),
            f"Not found on PATH — install via `{install_hint}`",
        )

    # 3. Required Python packages
    missing_pkgs: list[str] = []
    for pkg in REQUIRED_PACKAGES:
        try:
            ver = importlib.metadata.version(pkg)
            table.add_row(f"pkg: {pkg}", _status_badge("OK"), ver)
        except importlib.metadata.PackageNotFoundError:
            missing_pkgs.append(pkg)
            table.add_row(f"pkg: {pkg}", _status_badge("MISSING"), "Run `pip install -e .`")

    # 4. Hugging Face PoseLandmarker .task cache status
    for variant in ("heavy", "full"):
        cached_path = is_pose_model_cached(variant)
        if cached_path is not None:
            table.add_row(f"model: {variant}", _status_badge("CACHED"), str(cached_path))
        else:
            table.add_row(
                f"model: {variant}",
                _status_badge("INFO"),
                "Not cached yet (auto-downloads from Hugging Face on first run)",
            )

    console.print(table)

    issues: list[str] = []
    if not ffmpeg_bin:
        issues.append("ffmpeg is missing from PATH (required for `dance-forge convert`).")
    if missing_pkgs:
        issues.append(f"Missing Python packages: {', '.join(missing_pkgs)}.")

    if issues:
        console.print(
            Panel(
                "\n".join(f"• {msg}" for msg in issues),
                title="Environment Needs Attention",
                border_style="yellow",
            )
        )
    else:
        console.print(
            Panel(
                "All core dependencies are installed and ready for local emote forging!",
                title="Environment Ready",
                border_style="green",
            )
        )


if __name__ == "__main__":
    app()
