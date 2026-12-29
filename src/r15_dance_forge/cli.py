"""Typer + Rich command-line interface for r15-dance-forge."""

from __future__ import annotations

import importlib.metadata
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
from r15_dance_forge.luau_export import write_luau_script, write_rojo_emote_module
from r15_dance_forge.pose import PoseTrackingError, extract_pose_sequence, is_pose_model_cached
from r15_dance_forge.retarget import retarget_pose_to_r15
from r15_dance_forge.studio_sync import (
    DEFAULT_ROJO_EMOTES_DIR,
    DEFAULT_SYNC_PORT,
    batch_convert_videos,
    derive_emote_name,
    find_studio_mcp_command,
    install_studio_plugin,
    watch_and_serve,
    write_project_mcp_configs,
)
from r15_dance_forge.validator import ValidationReport, validate_animation
from r15_dance_forge.verifier import render_verification_sheet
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
    sharpness: Annotated[
        float,
        typer.Option(
            "--sharpness",
            min=0.0,
            max=1.5,
            help="Velocity-adaptive accent sharpness & body articulation (0=soft, 0.7=balanced).",
        ),
    ] = 0.7,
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
    verify_sheet: Annotated[
        bool,
        typer.Option(
            "--verify-sheet/--no-verify-sheet",
            help="Write side-by-side video-vs-R15 visual check to output/<name>_verify.png.",
        ),
    ] = True,
    no_preview: Annotated[
        bool,
        typer.Option(
            "--no-preview",
            help="Skip attaching the Studio-only _EmotePreview auto-play script.",
        ),
    ] = False,
) -> None:
    """Convert a dance video into a smoothed, looping Roblox R15 Luau emote script."""
    emote_name = name.strip() if name else derive_emote_name(video)
    luau_path = output_dir / f"{emote_name}.luau"
    debug_path = output_dir / f"{emote_name}_debug.mp4" if debug_video else None
    verify_path = output_dir / f"{emote_name}_verify.png" if verify_sheet else None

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
                t1 = progress.add_task("Normalizing video...", total=None)
                norm = normalize_video(
                    video,
                    norm_path,
                    start=start,
                    duration=duration,
                    fps=fps,
                    allow_cv2_fallback=True,
                )
                progress.remove_task(t1)

                if norm.used_backend == "opencv":
                    console.print(
                        "[yellow]Note:[/yellow] ffmpeg not found on PATH; used built-in OpenCV "
                        "normalizer. (Install `winget install Gyan.FFmpeg` for faster decoding.)"
                    )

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
                    sharpness=sharpness,
                )
                progress.remove_task(t3)

                t4 = progress.add_task(
                    "Verifying video alignment, constraints & exporting Luau...",
                    total=None,
                )
                report = validate_animation(
                    anim,
                    current_smooth=smooth,
                    current_loop_blend=loop_blend,
                    pose_seq=pose_seq,
                )
                if verify_path is not None and report.fidelity is not None:
                    render_verification_sheet(
                        norm.path,
                        pose_seq,
                        anim,
                        report.fidelity,
                        verify_path,
                        emote_name=emote_name,
                        loop_blend_sec=loop_blend,
                    )
                write_luau_script(
                    anim,
                    luau_path,
                    emote_name=emote_name,
                    rig_name=rig,
                    include_preview=not no_preview,
                    auto_spawn_rig=True,
                )
                rojo_module_path: Path | None = None
                if DEFAULT_ROJO_EMOTES_DIR.is_dir():
                    rojo_module_path = write_rojo_emote_module(
                        anim,
                        DEFAULT_ROJO_EMOTES_DIR / f"{emote_name}.luau",
                        emote_name=emote_name,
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
    if rojo_module_path is not None:
        summary_lines.append(f"Rojo module: [bold cyan]{rojo_module_path}[/bold cyan]")
    if verify_path is not None and verify_path.is_file():
        summary_lines.append(f"Verify sheet: [bold cyan]{verify_path}[/bold cyan]")
    if debug_path is not None:
        summary_lines.append(f"Debug video: [bold cyan]{debug_path}[/bold cyan]")
    summary_lines.append(
        "Next step: Execute the Luau file in Roblox Studio Command Bar or via MCP "
        "`execute_luau` (`datamodel_type: \"Edit\"`), or use `dance-forge watch`."
    )

    border = (
        "green"
        if report.overall_status == "PASS"
        else ("yellow" if report.overall_status == "WARN" else "red")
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


@app.command("batch")
def batch(
    input_dir: Annotated[
        Path,
        typer.Argument(help="Folder containing one or more .mp4 dance videos."),
    ] = Path("input"),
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
        typer.Option("--duration", "-d", help="Clip length cap (<= 9.6s)."),
    ] = MAX_EMOTE_DURATION_SEC,
    fps: Annotated[
        int,
        typer.Option("--fps", min=12, max=30, help="Constant output FPS (12-30)."),
    ] = DEFAULT_FPS,
    smooth: Annotated[
        int,
        typer.Option("--smooth", min=0, help="Savitzky-Golay smoothing window."),
    ] = 7,
    loop_blend: Annotated[
        float,
        typer.Option("--loop-blend", min=0.0, help="Loop cross-fade window in seconds."),
    ] = 0.6,
    sharpness: Annotated[
        float,
        typer.Option(
            "--sharpness",
            min=0.0,
            max=1.5,
            help="Velocity-adaptive accent sharpness & body articulation (0=soft, 0.7=balanced).",
        ),
    ] = 0.7,
    model: Annotated[
        str,
        typer.Option("--model", help="MediaPipe PoseLandmarker model ('heavy' or 'full')."),
    ] = "heavy",
    output_dir: Annotated[
        Path,
        typer.Option("--output-dir", "-o", help="Directory for generated .luau outputs."),
    ] = Path("output"),
    debug_video: Annotated[
        bool,
        typer.Option("--debug-video", help="Export tracked-skeleton overlay videos."),
    ] = False,
    verify_sheet: Annotated[
        bool,
        typer.Option(
            "--verify-sheet/--no-verify-sheet",
            help="Export side-by-side video-vs-R15 visual verification PNGs.",
        ),
    ] = True,
    no_preview: Annotated[
        bool,
        typer.Option("--no-preview", help="Skip attaching _EmotePreview & Switcher HUD."),
    ] = False,
) -> None:
    """Convert all videos in input/ and build one Studio bundle with an Emote Switcher HUD."""
    console.print(
        Panel.fit(
            f"[bold cyan]r15-dance-forge batch[/bold cyan] v{__version__}\n"
            f"Scanning [bold]{input_dir}[/bold]  →  [bold]{output_dir}[/bold] "
            f"(Rig: [bold]workspace.{rig}[/bold])",
            border_style="cyan",
        )
    )

    result = batch_convert_videos(
        input_dir=input_dir,
        output_dir=output_dir,
        rig_name=rig,
        start=start,
        duration=duration,
        fps=fps,
        smooth=smooth,
        loop_blend=loop_blend,
        sharpness=sharpness,
        model_variant=model,
        debug_video=debug_video,
        verify_sheet=verify_sheet,
        include_preview=not no_preview,
        on_progress=lambda msg: console.print(f"[cyan]•[/cyan] {msg}"),
    )

    if not result.converted and not result.errors:
        console.print(
            Panel(
                f"No `.mp4` files found in `{input_dir}`.\n"
                "Drop one or more dance clips into `input/` and re-run `dance-forge batch`.",
                title="Nothing to Convert",
                border_style="yellow",
            )
        )
        return

    table = Table(title="Batch Conversion Summary")
    table.add_column("Video", style="bold")
    table.add_column("Emote Name", style="green")
    table.add_column("Validation", justify="center")
    table.add_column("Peak Jump", justify="right")
    table.add_column("Loop Seam", justify="right")
    table.add_column("Smooth", justify="right")

    for conv in result.converted:
        smooth_note = f"{conv.used_smooth} (auto)" if conv.retried_smooth else str(conv.used_smooth)
        table.add_row(
            conv.video_path.name,
            conv.emote_name,
            _status_badge(conv.report.overall_status),
            f"{conv.report.max_angular_jump_deg:.1f}°",
            f"{conv.report.loop_seam_deg:.1f}°",
            smooth_note,
        )

    for bad_path, err in result.errors.items():
        table.add_row(bad_path.name, "-", _status_badge("FAIL"), "-", "-", err[:42])

    console.print(table)

    if result.bundle_luau_path is not None:
        console.print(
            Panel(
                f"Combined Studio bundle: [bold green]{result.bundle_luau_path}[/bold green]\n"
                f"Imported emotes: [bold]{len(result.converted)}[/bold] "
                "(auto-spawns R15 Rig if missing + adds on-screen Emote Switcher HUD).\n"
                "Push via Studio MCP `execute_luau` (`Edit`) or use `dance-forge watch`.",
                title="Batch Ready for Roblox Studio",
                border_style="green",
            )
        )


@app.command("install-plugin")
def install_plugin(
    port: Annotated[
        int,
        typer.Option("--port", min=1024, max=65535, help="Local sync server port."),
    ] = DEFAULT_SYNC_PORT,
    plugin_dir: Annotated[
        Path | None,
        typer.Option("--plugin-dir", help="Custom Roblox Studio local Plugins directory."),
    ] = None,
) -> None:
    """Install the 1-click DanceForgeSync.lua local plugin into Roblox Studio."""
    try:
        installed_path = install_studio_plugin(port=port, plugin_dir=plugin_dir)
    except RuntimeError as exc:
        console.print(Panel(str(exc), title="Plugin Install Failed", border_style="red"))
        raise typer.Exit(code=1) from None

    console.print(
        Panel(
            f"Installed Roblox Studio plugin:\n[bold green]{installed_path}[/bold green]\n\n"
            "Next:\n"
            "1. Open (or restart) **Roblox Studio** — look for the **Dance Forge** toolbar "
            "under the **Plugins** tab (`Sync Emotes` & `Auto-Sync`).\n"
            "2. Run `dance-forge watch` (or double-click `run_forge.bat`) and drop `.mp4` "
            "files into `input/`.\n"
            "3. Click **Sync Emotes** (or toggle **Auto-Sync**) and press **Play (F5)**!",
            title="Roblox Studio Plugin Installed",
            border_style="green",
        )
    )


@app.command("watch")
def watch(
    input_dir: Annotated[
        Path,
        typer.Argument(help="Folder to watch for dropped .mp4 dance videos."),
    ] = Path("input"),
    output_dir: Annotated[
        Path,
        typer.Option("--output-dir", "-o", help="Folder for generated .luau outputs."),
    ] = Path("output"),
    rig: Annotated[
        str,
        typer.Option("--rig", "-r", help="Target R15 rig Model name inside workspace."),
    ] = "Rig",
    port: Annotated[
        int,
        typer.Option("--port", min=1024, max=65535, help="Localhost Studio sync HTTP port."),
    ] = DEFAULT_SYNC_PORT,
    fps: Annotated[
        int,
        typer.Option("--fps", min=12, max=30, help="Constant output FPS (12-30)."),
    ] = DEFAULT_FPS,
    smooth: Annotated[
        int,
        typer.Option("--smooth", min=0, help="Savitzky-Golay smoothing window."),
    ] = 7,
    loop_blend: Annotated[
        float,
        typer.Option("--loop-blend", min=0.0, help="Loop cross-fade window in seconds."),
    ] = 0.6,
    sharpness: Annotated[
        float,
        typer.Option(
            "--sharpness",
            min=0.0,
            max=1.5,
            help="Velocity-adaptive accent sharpness & body articulation (0=soft, 0.7=balanced).",
        ),
    ] = 0.7,
    model: Annotated[
        str,
        typer.Option("--model", help="MediaPipe PoseLandmarker model ('heavy' or 'full')."),
    ] = "heavy",
    debug_video: Annotated[
        bool,
        typer.Option("--debug-video", help="Also write tracked-skeleton overlay videos."),
    ] = False,
    install_plugin_first: Annotated[
        bool,
        typer.Option(
            "--install-plugin",
            help="Install/update DanceForgeSync.lua in Roblox Studio before watching.",
        ),
    ] = False,
) -> None:
    """Watch input/ for .mp4 videos, auto-convert them, and sync live to Roblox Studio."""
    if install_plugin_first:
        try:
            p_path = install_studio_plugin(port=port)
            console.print(f"[green]Plugin ready:[/green] {p_path}")
        except RuntimeError as exc:
            console.print(f"[yellow]Plugin install skipped:[/yellow] {exc}")

    console.print(
        Panel.fit(
            f"[bold cyan]r15-dance-forge Live Studio Watcher[/bold cyan] v{__version__}\n"
            f"1. Drop `.mp4` video(s) into [bold]{input_dir.resolve()}[/bold]\n"
            "2. Open Roblox Studio → **Plugins** tab → click **Sync Emotes** (or **Auto-Sync**)\n"
            "3. Press **Play (F5)** to switch between all your dances on screen!\n"
            "[dim]Press Ctrl+C to stop.[/dim]",
            border_style="cyan",
        )
    )

    watch_and_serve(
        input_dir=input_dir,
        output_dir=output_dir,
        port=port,
        rig_name=rig,
        fps=fps,
        smooth=smooth,
        loop_blend=loop_blend,
        sharpness=sharpness,
        model_variant=model,
        debug_video=debug_video,
        on_event=lambda msg: console.print(f"[cyan]›[/cyan] {msg}"),
    )


@app.command("setup-mcp")
def setup_mcp(
    project_root: Annotated[
        Path,
        typer.Option("--project-root", help="Repository root for .mcp.json and .agents/plugins/."),
    ] = Path("."),
) -> None:
    """Write Roblox Studio MCP configs for Antigravity and Claude Code for this OS."""
    claude_path, agy_path = write_project_mcp_configs(project_root)
    _cmd, _args, detected = find_studio_mcp_command()
    mcp_note = (
        f"Detected Roblox Studio MCP bridge: [bold green]{detected}[/bold green]"
        if detected is not None
        else "[yellow]Roblox Studio MCP binary not detected locally yet.[/yellow]"
    )
    console.print(
        Panel(
            f"{mcp_note}\n\n"
            f"• Antigravity plugin: [bold cyan]{agy_path}[/bold cyan]\n"
            f"• Claude Code config: [bold cyan]{claude_path}[/bold cyan]\n\n"
            "Final step in Roblox Studio:\n"
            "1. Open your place containing your R15 rig.\n"
            "2. Click **Assistant** (top-right) → **`...`** → **Manage MCP Servers** → "
            "toggle ON **Enable Studio as MCP server**.\n"
            "3. Reload/reconnect MCP in Antigravity or Claude Code, then ask the agent to "
            "convert the video(s) in `input/`!",
            title="Roblox Studio MCP Configured",
            border_style="green",
        )
    )


@app.command("build-template")
def build_template(
    output: Annotated[
        Path,
        typer.Option("--output", "-o", help="Output .rbxl Roblox Studio template path."),
    ] = Path("DanceForgeTemplate.rbxl"),
    project: Annotated[
        Path,
        typer.Option("--project", "-p", help="Rojo project file (default.project.json)."),
    ] = Path("default.project.json"),
) -> None:
    """Build the reusable DanceForgeTemplate.rbxl place file using Rojo."""
    rojo_bin = shutil.which("rojo")
    if rojo_bin is None:
        console.print(
            Panel(
                "Rojo CLI (`rojo`) was not found on PATH.\n"
                "Install it via `rokit install` or `winget install Rojo.Rojo`.",
                title="Rojo Not Found",
                border_style="red",
            )
        )
        raise typer.Exit(code=1)

    if not project.is_file():
        console.print(
            Panel(
                f"Rojo project file not found: {project}",
                title="Missing File",
                border_style="red",
            )
        )
        raise typer.Exit(code=1)

    proc = subprocess.run(
        [rojo_bin, "build", str(project), "-o", str(output)],
        capture_output=True,
        text=True,
        check=False,
    )
    if proc.returncode != 0 or not output.is_file():
        console.print(
            Panel(
                f"rojo build failed (exit code {proc.returncode}):\n{proc.stderr.strip()}",
                title="Template Build Failed",
                border_style="red",
            )
        )
        raise typer.Exit(code=1)

    console.print(
        Panel(
            f"Built Roblox Studio template: [bold green]{output.resolve()}[/bold green]\n"
            "Open it in Roblox Studio, run `rojo serve` (optional for hot reload), "
            "and press **Play (F5)**!",
            title="Rojo Template Built",
            border_style="green",
        )
    )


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
            _status_badge("WARN"),
            f"Not on PATH (built-in OpenCV fallback active; optional: `{install_hint}`)",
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

    # 5. Roblox Studio built-in MCP bridge & Rojo
    _mcp_cmd, _mcp_args, mcp_bin = find_studio_mcp_command()
    if mcp_bin is not None:
        table.add_row(
            "Studio MCP",
            _status_badge("OK"),
            f"{mcp_bin} (enable in Studio: Assistant -> ... -> Manage MCP Servers)",
        )
    else:
        table.add_row(
            "Studio MCP",
            _status_badge("WARN"),
            "Roblox Studio MCP bridge not found (install/update Roblox Studio)",
        )

    rojo_bin = shutil.which("rojo")
    if rojo_bin:
        r_proc = subprocess.run(
            [rojo_bin, "--version"],
            capture_output=True,
            text=True,
            check=False,
        )
        r_ver = r_proc.stdout.strip() if r_proc.returncode == 0 and r_proc.stdout else rojo_bin
        table.add_row("Rojo CLI", _status_badge("OK"), r_ver)
    else:
        table.add_row(
            "Rojo CLI",
            _status_badge("INFO"),
            "Optional (`rokit install` for template sync)",
        )

    console.print(table)

    if missing_pkgs:
        console.print(
            Panel(
                f"• Missing Python packages: {', '.join(missing_pkgs)}. Run `pip install -e .`.",
                title="Environment Needs Attention",
                border_style="yellow",
            )
        )
    else:
        note = (
            "Ready to convert `.mp4` videos right now! "
            "(Tip: run `run_forge.bat` or `dance-forge watch --install-plugin` "
            "for live Studio sync.)"
        )
        console.print(Panel(note, title="Environment Ready", border_style="green"))


if __name__ == "__main__":
    app()
