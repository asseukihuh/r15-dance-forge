"""Offline unit tests for OpenCV fallback, multi-emote Studio bundles, and Studio sync plugin."""

from __future__ import annotations

import json
from pathlib import Path

import cv2
import numpy as np
import pytest
from typer.testing import CliRunner

from r15_dance_forge.cli import app
from r15_dance_forge.luau_export import (
    export_emotes_json,
    generate_rojo_emote_module,
    generate_studio_bundle_luau,
    write_rojo_emote_module,
    write_studio_bundle_luau,
)
from r15_dance_forge.pose import PoseSequence
from r15_dance_forge.retarget import R15_JOINT_NAMES, retarget_pose_to_r15
from r15_dance_forge.studio_sync import (
    PLUGIN_FILENAME,
    discover_videos,
    generate_studio_plugin_luau,
    install_studio_plugin,
    write_project_mcp_configs,
)
from r15_dance_forge.video import MAX_EMOTE_DURATION_SEC, normalize_video

runner = CliRunner()


def _create_synthetic_mp4(path: Path, n_frames: int = 30, fps: float = 30.0) -> None:
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(str(path), fourcc, fps, (160, 120))
    assert writer.isOpened()
    try:
        for i in range(n_frames):
            frame = np.full((120, 160, 3), (i * 8) % 255, dtype=np.uint8)
            writer.write(frame)
    finally:
        writer.release()


def test_normalize_video_opencv_fallback_without_ffmpeg(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    src = tmp_path / "sample.mp4"
    dst = tmp_path / "normalized.mp4"
    _create_synthetic_mp4(src, n_frames=30, fps=30.0)

    monkeypatch.setattr("r15_dance_forge.video.shutil.which", lambda _cmd: None)
    norm = normalize_video(
        src,
        dst,
        start=0.0,
        duration=15.0,
        fps=15,
        allow_cv2_fallback=True,
    )

    assert norm.used_backend == "opencv"
    assert norm.was_clamped is True
    assert norm.effective_duration_sec == pytest.approx(MAX_EMOTE_DURATION_SEC)
    assert dst.is_file() and dst.stat().st_size > 0

    cap = cv2.VideoCapture(str(dst))
    try:
        count = 0
        while cap.read()[0]:
            count += 1
    finally:
        cap.release()
    assert count >= 2


def test_studio_bundle_luau_includes_multiple_emotes_autorig_and_hud(
    tmp_path: Path,
    dance_pose_sequence: PoseSequence,
    neutral_pose_sequence: PoseSequence,
) -> None:
    anim_a = retarget_pose_to_r15(dance_pose_sequence, smooth_window=7, loop_blend_sec=0.6)
    anim_b = retarget_pose_to_r15(neutral_pose_sequence, smooth_window=5, loop_blend_sec=0.4)
    emotes = {"DanceOne": anim_a, "IdleTwo": anim_b}

    luau = generate_studio_bundle_luau(emotes, rig_name="Rig", include_preview=True)
    assert 'name = "DanceOne"' in luau
    assert 'name = "IdleTwo"' in luau
    assert "CreateHumanoidModelFromDescription" in luau
    assert "_DanceForgePreviewGui" in luau
    assert "_DanceForgeSwitch" in luau
    assert "kfs.Loop = true" in luau
    assert "Enum.AnimationPriority.Action" in luau

    out_path = write_studio_bundle_luau(emotes, tmp_path / "_StudioBundle.luau")
    assert out_path.is_file()


def test_export_emotes_json_schema(dance_pose_sequence: PoseSequence) -> None:
    anim = retarget_pose_to_r15(dance_pose_sequence, smooth_window=7, loop_blend_sec=0.6)
    payload = export_emotes_json({"WaveDance": anim}, rig_name="Rig")

    assert payload["rig_name"] == "Rig"
    assert payload["joints"] == list(R15_JOINT_NAMES)
    emotes = payload["emotes"]
    assert isinstance(emotes, list) and len(emotes) == 1
    first = emotes[0]
    assert first["name"] == "WaveDance"
    assert first["fps"] == 15
    assert len(first["frames"]) == len(anim.timestamps)
    assert len(first["frames"][0]["RightUpperArm"]) == 4


def test_install_studio_plugin_and_discover_videos(tmp_path: Path) -> None:
    plugin_src = generate_studio_plugin_luau(port=9123)
    assert "http://127.0.0.1:9123" in plugin_src
    assert 'plugin:CreateToolbar("Dance Forge")' in plugin_src
    assert "CreateHumanoidModelFromDescription" in plugin_src

    installed = install_studio_plugin(port=9123, plugin_dir=tmp_path / "plugins")
    assert installed.name == PLUGIN_FILENAME
    assert installed.is_file()

    vid_dir = tmp_path / "in"
    vid_dir.mkdir()
    (vid_dir / "b.mp4").write_bytes(b"x")
    (vid_dir / "a.MP4").write_bytes(b"x")
    (vid_dir / "notes.txt").write_text("ignore", encoding="utf-8")

    found = discover_videos(vid_dir)
    assert [p.name for p in found] == ["a.MP4", "b.mp4"]


def test_new_cli_commands_help() -> None:
    for cmd in (
        ["batch", "--help"],
        ["watch", "--help"],
        ["install-plugin", "--help"],
        ["setup-mcp", "--help"],
        ["build-template", "--help"],
    ):
        res = runner.invoke(app, cmd)
        assert res.exit_code == 0, f"{cmd} failed: {res.stdout}"


def test_rojo_template_project_and_emote_module(
    tmp_path: Path,
    dance_pose_sequence: PoseSequence,
) -> None:
    repo_root = Path(__file__).resolve().parent.parent
    project_cfg = json.loads((repo_root / "default.project.json").read_text(encoding="utf-8"))
    tree = project_cfg["tree"]
    assert tree["Workspace"]["$ignoreUnknownInstances"] is True
    assert tree["ReplicatedStorage"]["DanceForgeEmotes"]["$path"] == "template/src/shared/Emotes"
    assert (repo_root / "template" / "src" / "shared" / "Emotes" / "DemoWave.luau").is_file()

    anim = retarget_pose_to_r15(dance_pose_sequence, smooth_window=7, loop_blend_sec=0.6)
    mod_src = generate_rojo_emote_module(anim, emote_name="RojoDance")
    assert 'name = "RojoDance"' in mod_src
    for joint in R15_JOINT_NAMES:
        assert f"{joint} =" in mod_src

    mod_path = write_rojo_emote_module(anim, tmp_path / "RojoDance.luau", emote_name="RojoDance")
    assert mod_path.is_file()


def test_project_mcp_configs_for_antigravity_and_claude_code(tmp_path: Path) -> None:
    repo_root = Path(__file__).resolve().parent.parent

    claude_cfg = json.loads((repo_root / ".mcp.json").read_text(encoding="utf-8"))
    assert "Roblox_Studio" in claude_cfg["mcpServers"]

    agy_plugin_dir = repo_root / ".agents" / "plugins" / "roblox-studio-mcp"
    agy_manifest = json.loads((agy_plugin_dir / "plugin.json").read_text(encoding="utf-8"))
    agy_cfg = json.loads((agy_plugin_dir / "mcp_config.json").read_text(encoding="utf-8"))
    assert agy_manifest["name"] == "roblox-studio-mcp"
    assert "Roblox_Studio" in agy_cfg["mcpServers"]

    out_claude, out_agy = write_project_mcp_configs(tmp_path)
    assert out_claude.is_file() and out_agy.is_file()
    assert "Roblox_Studio" in json.loads(out_claude.read_text(encoding="utf-8"))["mcpServers"]
    assert "Roblox_Studio" in json.loads(out_agy.read_text(encoding="utf-8"))["mcpServers"]


def test_luau_resolves_existing_r15_and_doctor_checks_studio_mcp(
    dance_pose_sequence: PoseSequence,
) -> None:
    anim = retarget_pose_to_r15(dance_pose_sequence, smooth_window=7, loop_blend_sec=0.6)
    luau = generate_studio_bundle_luau({"TestEmote": anim}, rig_name="Rig")
    assert "Enum.HumanoidRigType.R15" in luau
    assert "Selection:Get()" in luau
    assert "_TargetRig" in luau

    doc_res = runner.invoke(app, ["doctor"])
    assert doc_res.exit_code == 0
    assert "Studio MCP" in doc_res.stdout
