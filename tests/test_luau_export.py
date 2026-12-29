"""Offline unit tests for self-contained Roblox Studio Luau export."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from r15_dance_forge.luau_export import (
    generate_luau_script,
    generate_rojo_emote_module,
    write_luau_script,
)
from r15_dance_forge.pose import PoseSequence
from r15_dance_forge.retarget import R15_JOINT_NAMES, RetargetedAnimation, retarget_pose_to_r15


def test_generate_luau_script_with_preview(dance_pose_sequence: PoseSequence) -> None:
    anim = retarget_pose_to_r15(dance_pose_sequence, smooth_window=7, loop_blend_sec=0.6)
    luau = generate_luau_script(
        anim,
        emote_name="VictoryShuffle",
        rig_name="TestRig",
        include_preview=True,
    )

    assert 'local RIG_NAME = "TestRig"' in luau
    assert 'local EMOTE_NAME = "VictoryShuffle"' in luau
    assert 'Instance.new("KeyframeSequence")' in luau
    assert "kfs.Loop = true" in luau
    assert "Enum.AnimationPriority.Action" in luau
    assert 'animSaves.Name = "AnimSaves"' in luau
    assert '"HumanoidRootPart"' in luau
    for joint in R15_JOINT_NAMES:
        assert f'"{joint}"' in luau

    # Preview script assertions
    assert 'previewScript.Name = "_EmotePreview"' in luau
    assert "KeyframeSequenceProvider:RegisterKeyframeSequence(kfs)" in luau
    assert "RunService:IsStudio()" in luau
    assert "track.Looped = true" in luau


def test_generate_luau_script_without_preview(dance_pose_sequence: PoseSequence) -> None:
    anim = retarget_pose_to_r15(dance_pose_sequence, smooth_window=7, loop_blend_sec=0.6)
    luau = generate_luau_script(
        anim,
        emote_name="CleanEmote",
        rig_name="Rig",
        include_preview=False,
    )

    assert 'Instance.new("Script")' not in luau
    assert "RegisterKeyframeSequence" not in luau
    assert 'local EMOTE_NAME = "CleanEmote"' in luau


def test_write_luau_script_creates_file(
    tmp_path: Path,
    dance_pose_sequence: PoseSequence,
) -> None:
    anim = retarget_pose_to_r15(dance_pose_sequence, smooth_window=7, loop_blend_sec=0.6)
    out_file = tmp_path / "nested" / "Dance.luau"
    written = write_luau_script(anim, out_file, emote_name="Dance", rig_name="Rig")

    assert written == out_file
    assert out_file.is_file()
    content = out_file.read_text(encoding="utf-8")
    assert "ChangeHistoryService:SetWaypoint" in content


def test_rojo_module_30fps_max_duration_fits_roblox_source_limit() -> None:
    """Max-duration 9.6s @ 30 FPS 15-joint Rojo module must stay under Roblox's 200KB limit."""
    n_frames = 289
    timestamps = np.linspace(0.0, 9.6, n_frames, dtype=np.float64)
    phase = np.linspace(0.0, 4.0 * np.pi, n_frames, dtype=np.float64)

    local_quats: dict[str, np.ndarray] = {}
    for idx, joint in enumerate(R15_JOINT_NAMES):
        ang = 0.35 * np.sin(phase + idx * 0.41) + 0.1234
        ax = np.full(n_frames, 0.3714)
        ay = np.full(n_frames, -0.5571)
        az = np.full(n_frames, 0.7428)
        s = np.sin(0.5 * ang)
        c = np.cos(0.5 * ang)
        local_quats[joint] = np.column_stack([ax * s, ay * s, az * s, c])

    anim = RetargetedAnimation(
        fps=30.0,
        timestamps=timestamps,
        local_quats=local_quats,
        hip_bounce_y=0.18 * np.sin(phase + 0.25),
        hip_offset_x=0.32 * np.cos(phase + 0.13),
        hip_offset_z=0.07 * np.sin(2.0 * phase + 0.51),
    )

    mod_src = generate_rojo_emote_module(anim, emote_name="MaxLengthDance")
    size_bytes = len(mod_src.encode("utf-8"))
    assert size_bytes < 195_000, f"Rojo module too large for Roblox Script.Source: {size_bytes}B"
    assert "unpackFrames" in mod_src
    for joint in R15_JOINT_NAMES:
        assert f"{joint} =" in mod_src
