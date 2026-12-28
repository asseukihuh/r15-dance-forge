"""Offline unit tests for self-contained Roblox Studio Luau export."""

from __future__ import annotations

from pathlib import Path

from r15_dance_forge.luau_export import generate_luau_script, write_luau_script
from r15_dance_forge.pose import PoseSequence
from r15_dance_forge.retarget import R15_JOINT_NAMES, retarget_pose_to_r15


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
