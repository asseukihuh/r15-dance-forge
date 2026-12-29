"""Batch folder conversion, live watch HTTP bridge, and Roblox Studio local sync plugin."""

from __future__ import annotations

import json
import os
import re
import sys
import tempfile
import threading
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

from r15_dance_forge.luau_export import (
    export_emotes_json,
    write_luau_script,
    write_rojo_emote_module,
    write_studio_bundle_luau,
)
from r15_dance_forge.pose import PoseSequence, extract_pose_sequence
from r15_dance_forge.retarget import RetargetedAnimation, retarget_pose_to_r15
from r15_dance_forge.validator import ValidationReport, validate_animation
from r15_dance_forge.verifier import render_verification_sheet
from r15_dance_forge.video import (
    DEFAULT_FPS,
    MAX_EMOTE_DURATION_SEC,
    NormalizedVideo,
    normalize_video,
)

VIDEO_EXTENSIONS: frozenset[str] = frozenset({".mp4", ".mov", ".webm", ".avi"})
DEFAULT_SYNC_PORT: int = 8765
PLUGIN_FILENAME: str = "DanceForgeSync.lua"
DEFAULT_ROJO_EMOTES_DIR: Path = Path("template") / "src" / "shared" / "Emotes"


@dataclass
class SingleConversionResult:
    """Outputs and diagnostics from converting a single video clip."""

    video_path: Path
    emote_name: str
    luau_path: Path
    debug_video_path: Path | None
    normalized: NormalizedVideo
    pose_seq: PoseSequence
    animation: RetargetedAnimation
    report: ValidationReport
    used_smooth: int
    retried_smooth: bool = False
    verify_image_path: Path | None = None


@dataclass
class BatchConversionResult:
    """Aggregated outcome from converting all videos in a folder."""

    converted: list[SingleConversionResult] = field(default_factory=list)
    errors: dict[Path, str] = field(default_factory=dict)
    bundle_luau_path: Path | None = None
    sync_json_path: Path | None = None


def derive_emote_name(video_path: Path) -> str:
    """Convert a video filename stem into a clean PascalCase Roblox identifier."""
    tokens = [tok for tok in re.split(r"[^A-Za-z0-9]+", video_path.stem) if tok]
    if not tokens:
        return "ForgedDance"
    name = "".join(tok[:1].upper() + tok[1:] for tok in tokens)
    if name[0].isdigit():
        name = f"Emote{name}"
    return name


def discover_videos(input_dir: Path) -> list[Path]:
    """Return all supported video files directly inside input_dir, sorted by filename."""
    if not input_dir.is_dir():
        return []
    return sorted(
        (
            p
            for p in input_dir.iterdir()
            if p.is_file() and p.suffix.lower() in VIDEO_EXTENSIONS
        ),
        key=lambda p: p.name.lower(),
    )


def convert_single_video(
    video_path: Path,
    *,
    output_dir: Path = Path("output"),
    emote_name: str | None = None,
    rig_name: str = "Rig",
    start: float = 0.0,
    duration: float = MAX_EMOTE_DURATION_SEC,
    fps: int = DEFAULT_FPS,
    smooth: int = 7,
    loop_blend: float = 0.6,
    sharpness: float = 0.7,
    model_variant: str = "heavy",
    debug_video: bool = False,
    verify_sheet: bool = True,
    include_preview: bool = True,
    auto_retry_smooth: bool = True,
    allow_cv2_fallback: bool = True,
) -> SingleConversionResult:
    """Run the full local video -> pose -> R15 -> validate -> Luau pipeline on one file."""
    resolved_name = emote_name.strip() if emote_name else derive_emote_name(video_path)
    luau_path = output_dir / f"{resolved_name}.luau"
    debug_path = output_dir / f"{resolved_name}_debug.mp4" if debug_video else None
    verify_path = output_dir / f"{resolved_name}_verify.png" if verify_sheet else None

    with tempfile.TemporaryDirectory(prefix="dance_forge_") as tmp_dir:
        norm_path = Path(tmp_dir) / "normalized.mp4"
        norm = normalize_video(
            video_path,
            norm_path,
            start=start,
            duration=duration,
            fps=fps,
            allow_cv2_fallback=allow_cv2_fallback,
        )
        pose_seq = extract_pose_sequence(
            norm.path,
            fps=float(norm.fps),
            model_variant=model_variant,
            debug_video_path=debug_path,
        )

        used_smooth = smooth
        anim = retarget_pose_to_r15(
            pose_seq,
            smooth_window=used_smooth,
            loop_blend_sec=loop_blend,
            sharpness=sharpness,
        )
        report = validate_animation(
            anim,
            current_smooth=used_smooth,
            current_loop_blend=loop_blend,
            pose_seq=pose_seq,
        )
        retried = False

        if auto_retry_smooth and smooth > 0:
            jump_check = next(
                (c for c in report.checks if c.name == "Max Joint Angular Jump"), None
            )
            if jump_check is not None and jump_check.status == "WARN":
                retry_smooth = max(11, used_smooth + 4)
                if retry_smooth % 2 == 0:
                    retry_smooth += 1
                anim_retry = retarget_pose_to_r15(
                    pose_seq,
                    smooth_window=retry_smooth,
                    loop_blend_sec=loop_blend,
                    sharpness=sharpness,
                )
                report_retry = validate_animation(
                    anim_retry,
                    current_smooth=retry_smooth,
                    current_loop_blend=loop_blend,
                    pose_seq=pose_seq,
                )
                if report_retry.max_angular_jump_deg < report.max_angular_jump_deg:
                    anim = anim_retry
                    report = report_retry
                    used_smooth = retry_smooth
                    retried = True

        if verify_path is not None and report.fidelity is not None:
            render_verification_sheet(
                norm.path,
                pose_seq,
                anim,
                report.fidelity,
                verify_path,
                emote_name=resolved_name,
                loop_blend_sec=loop_blend,
            )

    write_luau_script(
        anim,
        luau_path,
        emote_name=resolved_name,
        rig_name=rig_name,
        include_preview=include_preview,
        auto_spawn_rig=True,
    )
    if DEFAULT_ROJO_EMOTES_DIR.is_dir():
        write_rojo_emote_module(
            anim,
            DEFAULT_ROJO_EMOTES_DIR / f"{resolved_name}.luau",
            emote_name=resolved_name,
        )

    return SingleConversionResult(
        video_path=video_path,
        emote_name=resolved_name,
        luau_path=luau_path,
        debug_video_path=debug_path,
        normalized=norm,
        pose_seq=pose_seq,
        animation=anim,
        report=report,
        used_smooth=used_smooth,
        retried_smooth=retried,
        verify_image_path=verify_path if (verify_path and verify_path.is_file()) else None,
    )


def batch_convert_videos(
    input_dir: Path = Path("input"),
    output_dir: Path = Path("output"),
    *,
    rig_name: str = "Rig",
    start: float = 0.0,
    duration: float = MAX_EMOTE_DURATION_SEC,
    fps: int = DEFAULT_FPS,
    smooth: int = 7,
    loop_blend: float = 0.6,
    sharpness: float = 0.7,
    model_variant: str = "heavy",
    debug_video: bool = False,
    verify_sheet: bool = True,
    include_preview: bool = True,
    cache: dict[Path, tuple[tuple[int, int], SingleConversionResult]] | None = None,
    force: bool = False,
    on_progress: Callable[[str], None] | None = None,
) -> BatchConversionResult:
    """Convert all videos in input_dir and export a combined Studio bundle + JSON sync payload."""
    result = BatchConversionResult()
    videos = discover_videos(input_dir)
    if not videos:
        return result

    used_names: set[str] = set()
    emote_map: dict[str, RetargetedAnimation] = {}

    for video_path in videos:
        base_name = derive_emote_name(video_path)
        emote_name = base_name
        suffix = 2
        while emote_name in used_names:
            emote_name = f"{base_name}{suffix}"
            suffix += 1
        used_names.add(emote_name)

        stat = video_path.stat()
        sig = (stat.st_mtime_ns, stat.st_size)

        if cache is not None and not force and video_path in cache:
            cached_sig, cached_res = cache[video_path]
            if cached_sig == sig:
                result.converted.append(cached_res)
                emote_map[cached_res.emote_name] = cached_res.animation
                continue

        if on_progress is not None:
            on_progress(f"Converting {video_path.name} -> {emote_name}...")

        try:
            conv = convert_single_video(
                video_path,
                output_dir=output_dir,
                emote_name=emote_name,
                rig_name=rig_name,
                start=start,
                duration=duration,
                fps=fps,
                smooth=smooth,
                loop_blend=loop_blend,
                sharpness=sharpness,
                model_variant=model_variant,
                debug_video=debug_video,
                verify_sheet=verify_sheet,
                include_preview=include_preview,
            )
            result.converted.append(conv)
            emote_map[conv.emote_name] = conv.animation
            if cache is not None:
                cache[video_path] = (sig, conv)
        except Exception as exc:  # noqa: BLE001
            result.errors[video_path] = str(exc)

    if emote_map:
        bundle_path = output_dir / "_StudioBundle.luau"
        write_studio_bundle_luau(
            emote_map,
            bundle_path,
            rig_name=rig_name,
            include_preview=include_preview,
            auto_spawn_rig=True,
        )
        result.bundle_luau_path = bundle_path

        sync_json_path = output_dir / "_emotes_sync.json"
        sync_json_path.parent.mkdir(parents=True, exist_ok=True)
        payload = export_emotes_json(emote_map, rig_name=rig_name)
        sync_json_path.write_text(json.dumps(payload), encoding="utf-8")
        result.sync_json_path = sync_json_path

    return result


def generate_studio_plugin_luau(port: int = DEFAULT_SYNC_PORT) -> str:
    """Return the local Roblox Studio plugin Luau source for 1-click & Auto-Sync previewing."""
    base_url = f"http://127.0.0.1:{port}"
    return f"""-- DanceForgeSync.lua — Local Roblox Studio Plugin for r15-dance-forge
-- Install via `dance-forge install-plugin` (or copy into %LOCALAPPDATA%\\Roblox\\Plugins).
-- Connects strictly to localhost ({base_url}) started by `dance-forge watch` / `run_forge.bat`.

local ChangeHistoryService = game:GetService("ChangeHistoryService")
local HttpService = game:GetService("HttpService")
local Players = game:GetService("Players")
local RunService = game:GetService("RunService")
local Selection = game:GetService("Selection")
local StarterGui = game:GetService("StarterGui")

local BASE_URL = "{base_url}"

local toolbar = plugin:CreateToolbar("Dance Forge")
local syncButton = toolbar:CreateButton(
\t"SyncEmotes",
\t"Pull all converted R15 emotes from local dance-forge watcher into Studio",
\t"rbxassetid://4458901886",
\t"Sync Emotes"
)
local autoButton = toolbar:CreateButton(
\t"AutoSync",
\t"Automatically import new MP4 emotes as soon as dance-forge finishes converting them",
\t"rbxassetid://4458901886",
\t"Auto-Sync"
)

local autoEnabled = false
local lastVersion = -1
local isSyncing = false

local function makePose(name, cf, parent)
\tlocal pose = Instance.new("Pose")
\tpose.Name = name
\tpose.CFrame = cf
\tpose.Weight = 1
\tpose.Parent = parent
\treturn pose
end

local IDENTITY_QUAT = {{0, 0, 0, 1}}

local function quatCF(q, px, py, pz)
\tlocal v = q or IDENTITY_QUAT
\treturn CFrame.new(px or 0, py or 0, pz or 0, v[1], v[2], v[3], v[4])
end

local function findOrCreateRig(defaultRigName)
\tfor _, inst in ipairs(Selection:Get()) do
\t\tif inst:IsA("Model") and inst:FindFirstChildOfClass("Humanoid") then
\t\t\treturn inst
\t\tend
\tend

\tlocal existing = workspace:FindFirstChild(defaultRigName)
\tif existing and existing:IsA("Model") and existing:FindFirstChildOfClass("Humanoid") then
\t\treturn existing
\tend

\tlocal ok, created = pcall(function()
\t\tlocal desc = Instance.new("HumanoidDescription")
\t\tlocal model = Players:CreateHumanoidModelFromDescription(desc, Enum.HumanoidRigType.R15)
\t\tmodel.Name = defaultRigName
\t\tlocal hrp = model:FindFirstChild("HumanoidRootPart")
\t\tif hrp and hrp:IsA("BasePart") then
\t\t\thrp.Anchored = true
\t\tend
\t\tmodel:PivotTo(CFrame.new(0, 3.5, 0))
\t\tmodel.Parent = workspace
\t\treturn model
\tend)

\tif ok and created then
\t\tprint("[Dance Forge] Auto-spawned R15 rig at workspace." .. defaultRigName)
\t\treturn created
\tend

\terror("[Dance Forge] No R15 rig found. Insert one via Avatar -> Rig Builder and retry.")
end

local function installPreviewAndHud(rig, defaultEmoteName)
\tlocal oldPreview = rig:FindFirstChild("_EmotePreview")
\tif oldPreview then
\t\toldPreview:Destroy()
\tend
\tlocal oldHud = StarterGui:FindFirstChild("_DanceForgePreviewGui")
\tif oldHud then
\t\toldHud:Destroy()
\tend

\tlocal previewScript = Instance.new("Script")
\tpreviewScript.Name = "_EmotePreview"
\tpreviewScript.Source = string.format([=[
local RunService = game:GetService("RunService")
if not RunService:IsStudio() then
\treturn
end

local KeyframeSequenceProvider = game:GetService("KeyframeSequenceProvider")
local rig = script.Parent
local humanoid = rig:WaitForChild("Humanoid")
local animator = humanoid:FindFirstChildOfClass("Animator")
if not animator then
\tanimator = Instance.new("Animator")
\tanimator.Parent = humanoid
end

local switchEvent = rig:FindFirstChild("_DanceForgeSwitch")
if not switchEvent then
\tswitchEvent = Instance.new("RemoteEvent")
\tswitchEvent.Name = "_DanceForgeSwitch"
\tswitchEvent.Parent = rig
end

local animSaves = rig:WaitForChild("AnimSaves")
local tracks = {{}}
local orderedNames = {{}}

for _, child in ipairs(animSaves:GetChildren()) do
\tif child:IsA("KeyframeSequence") then
\t\tlocal ok, hashId = pcall(function()
\t\t\treturn KeyframeSequenceProvider:RegisterKeyframeSequence(child)
\t\tend)
\t\tif ok and hashId then
\t\t\tlocal animation = Instance.new("Animation")
\t\t\tanimation.Name = child.Name
\t\t\tanimation.AnimationId = hashId
\t\t\tlocal track = animator:LoadAnimation(animation)
\t\t\ttrack.Priority = Enum.AnimationPriority.Action
\t\t\ttrack.Looped = true
\t\t\ttracks[child.Name] = track
\t\t\ttable.insert(orderedNames, child.Name)
\t\tend
\tend
end

table.sort(orderedNames)
local defaultName = %q
local currentName = tracks[defaultName] and defaultName or orderedNames[1]
local currentSpeed = 1.0

local function playEmote(targetName, speed)
\tif speed and typeof(speed) == "number" then
\t\tcurrentSpeed = math.clamp(speed, 0.25, 2.5)
\tend
\tif targetName and tracks[targetName] then
\t\tfor name, tr in pairs(tracks) do
\t\t\tif name ~= targetName and tr.IsPlaying then
\t\t\t\ttr:Stop(0.15)
\t\t\tend
\t\tend
\t\tcurrentName = targetName
\t\tlocal active = tracks[currentName]
\t\tif not active.IsPlaying then
\t\t\tactive:Play(0.15)
\t\tend
\t\tactive:AdjustSpeed(currentSpeed)
\telseif currentName and tracks[currentName] then
\t\ttracks[currentName]:AdjustSpeed(currentSpeed)
\tend
end

if currentName then
\tplayEmote(currentName, 1.0)
end

switchEvent.OnServerEvent:Connect(function(_player, emoteName, speed)
\tplayEmote(emoteName, speed)
end)
]=], defaultEmoteName)
\tpreviewScript.Parent = rig

\tlocal hudGui = Instance.new("ScreenGui")
\thudGui.Name = "_DanceForgePreviewGui"
\thudGui.ResetOnSpawn = false
\thudGui.Parent = StarterGui

\tlocal hudScript = Instance.new("LocalScript")
\thudScript.Name = "SwitcherHUD"
\thudScript.Source = string.format([=[
local RunService = game:GetService("RunService")
if not RunService:IsStudio() then
\treturn
end

local rig = workspace:WaitForChild(%q, 10)
if not rig then
\treturn
end
local animSaves = rig:WaitForChild("AnimSaves", 10)
local switchEvent = rig:WaitForChild("_DanceForgeSwitch", 10)
if not animSaves or not switchEvent then
\treturn
end

local names = {{}}
for _, child in ipairs(animSaves:GetChildren()) do
\tif child:IsA("KeyframeSequence") then
\t\ttable.insert(names, child.Name)
\tend
end
table.sort(names)
if #names == 0 then
\treturn
end

local gui = script.Parent
local bar = Instance.new("Frame")
bar.AnchorPoint = Vector2.new(0.5, 1)
bar.Position = UDim2.new(0.5, 0, 1, -18)
bar.AutomaticSize = Enum.AutomaticSize.XY
bar.BackgroundColor3 = Color3.fromRGB(20, 22, 28)
bar.BackgroundTransparency = 0.12
bar.BorderSizePixel = 0
bar.Parent = gui

local corner = Instance.new("UICorner")
corner.CornerRadius = UDim.new(0, 10)
corner.Parent = bar

local pad = Instance.new("UIPadding")
pad.PaddingLeft = UDim.new(0, 12)
pad.PaddingRight = UDim.new(0, 12)
pad.PaddingTop = UDim.new(0, 8)
pad.PaddingBottom = UDim.new(0, 8)
pad.Parent = bar

local layout = Instance.new("UIListLayout")
layout.FillDirection = Enum.FillDirection.Horizontal
layout.HorizontalAlignment = Enum.HorizontalAlignment.Center
layout.VerticalAlignment = Enum.VerticalAlignment.Center
layout.Padding = UDim.new(0, 6)
layout.Parent = bar

local defaultName = %q
local activeName = table.find(names, defaultName) and defaultName or names[1]
local activeSpeed = 1.0
local emoteButtons = {{}}
local speedButtons = {{}}

local function refreshStyles()
\tfor name, btn in pairs(emoteButtons) do
\t\tbtn.BackgroundColor3 = (name == activeName)
\t\t\tand Color3.fromRGB(0, 168, 255)
\t\t\tor Color3.fromRGB(45, 49, 60)
\tend
\tfor spd, btn in pairs(speedButtons) do
\t\tbtn.BackgroundColor3 = (math.abs(spd - activeSpeed) < 0.01)
\t\t\tand Color3.fromRGB(46, 204, 113)
\t\t\tor Color3.fromRGB(45, 49, 60)
\tend
end

local function makeButton(label, order)
\tlocal btn = Instance.new("TextButton")
\tbtn.LayoutOrder = order
\tbtn.AutomaticSize = Enum.AutomaticSize.X
\tbtn.Size = UDim2.new(0, 0, 0, 30)
\tbtn.Text = "  " .. label .. "  "
\tbtn.Font = Enum.Font.GothamBold
\tbtn.TextSize = 13
\tbtn.TextColor3 = Color3.fromRGB(245, 248, 255)
\tbtn.BorderSizePixel = 0
\tlocal c = Instance.new("UICorner")
\tc.CornerRadius = UDim.new(0, 6)
\tc.Parent = btn
\tbtn.Parent = bar
\treturn btn
end

for i, emoteName in ipairs(names) do
\tlocal btn = makeButton(emoteName, i)
\temoteButtons[emoteName] = btn
\tbtn.MouseButton1Click:Connect(function()
\t\tactiveName = emoteName
\t\tswitchEvent:FireServer(activeName, activeSpeed)
\t\trefreshStyles()
\tend)
end

for j, spd in ipairs({{0.5, 1.0, 1.25}}) do
\tlocal btn = makeButton(string.format("%%.3gx", spd), 100 + j)
\tspeedButtons[spd] = btn
\tbtn.MouseButton1Click:Connect(function()
\t\tactiveSpeed = spd
\t\tswitchEvent:FireServer(activeName, activeSpeed)
\t\trefreshStyles()
\tend)
end

refreshStyles()
]=], rig.Name, defaultEmoteName)
\thudScript.Parent = hudGui
end

local function syncEmotes(quiet)
\tif isSyncing or RunService:IsRunning() then
\t\treturn
\tend
\tisSyncing = true

\tlocal ok, err = pcall(function()
\t\tlocal body = HttpService:GetAsync(BASE_URL .. "/emotes.json", true)
\t\tlocal payload = HttpService:JSONDecode(body)
\t\tlocal emotes = payload.emotes or {{}}
\t\tif #emotes == 0 then
\t\t\tif not quiet then
\t\t\t\twarn("[Dance Forge] No converted emotes yet. Drop .mp4 file(s) into input/.")
\t\t\tend
\t\t\treturn
\t\tend

\t\tlocal rig = findOrCreateRig(payload.rig_name or "Rig")
\t\tlocal animSaves = rig:FindFirstChild("AnimSaves")
\t\tif not animSaves then
\t\t\tanimSaves = Instance.new("Model")
\t\t\tanimSaves.Name = "AnimSaves"
\t\t\tanimSaves.Parent = rig
\t\tend

\t\tlocal imported = {{}}
\t\tfor _, entry in ipairs(emotes) do
\t\t\tlocal old = animSaves:FindFirstChild(entry.name)
\t\t\tif old then
\t\t\t\told:Destroy()
\t\t\tend

\t\t\tlocal kfs = Instance.new("KeyframeSequence")
\t\t\tkfs.Name = entry.name
\t\t\tkfs.Loop = true
\t\t\tkfs.Priority = Enum.AnimationPriority.Action

\t\t\tfor _, frame in ipairs(entry.frames) do
\t\t\t\tlocal kf = Instance.new("Keyframe")
\t\t\t\tkf.Time = frame.t

\t\t\t\tlocal root = makePose("HumanoidRootPart", CFrame.identity, kf)
\t\t\t\tlocal lt = makePose(
\t\t\t\t\t"LowerTorso",
\t\t\t\t\tquatCF(frame.LowerTorso, frame.hipX, frame.hipY, frame.hipZ),
\t\t\t\t\troot
\t\t\t\t)
\t\t\t\tlocal ut = makePose("UpperTorso", quatCF(frame.UpperTorso), lt)
\t\t\t\tmakePose("Head", quatCF(frame.Head), ut)

\t\t\t\tlocal lua = makePose("LeftUpperArm", quatCF(frame.LeftUpperArm), ut)
\t\t\t\tlocal lla = makePose("LeftLowerArm", quatCF(frame.LeftLowerArm), lua)
\t\t\t\tmakePose("LeftHand", quatCF(frame.LeftHand), lla)

\t\t\t\tlocal rua = makePose("RightUpperArm", quatCF(frame.RightUpperArm), ut)
\t\t\t\tlocal rla = makePose("RightLowerArm", quatCF(frame.RightLowerArm), rua)
\t\t\t\tmakePose("RightHand", quatCF(frame.RightHand), rla)

\t\t\t\tlocal lul = makePose("LeftUpperLeg", quatCF(frame.LeftUpperLeg), lt)
\t\t\t\tlocal lll = makePose("LeftLowerLeg", quatCF(frame.LeftLowerLeg), lul)
\t\t\t\tmakePose("LeftFoot", quatCF(frame.LeftFoot), lll)

\t\t\t\tlocal rul = makePose("RightUpperLeg", quatCF(frame.RightUpperLeg), lt)
\t\t\t\tlocal rll = makePose("RightLowerLeg", quatCF(frame.RightLowerLeg), rul)
\t\t\t\tmakePose("RightFoot", quatCF(frame.RightFoot), rll)

\t\t\t\tkfs:AddKeyframe(kf)
\t\t\tend

\t\t\tkfs.Parent = animSaves
\t\t\ttable.insert(imported, entry.name)
\t\tend

\t\tinstallPreviewAndHud(rig, imported[1])
\t\tSelection:Set({{ rig }})
\t\tpcall(function()
\t\t\tChangeHistoryService:SetWaypoint("Dance Forge Sync (" .. tostring(#imported) .. ")")
\t\tend)

\t\tprint(string.format(
\t\t\t"[Dance Forge] Synced %d emote(s) onto workspace.%s (%s). Press Play (F5) to verify!",
\t\t\t#imported,
\t\t\trig.Name,
\t\t\ttable.concat(imported, ", ")
\t\t))
\tend)

\tif not ok and not quiet then
\t\twarn(
\t\t\t"[Dance Forge] Could not reach " .. BASE_URL
\t\t\t.. ". Start `run_forge.bat` or `dance-forge watch` first. Details: " .. tostring(err)
\t\t)
\tend
\tisSyncing = false
end

syncButton.Click:Connect(function()
\tsyncEmotes(false)
end)

autoButton.Click:Connect(function()
\tautoEnabled = not autoEnabled
\tautoButton:SetActive(autoEnabled)
\tif autoEnabled then
\t\tprint("[Dance Forge] Auto-Sync enabled (watching " .. BASE_URL .. ").")
\t\tsyncEmotes(true)
\telse
\t\tprint("[Dance Forge] Auto-Sync paused.")
\tend
end)

task.spawn(function()
\twhile true do
\t\ttask.wait(2)
\t\tif autoEnabled and not RunService:IsRunning() and not isSyncing then
\t\t\tlocal ok, body = pcall(function()
\t\t\t\treturn HttpService:GetAsync(BASE_URL .. "/status.json", true)
\t\t\tend)
\t\t\tif ok and body then
\t\t\t\tlocal okDec, status = pcall(function()
\t\t\t\t\treturn HttpService:JSONDecode(body)
\t\t\t\tend)
\t\t\t\tif okDec and status and status.version and status.version > lastVersion then
\t\t\t\t\tlastVersion = status.version
\t\t\t\t\tif status.count and status.count > 0 then
\t\t\t\t\t\tsyncEmotes(true)
\t\t\t\t\tend
\t\t\t\tend
\t\t\tend
\t\tend
\tend
end)
"""


def default_roblox_plugins_dir() -> Path:
    """Resolve the local Roblox Studio Plugins directory on Windows or macOS."""
    if sys.platform == "win32":
        local_app_data = os.environ.get("LOCALAPPDATA")
        if local_app_data:
            return Path(local_app_data) / "Roblox" / "Plugins"
        return Path.home() / "AppData" / "Local" / "Roblox" / "Plugins"
    if sys.platform == "darwin":
        return Path.home() / "Documents" / "Roblox" / "Plugins"
    raise RuntimeError(
        "Could not auto-detect Roblox Studio Plugins directory on this OS. "
        "Pass `--plugin-dir <path>` explicitly."
    )


def install_studio_plugin(
    *,
    port: int = DEFAULT_SYNC_PORT,
    plugin_dir: Path | None = None,
) -> Path:
    """Install DanceForgeSync.lua into Roblox Studio's local Plugins folder."""
    target_dir = plugin_dir if plugin_dir is not None else default_roblox_plugins_dir()
    target_dir.mkdir(parents=True, exist_ok=True)
    target_file = target_dir / PLUGIN_FILENAME
    target_file.write_text(generate_studio_plugin_luau(port=port), encoding="utf-8")
    return target_file


def find_studio_mcp_command() -> tuple[str, list[str], Path | None]:
    """Return (command, args, detected_binary_path) for Roblox Studio's built-in MCP server."""
    if sys.platform == "win32":
        local_app_data = os.environ.get("LOCALAPPDATA")
        base = (
            Path(local_app_data)
            if local_app_data
            else Path.home() / "AppData" / "Local"
        )
        mcp_bat = base / "Roblox" / "mcp.bat"
        return (
            "cmd.exe",
            ["/c", "%LOCALAPPDATA%\\Roblox\\mcp.bat"],
            mcp_bat if mcp_bat.is_file() else None,
        )
    if sys.platform == "darwin":
        mac_bin = Path("/Applications/RobloxStudio.app/Contents/MacOS/StudioMCP")
        return (str(mac_bin), [], mac_bin if mac_bin.is_file() else None)
    return ("StudioMCP", [], None)


def write_project_mcp_configs(project_root: Path) -> tuple[Path, Path]:
    """Write project-scoped Roblox Studio MCP configs for Claude Code and Antigravity."""
    command, args, _detected = find_studio_mcp_command()

    claude_mcp = project_root / ".mcp.json"
    claude_payload = {
        "mcpServers": {
            "Roblox_Studio": {
                "type": "stdio",
                "command": command,
                "args": args,
            }
        }
    }
    claude_mcp.write_text(json.dumps(claude_payload, indent=2) + "\n", encoding="utf-8")

    agy_plugin_dir = project_root / ".agents" / "plugins" / "roblox-studio-mcp"
    agy_plugin_dir.mkdir(parents=True, exist_ok=True)
    (agy_plugin_dir / "plugin.json").write_text(
        json.dumps({"name": "roblox-studio-mcp"}, indent=2) + "\n",
        encoding="utf-8",
    )
    agy_mcp = agy_plugin_dir / "mcp_config.json"
    agy_payload = {
        "mcpServers": {
            "Roblox_Studio": {
                "command": command,
                "args": args,
            }
        }
    }
    agy_mcp.write_text(json.dumps(agy_payload, indent=2) + "\n", encoding="utf-8")

    return claude_mcp, agy_mcp


class _SyncState:
    def __init__(self, rig_name: str) -> None:
        self._lock = threading.Lock()
        self.version: int = 0
        self.payload: dict[str, object] = {
            "rig_name": rig_name,
            "joints": [],
            "emotes": [],
        }

    def update(self, payload: dict[str, object]) -> int:
        with self._lock:
            self.payload = payload
            self.version += 1
            return self.version

    def snapshot_status(self) -> bytes:
        with self._lock:
            emotes = self.payload.get("emotes", [])
            names = [e["name"] for e in emotes if isinstance(e, dict) and "name" in e]
            data = {
                "version": self.version,
                "count": len(names),
                "emotes": names,
                "rig_name": self.payload.get("rig_name", "Rig"),
            }
        return json.dumps(data).encode("utf-8")

    def snapshot_emotes(self) -> bytes:
        with self._lock:
            return json.dumps(self.payload).encode("utf-8")


def _make_sync_handler(state: _SyncState) -> type[BaseHTTPRequestHandler]:
    class DanceForgeSyncHandler(BaseHTTPRequestHandler):
        def do_GET(self) -> None:  # noqa: N802
            if self.path.startswith("/status.json"):
                body = state.snapshot_status()
            elif self.path.startswith("/emotes.json"):
                body = state.snapshot_emotes()
            else:
                self.send_response(404)
                self.end_headers()
                return

            self.send_response(200)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, format: str, *args: object) -> None:  # noqa: A002
            # Silence default stderr HTTP access logs to keep Rich CLI clean
            return

    return DanceForgeSyncHandler


def watch_and_serve(
    input_dir: Path,
    output_dir: Path,
    *,
    port: int = DEFAULT_SYNC_PORT,
    poll_interval: float = 1.5,
    rig_name: str = "Rig",
    start: float = 0.0,
    duration: float = MAX_EMOTE_DURATION_SEC,
    fps: int = DEFAULT_FPS,
    smooth: int = 7,
    loop_blend: float = 0.6,
    sharpness: float = 0.7,
    model_variant: str = "heavy",
    debug_video: bool = False,
    include_preview: bool = True,
    on_event: Callable[[str], None] | None = None,
) -> None:
    """Watch input_dir for dropped/edited videos and serve them live to Roblox Studio."""
    input_dir.mkdir(parents=True, exist_ok=True)
    output_dir.mkdir(parents=True, exist_ok=True)

    state = _SyncState(rig_name=rig_name)
    server = ThreadingHTTPServer(("127.0.0.1", port), _make_sync_handler(state))
    server_thread = threading.Thread(target=server.serve_forever, daemon=True)
    server_thread.start()

    cache: dict[Path, tuple[tuple[int, int], SingleConversionResult]] = {}
    last_snapshot: dict[Path, tuple[int, int]] = {}

    if on_event is not None:
        on_event(
            f"Live sync server listening on http://127.0.0.1:{port} | "
            f"Watching {input_dir.resolve()} for .mp4 files..."
        )

    try:
        while True:
            videos = discover_videos(input_dir)
            current_snapshot: dict[Path, tuple[int, int]] = {}
            for vid in videos:
                try:
                    st = vid.stat()
                    current_snapshot[vid] = (st.st_mtime_ns, st.st_size)
                except OSError:
                    continue

            if current_snapshot != last_snapshot:
                # Drop deleted files from cache
                for stale in list(cache.keys()):
                    if stale not in current_snapshot:
                        del cache[stale]

                batch = batch_convert_videos(
                    input_dir=input_dir,
                    output_dir=output_dir,
                    rig_name=rig_name,
                    start=start,
                    duration=duration,
                    fps=fps,
                    smooth=smooth,
                    loop_blend=loop_blend,
                    sharpness=sharpness,
                    model_variant=model_variant,
                    debug_video=debug_video,
                    include_preview=include_preview,
                    cache=cache,
                    on_progress=on_event,
                )

                emote_map = {c.emote_name: c.animation for c in batch.converted}
                payload = export_emotes_json(emote_map, rig_name=rig_name)
                ver = state.update(payload)

                if on_event is not None:
                    for path, err in batch.errors.items():
                        on_event(f"[ERROR] {path.name}: {err}")
                    if batch.converted:
                        names = ", ".join(c.emote_name for c in batch.converted)
                        on_event(
                            f"[READY v{ver}] {len(batch.converted)} emote(s) ready for Studio "
                            f"({names}) — click 'Sync Emotes' (or enable Auto-Sync) in Studio!"
                        )
                    elif not videos:
                        on_event("Waiting for .mp4 video(s) in input/...")

                last_snapshot = current_snapshot

            time.sleep(poll_interval)
    except KeyboardInterrupt:
        if on_event is not None:
            on_event("Stopping live watcher...")
    finally:
        server.shutdown()
        server.server_close()
