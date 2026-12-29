"""Self-contained Roblox Studio Luau script & JSON generators for R15 KeyframeSequences."""

from __future__ import annotations

from pathlib import Path

from r15_dance_forge.retarget import R15_JOINT_NAMES, RetargetedAnimation

R15_POSE_TREE: dict[str, tuple[str, ...]] = {
    "HumanoidRootPart": ("LowerTorso",),
    "LowerTorso": ("UpperTorso", "LeftUpperLeg", "RightUpperLeg"),
    "UpperTorso": ("Head", "LeftUpperArm", "RightUpperArm"),
    "Head": (),
    "LeftUpperArm": ("LeftLowerArm",),
    "LeftLowerArm": ("LeftHand",),
    "LeftHand": (),
    "RightUpperArm": ("RightLowerArm",),
    "RightLowerArm": ("RightHand",),
    "RightHand": (),
    "LeftUpperLeg": ("LeftLowerLeg",),
    "LeftLowerLeg": ("LeftFoot",),
    "LeftFoot": (),
    "RightUpperLeg": ("RightLowerLeg",),
    "RightLowerLeg": ("RightFoot",),
    "RightFoot": (),
}


def _luau_quote(text: str) -> str:
    """Safely encode a string as a double-quoted Luau literal."""
    escaped = (
        text.replace("\\", "\\\\")
        .replace('"', '\\"')
        .replace("\n", "\\n")
        .replace("\r", "\\r")
    )
    return f'"{escaped}"'


def _fmt_num(val: float) -> str:
    """Format a float to at most 4 decimal places without trailing zeros or '-0'."""
    rounded = round(float(val), 4)
    if abs(rounded) < 5e-5:
        return "0"
    return f"{rounded:.4f}".rstrip("0").rstrip(".")


def _format_packed_frames_block(anim: RetargetedAnimation, indent: str = "\t") -> str:
    frame_lines: list[str] = []
    hip_x_arr = anim.hip_offset_x
    hip_z_arr = anim.hip_offset_z
    for idx in range(len(anim.timestamps)):
        vals = [
            _fmt_num(float(anim.timestamps[idx])),
            _fmt_num(float(hip_x_arr[idx]) if hip_x_arr is not None else 0.0),
            _fmt_num(float(anim.hip_bounce_y[idx])),
            _fmt_num(float(hip_z_arr[idx]) if hip_z_arr is not None else 0.0),
        ]
        for joint in R15_JOINT_NAMES:
            q = anim.local_quats[joint][idx]
            vals.extend(_fmt_num(float(v)) for v in q)
        frame_lines.append(f"{indent}{{{','.join(vals)}}},")
    return "\n".join(frame_lines)


def _luau_unpack_frames_func() -> str:
    """Return a Luau helper unpacking compact 64-number rows into named frame tables."""
    joint_lines = []
    for idx, joint in enumerate(R15_JOINT_NAMES):
        base = 5 + idx * 4
        joint_lines.append(
            f"\t\t\t{joint} = {{r[{base}], r[{base + 1}], r[{base + 2}], r[{base + 3}]}},"
        )
    joints_body = "\n".join(joint_lines)
    return (
        "local function unpackFrames(raw)\n"
        "\tlocal out = table.create(#raw)\n"
        "\tfor i, r in ipairs(raw) do\n"
        "\t\tout[i] = {\n"
        "\t\t\tt = r[1], hipX = r[2], hipY = r[3], hipZ = r[4],\n"
        f"{joints_body}\n"
        "\t\t}\n"
        "\tend\n"
        "\treturn out\n"
        "end"
    )


def _rig_resolver_luau(auto_spawn_rig: bool) -> str:
    spawn_block = ""
    if auto_spawn_rig:
        spawn_block = """
if not rig then
\tlocal ok, created = pcall(function()
\t\tlocal Players = game:GetService("Players")
\t\tlocal desc = Instance.new("HumanoidDescription")
\t\tlocal model = Players:CreateHumanoidModelFromDescription(desc, Enum.HumanoidRigType.R15)
\t\tmodel.Name = RIG_NAME
\t\tlocal hrp = model:FindFirstChild("HumanoidRootPart")
\t\tif hrp and hrp:IsA("BasePart") then
\t\t\thrp.Anchored = true
\t\tend
\t\tmodel:PivotTo(CFrame.new(0, 3.5, 0))
\t\tmodel.Parent = workspace
\t\treturn model
\tend)
\tif ok and created then
\t\trig = created
\t\tprint("[r15-dance-forge] Auto-spawned R15 rig at workspace." .. RIG_NAME)
\tend
end
"""
    return f"""local Selection = game:GetService("Selection")

local function isR15Model(inst: Instance?): boolean
\tif not inst or not inst:IsA("Model") then
\t\treturn false
\tend
\tlocal hum = inst:FindFirstChildOfClass("Humanoid")
\treturn hum ~= nil and hum.RigType == Enum.HumanoidRigType.R15
end

local rig: Instance? = workspace:FindFirstChild(RIG_NAME)
if rig and not (rig:IsA("Model") and rig:FindFirstChildOfClass("Humanoid")) then
\trig = nil
end

-- If using default "Rig" name and workspace.Rig is absent, reuse the user's existing R15 rig
if not rig and RIG_NAME == "Rig" then
\tfor _, selected in ipairs(Selection:Get()) do
\t\tif isR15Model(selected) then
\t\t\trig = selected
\t\t\tbreak
\t\tend
\tend
\tif not rig then
\t\tfor _, child in ipairs(workspace:GetChildren()) do
\t\t\tif isR15Model(child) then
\t\t\t\trig = child
\t\t\t\tbreak
\t\t\tend
\t\tend
\tend
\tif not rig then
\t\tfor _, desc in ipairs(workspace:GetDescendants()) do
\t\t\tif isR15Model(desc) then
\t\t\t\trig = desc
\t\t\t\tbreak
\t\t\tend
\t\tend
\tend
end{spawn_block}
if not rig then
\tlocal rigs = {{}}
\tfor _, child in ipairs(workspace:GetChildren()) do
\t\tif child:IsA("Model") and child:FindFirstChildOfClass("Humanoid") then
\t\t\ttable.insert(rigs, child.Name)
\t\tend
\tend
\tlocal hint = #rigs > 0 and ("Found rigs: " .. table.concat(rigs, ", "))
\t\tor "Insert an R15 rig via Avatar -> Rig Builder first."
\terror(string.format("[r15-dance-forge] Could not find workspace.%s. %s", RIG_NAME, hint))
end"""


def build_switcher_preview_luau(default_emote_name: str, rig_name: str) -> str:
    """Return Luau code attaching _EmotePreview server script + StarterGui switcher HUD."""
    quoted_default = _luau_quote(default_emote_name)
    quoted_rig = _luau_quote(rig_name)
    return f"""
-- Attach Studio-only auto-preview script + on-screen Emote Switcher HUD
-- (Skipped automatically when DanceForgeTemplate's DanceForgeStageServer is already present)
local ServerScriptService = game:GetService("ServerScriptService")
local StarterGui = game:GetService("StarterGui")
local existingPreview = rig:FindFirstChild("_EmotePreview")
if existingPreview then
\texistingPreview:Destroy()
end
local existingHud = StarterGui:FindFirstChild("_DanceForgePreviewGui")
if existingHud then
\texistingHud:Destroy()
end

if not ServerScriptService:FindFirstChild("DanceForgeStageServer") then
local previewScript = Instance.new("Script")
previewScript.Name = "_EmotePreview"
previewScript.Source = [[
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
\t\tlocal kfs = child
\t\tlocal ok, hashId = pcall(function()
\t\t\treturn KeyframeSequenceProvider:RegisterKeyframeSequence(kfs)
\t\tend)
\t\tif ok and hashId then
\t\t\tlocal animation = Instance.new("Animation")
\t\t\tanimation.Name = kfs.Name
\t\t\tanimation.AnimationId = hashId
\t\t\tlocal track = animator:LoadAnimation(animation)
\t\t\ttrack.Priority = Enum.AnimationPriority.Action
\t\t\ttrack.Looped = true
\t\t\ttracks[kfs.Name] = track
\t\t\ttable.insert(orderedNames, kfs.Name)
\t\tend
\tend
end

table.sort(orderedNames)
local currentName = tracks[{quoted_default}] and {quoted_default} or orderedNames[1]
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
]]
previewScript.Parent = rig

local hudGui = Instance.new("ScreenGui")
hudGui.Name = "_DanceForgePreviewGui"
hudGui.ResetOnSpawn = false
hudGui.Parent = StarterGui

local targetRigRef = Instance.new("ObjectValue")
targetRigRef.Name = "_TargetRig"
targetRigRef.Value = rig
targetRigRef.Parent = hudGui

local hudScript = Instance.new("LocalScript")
hudScript.Name = "SwitcherHUD"
hudScript.Source = [[
local RunService = game:GetService("RunService")
if not RunService:IsStudio() then
\treturn
end

local gui = script.Parent
local ref = gui:FindFirstChild("_TargetRig")
local rig = (ref and ref:IsA("ObjectValue") and ref.Value)
\tor workspace:WaitForChild({quoted_rig}, 10)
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

local bar = Instance.new("Frame")
bar.Name = "Bar"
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

local activeName = table.find(names, {quoted_default}) and {quoted_default} or names[1]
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
\tbtn.AutoButtonColor = true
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
\tlocal btn = makeButton(string.format("%.3gx", spd), 100 + j)
\tspeedButtons[spd] = btn
\tbtn.MouseButton1Click:Connect(function()
\t\tactiveSpeed = spd
\t\tswitchEvent:FireServer(activeName, activeSpeed)
\t\trefreshStyles()
\tend)
end

refreshStyles()
]]
hudScript.Parent = hudGui
end
"""


def _cleanup_preview_luau() -> str:
    return """
-- Preview script skipped (--no-preview); clean up any old preview helpers
local StarterGui = game:GetService("StarterGui")
local existingPreview = rig:FindFirstChild("_EmotePreview")
if existingPreview then
\texistingPreview:Destroy()
end
local existingHud = StarterGui:FindFirstChild("_DanceForgePreviewGui")
if existingHud then
\texistingHud:Destroy()
end
"""


def generate_luau_script(
    anim: RetargetedAnimation,
    *,
    emote_name: str = "ForgedDance",
    rig_name: str = "Rig",
    include_preview: bool = True,
    auto_spawn_rig: bool = True,
) -> str:
    """Generate a self-contained Luau script that constructs a looped R15 KeyframeSequence.

    Compatible with both Roblox Studio's Command Bar and MCP `execute_luau` (`Edit` mode).
    """
    n_frames = len(anim.timestamps)
    duration_sec = float(anim.timestamps[-1]) if n_frames > 0 else 0.0
    frames_block = _format_packed_frames_block(anim)
    unpack_fn = _luau_unpack_frames_func()

    preview_section = (
        build_switcher_preview_luau(emote_name, rig_name)
        if include_preview
        else _cleanup_preview_luau()
    )

    header_meta = (
        f"-- Emote: {emote_name} | Rig: workspace.{rig_name} "
        f"| Frames: {n_frames} | Duration: {duration_sec:.2f}s"
    )
    script = f"""-- Generated by r15-dance-forge (100% local, free R15 emote pipeline)
{header_meta}
-- Run in Roblox Studio Command Bar or via Studio MCP execute_luau (datamodel_type: "Edit").

local ChangeHistoryService = game:GetService("ChangeHistoryService")

local RIG_NAME = {_luau_quote(rig_name)}
local EMOTE_NAME = {_luau_quote(emote_name)}

{_rig_resolver_luau(auto_spawn_rig=auto_spawn_rig)}

local animSaves = rig:FindFirstChild("AnimSaves")
if not animSaves then
\tanimSaves = Instance.new("Model")
\tanimSaves.Name = "AnimSaves"
\tanimSaves.Parent = rig
end

local existing = animSaves:FindFirstChild(EMOTE_NAME)
if existing then
\texisting:Destroy()
end

local kfs = Instance.new("KeyframeSequence")
kfs.Name = EMOTE_NAME
kfs.Loop = true
kfs.Priority = Enum.AnimationPriority.Action

{unpack_fn}

local FRAMES = unpackFrames({{
{frames_block}
}})

local function makePose(name: string, cf: CFrame, parent: Instance): Pose
\tlocal pose = Instance.new("Pose")
\tpose.Name = name
\tpose.CFrame = cf
\tpose.Weight = 1
\tpose.Parent = parent
\treturn pose
end

local IDENTITY_QUAT = {{0, 0, 0, 1}}

local function quatCF(q: {{ number }}?, px: number?, py: number?, pz: number?): CFrame
\tlocal v = q or IDENTITY_QUAT
\treturn CFrame.new(px or 0, py or 0, pz or 0, v[1], v[2], v[3], v[4])
end

for _, frame in ipairs(FRAMES) do
\tlocal keyframe = Instance.new("Keyframe")
\tkeyframe.Time = frame.t

\tlocal rootPose = makePose("HumanoidRootPart", CFrame.identity, keyframe)
\tlocal lowerTorso = makePose(
\t\t"LowerTorso",
\t\tquatCF(frame.LowerTorso, frame.hipX, frame.hipY, frame.hipZ),
\t\trootPose
\t)
\tlocal upperTorso = makePose("UpperTorso", quatCF(frame.UpperTorso), lowerTorso)
\tmakePose("Head", quatCF(frame.Head), upperTorso)

\tlocal leftUpperArm = makePose("LeftUpperArm", quatCF(frame.LeftUpperArm), upperTorso)
\tlocal leftLowerArm = makePose("LeftLowerArm", quatCF(frame.LeftLowerArm), leftUpperArm)
\tmakePose("LeftHand", quatCF(frame.LeftHand), leftLowerArm)

\tlocal rightUpperArm = makePose("RightUpperArm", quatCF(frame.RightUpperArm), upperTorso)
\tlocal rightLowerArm = makePose("RightLowerArm", quatCF(frame.RightLowerArm), rightUpperArm)
\tmakePose("RightHand", quatCF(frame.RightHand), rightLowerArm)

\tlocal leftUpperLeg = makePose("LeftUpperLeg", quatCF(frame.LeftUpperLeg), lowerTorso)
\tlocal leftLowerLeg = makePose("LeftLowerLeg", quatCF(frame.LeftLowerLeg), leftUpperLeg)
\tmakePose("LeftFoot", quatCF(frame.LeftFoot), leftLowerLeg)

\tlocal rightUpperLeg = makePose("RightUpperLeg", quatCF(frame.RightUpperLeg), lowerTorso)
\tlocal rightLowerLeg = makePose("RightLowerLeg", quatCF(frame.RightLowerLeg), rightUpperLeg)
\tmakePose("RightFoot", quatCF(frame.RightFoot), rightLowerLeg)

\tkfs:AddKeyframe(keyframe)
end

kfs.Parent = animSaves
{preview_section}
pcall(function()
\tSelection:Set({{ rig }})
\tChangeHistoryService:SetWaypoint("Import R15 Emote: " .. EMOTE_NAME)
end)

local summary = string.format(
\t"[r15-dance-forge] Imported '%s' (%d keyframes, %.2fs) into %s.AnimSaves.%s",
\tEMOTE_NAME,
\t#FRAMES,
\t{duration_sec:.2f},
\trig:GetFullName(),
\tEMOTE_NAME
)
print(summary)
return summary
"""
    return script


def generate_studio_bundle_luau(
    emotes: dict[str, RetargetedAnimation],
    *,
    rig_name: str = "Rig",
    include_preview: bool = True,
    auto_spawn_rig: bool = True,
) -> str:
    """Generate one combined Luau script importing multiple emotes + interactive Studio HUD."""
    if not emotes:
        raise ValueError("emotes mapping must contain at least one RetargetedAnimation")

    emote_names = list(emotes.keys())
    default_emote = emote_names[0]

    emote_entries: list[str] = []
    for ename, anim in emotes.items():
        frames_block = _format_packed_frames_block(anim, indent="\t\t\t")
        q_name = _luau_quote(ename)
        emote_entries.append(
            f"\t{{\n\t\tname = {q_name},\n\t\tframes = unpackFrames({{\n"
            f"{frames_block}\n\t\t}}),\n\t}},"
        )
    bundle_table = "\n".join(emote_entries)
    unpack_fn = _luau_unpack_frames_func()

    preview_section = (
        build_switcher_preview_luau(default_emote, rig_name)
        if include_preview
        else _cleanup_preview_luau()
    )

    return f"""-- Generated by r15-dance-forge (Multi-Emote Studio Bundle)
-- Emotes ({len(emote_names)}): {", ".join(emote_names)} | Rig: workspace.{rig_name}
-- Run in Roblox Studio Command Bar or via Studio MCP execute_luau (datamodel_type: "Edit").

local ChangeHistoryService = game:GetService("ChangeHistoryService")

local RIG_NAME = {_luau_quote(rig_name)}

{_rig_resolver_luau(auto_spawn_rig=auto_spawn_rig)}

local animSaves = rig:FindFirstChild("AnimSaves")
if not animSaves then
\tanimSaves = Instance.new("Model")
\tanimSaves.Name = "AnimSaves"
\tanimSaves.Parent = rig
end

local function makePose(name: string, cf: CFrame, parent: Instance): Pose
\tlocal pose = Instance.new("Pose")
\tpose.Name = name
\tpose.CFrame = cf
\tpose.Weight = 1
\tpose.Parent = parent
\treturn pose
end

local IDENTITY_QUAT = {{0, 0, 0, 1}}

local function quatCF(q: {{ number }}?, px: number?, py: number?, pz: number?): CFrame
\tlocal v = q or IDENTITY_QUAT
\treturn CFrame.new(px or 0, py or 0, pz or 0, v[1], v[2], v[3], v[4])
end

{unpack_fn}

local EMOTE_BUNDLE = {{
{bundle_table}
}}

local importedNames = {{}}
for _, entry in ipairs(EMOTE_BUNDLE) do
\tlocal existing = animSaves:FindFirstChild(entry.name)
\tif existing then
\t\texisting:Destroy()
\tend

\tlocal kfs = Instance.new("KeyframeSequence")
\tkfs.Name = entry.name
\tkfs.Loop = true
\tkfs.Priority = Enum.AnimationPriority.Action

\tfor _, frame in ipairs(entry.frames) do
\t\tlocal keyframe = Instance.new("Keyframe")
\t\tkeyframe.Time = frame.t

\t\tlocal rootPose = makePose("HumanoidRootPart", CFrame.identity, keyframe)
\t\tlocal lowerTorso = makePose(
\t\t\t"LowerTorso",
\t\t\tquatCF(frame.LowerTorso, frame.hipX, frame.hipY, frame.hipZ),
\t\t\trootPose
\t\t)
\t\tlocal upperTorso = makePose("UpperTorso", quatCF(frame.UpperTorso), lowerTorso)
\t\tmakePose("Head", quatCF(frame.Head), upperTorso)

\t\tlocal leftUpperArm = makePose("LeftUpperArm", quatCF(frame.LeftUpperArm), upperTorso)
\t\tlocal leftLowerArm = makePose("LeftLowerArm", quatCF(frame.LeftLowerArm), leftUpperArm)
\t\tmakePose("LeftHand", quatCF(frame.LeftHand), leftLowerArm)

\t\tlocal rightUpperArm = makePose("RightUpperArm", quatCF(frame.RightUpperArm), upperTorso)
\t\tlocal rightLowerArm = makePose("RightLowerArm", quatCF(frame.RightLowerArm), rightUpperArm)
\t\tmakePose("RightHand", quatCF(frame.RightHand), rightLowerArm)

\t\tlocal leftUpperLeg = makePose("LeftUpperLeg", quatCF(frame.LeftUpperLeg), lowerTorso)
\t\tlocal leftLowerLeg = makePose("LeftLowerLeg", quatCF(frame.LeftLowerLeg), leftUpperLeg)
\t\tmakePose("LeftFoot", quatCF(frame.LeftFoot), leftLowerLeg)

\t\tlocal rightUpperLeg = makePose("RightUpperLeg", quatCF(frame.RightUpperLeg), lowerTorso)
\t\tlocal rightLowerLeg = makePose("RightLowerLeg", quatCF(frame.RightLowerLeg), rightUpperLeg)
\t\tmakePose("RightFoot", quatCF(frame.RightFoot), rightLowerLeg)

\t\tkfs:AddKeyframe(keyframe)
\tend

\tkfs.Parent = animSaves
\ttable.insert(importedNames, entry.name)
end
{preview_section}
pcall(function()
\tSelection:Set({{ rig }})
\tChangeHistoryService:SetWaypoint("Import R15 Emote Bundle (" .. tostring(#importedNames) .. ")")
end)

local summary = string.format(
\t"[r15-dance-forge] Imported %d emote(s) into %s.AnimSaves: %s",
\t#importedNames,
\trig:GetFullName(),
\ttable.concat(importedNames, ", ")
)
print(summary)
return summary
"""


def export_emotes_json(
    emotes: dict[str, RetargetedAnimation],
    *,
    rig_name: str = "Rig",
) -> dict[str, object]:
    """Serialize one or more RetargetedAnimations into JSON for the Roblox Studio sync plugin."""
    emote_items: list[dict[str, object]] = []
    for emote_name, anim in emotes.items():
        frames: list[dict[str, object]] = []
        hip_x_arr = anim.hip_offset_x
        hip_z_arr = anim.hip_offset_z
        for idx in range(len(anim.timestamps)):
            entry: dict[str, object] = {
                "t": round(float(anim.timestamps[idx]), 4),
                "hipX": round(float(hip_x_arr[idx]) if hip_x_arr is not None else 0.0, 4),
                "hipY": round(float(anim.hip_bounce_y[idx]), 4),
                "hipZ": round(float(hip_z_arr[idx]) if hip_z_arr is not None else 0.0, 4),
            }
            for joint in R15_JOINT_NAMES:
                entry[joint] = [round(float(v), 4) for v in anim.local_quats[joint][idx]]
            frames.append(entry)

        duration_sec = float(anim.timestamps[-1]) if len(anim.timestamps) > 0 else 0.0
        emote_items.append(
            {
                "name": emote_name,
                "fps": int(round(anim.fps)),
                "duration": round(duration_sec, 3),
                "frames": frames,
            }
        )

    return {
        "rig_name": rig_name,
        "joints": list(R15_JOINT_NAMES),
        "emotes": emote_items,
    }


def generate_rojo_emote_module(
    anim: RetargetedAnimation,
    *,
    emote_name: str = "ForgedDance",
) -> str:
    """Generate a Luau ModuleScript returning emote keyframe data for Rojo live sync."""
    n_frames = len(anim.timestamps)
    duration_sec = float(anim.timestamps[-1]) if n_frames > 0 else 0.0
    frames_block = _format_packed_frames_block(anim, indent="\t")
    unpack_fn = _luau_unpack_frames_func()
    return f"""-- Generated by r15-dance-forge (Rojo Emote Data Module)
-- Syncs live via `rojo serve` into ReplicatedStorage.DanceForgeEmotes.{emote_name}

local RAW_FRAMES = {{
{frames_block}
}}

{unpack_fn}

return {{
\tname = {_luau_quote(emote_name)},
\tfps = {int(round(anim.fps))},
\tduration = {duration_sec:.3f},
\tframes = unpackFrames(RAW_FRAMES),
}}
"""


def write_rojo_emote_module(
    anim: RetargetedAnimation,
    output_path: Path,
    *,
    emote_name: str = "ForgedDance",
) -> Path:
    """Write a Rojo-syncable Luau emote data ModuleScript to disk."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    source = generate_rojo_emote_module(anim, emote_name=emote_name)
    output_path.write_text(source, encoding="utf-8")
    return output_path


def write_luau_script(
    anim: RetargetedAnimation,
    output_path: Path,
    *,
    emote_name: str = "ForgedDance",
    rig_name: str = "Rig",
    include_preview: bool = True,
    auto_spawn_rig: bool = True,
) -> Path:
    """Write a single-emote Luau script to disk."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    source = generate_luau_script(
        anim,
        emote_name=emote_name,
        rig_name=rig_name,
        include_preview=include_preview,
        auto_spawn_rig=auto_spawn_rig,
    )
    output_path.write_text(source, encoding="utf-8")
    return output_path


def write_studio_bundle_luau(
    emotes: dict[str, RetargetedAnimation],
    output_path: Path,
    *,
    rig_name: str = "Rig",
    include_preview: bool = True,
    auto_spawn_rig: bool = True,
) -> Path:
    """Write a multi-emote Luau bundle script to disk."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    source = generate_studio_bundle_luau(
        emotes,
        rig_name=rig_name,
        include_preview=include_preview,
        auto_spawn_rig=auto_spawn_rig,
    )
    output_path.write_text(source, encoding="utf-8")
    return output_path
