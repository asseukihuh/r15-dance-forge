-- DanceForgeStageServer: Studio showcase stage bootstrapper for r15-dance-forge.
-- Runs in Studio Play mode: ensures the R15 dancer & stage exist, loads all Rojo-synced
-- emote modules from ReplicatedStorage.DanceForgeEmotes alongside any AnimSaves sequences,
-- and drives playback + live switching via rig._DanceForgeSwitch.

local KeyframeSequenceProvider = game:GetService("KeyframeSequenceProvider")
local Players = game:GetService("Players")
local ReplicatedStorage = game:GetService("ReplicatedStorage")
local RunService = game:GetService("RunService")

if not RunService:IsStudio() then
	return
end

local function makePose(name: string, cf: CFrame, parent: Instance): Pose
	local pose = Instance.new("Pose")
	pose.Name = name
	pose.CFrame = cf
	pose.Weight = 1
	pose.Parent = parent
	return pose
end

local IDENTITY_QUAT = { 0, 0, 0, 1 }

local function quatCF(q: { number }?, px: number?, py: number?, pz: number?): CFrame
	local v = q or IDENTITY_QUAT
	return CFrame.new(px or 0, py or 0, pz or 0, v[1], v[2], v[3], v[4])
end

local function buildKeyframeSequence(emoteData: { [string]: any }): KeyframeSequence
	local kfs = Instance.new("KeyframeSequence")
	kfs.Name = emoteData.name or "ForgedDance"
	kfs.Loop = true
	kfs.Priority = Enum.AnimationPriority.Action
	kfs:SetAttribute("Source", "Rojo")

	for _, frame in ipairs(emoteData.frames or {}) do
		local kf = Instance.new("Keyframe")
		kf.Time = frame.t

		local root = makePose("HumanoidRootPart", CFrame.identity, kf)
		local lt = makePose(
			"LowerTorso",
			quatCF(frame.LowerTorso, frame.hipX, frame.hipY, frame.hipZ),
			root
		)
		local ut = makePose("UpperTorso", quatCF(frame.UpperTorso), lt)
		makePose("Head", quatCF(frame.Head), ut)

		local lua = makePose("LeftUpperArm", quatCF(frame.LeftUpperArm), ut)
		local lla = makePose("LeftLowerArm", quatCF(frame.LeftLowerArm), lua)
		makePose("LeftHand", quatCF(frame.LeftHand), lla)

		local rua = makePose("RightUpperArm", quatCF(frame.RightUpperArm), ut)
		local rla = makePose("RightLowerArm", quatCF(frame.RightLowerArm), rua)
		makePose("RightHand", quatCF(frame.RightHand), rla)

		local lul = makePose("LeftUpperLeg", quatCF(frame.LeftUpperLeg), lt)
		local lll = makePose("LeftLowerLeg", quatCF(frame.LeftLowerLeg), lul)
		makePose("LeftFoot", quatCF(frame.LeftFoot), lll)

		local rul = makePose("RightUpperLeg", quatCF(frame.RightUpperLeg), lt)
		local rll = makePose("RightLowerLeg", quatCF(frame.RightLowerLeg), rul)
		makePose("RightFoot", quatCF(frame.RightFoot), rll)

		kfs:AddKeyframe(kf)
	end

	return kfs
end

local function ensureStage()
	if workspace:FindFirstChild("DanceStage") then
		return
	end

	local stage = Instance.new("Folder")
	stage.Name = "DanceStage"

	local floor = Instance.new("Part")
	floor.Name = "StageFloor"
	floor.Anchored = true
	floor.Size = Vector3.new(48, 1, 48)
	floor.Position = Vector3.new(0, -0.5, 0)
	floor.Color = Color3.fromRGB(200, 206, 216)
	floor.Material = Enum.Material.SmoothPlastic
	floor.TopSurface = Enum.SurfaceType.Smooth
	floor.Parent = stage

	local pad = Instance.new("Part")
	pad.Name = "StageCenterPad"
	pad.Shape = Enum.PartType.Cylinder
	pad.Anchored = true
	pad.Size = Vector3.new(0.16, 7.5, 7.5)
	pad.CFrame = CFrame.new(0, 0.08, 0) * CFrame.Angles(0, 0, math.rad(90))
	pad.Color = Color3.fromRGB(0, 170, 255)
	pad.Material = Enum.Material.Neon
	pad.Transparency = 0.25
	pad.Parent = stage

	local backdrop = Instance.new("Part")
	backdrop.Name = "StageBackdrop"
	backdrop.Anchored = true
	backdrop.Size = Vector3.new(48, 22, 1)
	backdrop.Position = Vector3.new(0, 10.5, -14)
	backdrop.Color = Color3.fromRGB(52, 62, 82)
	backdrop.Material = Enum.Material.SmoothPlastic
	backdrop.Parent = stage

	local spawnLoc = Instance.new("SpawnLocation")
	spawnLoc.Name = "StageSpawn"
	spawnLoc.Anchored = true
	spawnLoc.CanCollide = true
	spawnLoc.Size = Vector3.new(6, 0.5, 6)
	spawnLoc.Position = Vector3.new(0, 0.25, 18)
	spawnLoc.Transparency = 0.75
	spawnLoc.Duration = 0
	spawnLoc.Parent = stage

	stage.Parent = workspace
end

local function isR15(inst: Instance?): boolean
	if not inst or not inst:IsA("Model") then
		return false
	end
	local hum = inst:FindFirstChildOfClass("Humanoid")
	return hum ~= nil and hum.RigType == Enum.HumanoidRigType.R15
end

local function findOrSpawnRig(): Model
	local rig = workspace:FindFirstChild("Rig")
	if isR15(rig) then
		return rig :: Model
	end

	for _, child in ipairs(workspace:GetChildren()) do
		if isR15(child) then
			return child :: Model
		end
	end

	local desc = Instance.new("HumanoidDescription")
	local model = Players:CreateHumanoidModelFromDescription(desc, Enum.HumanoidRigType.R15)
	model.Name = "Rig"
	local hrp = model:FindFirstChild("HumanoidRootPart")
	if hrp and hrp:IsA("BasePart") then
		hrp.Anchored = true
	end
	model.Parent = workspace

	local bboxCF, bboxSize = model:GetBoundingBox()
	local bottomY = bboxCF.Position.Y - bboxSize.Y * 0.5
	local pivotY = model:GetPivot().Position.Y + (0.16 - bottomY)
	model:PivotTo(CFrame.new(0, pivotY, 0) * CFrame.Angles(0, math.pi, 0))
	return model
end

ensureStage()
local rig = findOrSpawnRig()

local humanoid = rig:WaitForChild("Humanoid") :: Humanoid
local animator = humanoid:FindFirstChildOfClass("Animator")
if not animator then
	animator = Instance.new("Animator")
	animator.Parent = humanoid
end

local animSaves = rig:FindFirstChild("AnimSaves")
if not animSaves then
	animSaves = Instance.new("Model")
	animSaves.Name = "AnimSaves"
	animSaves.Parent = rig
end

-- Sync any Rojo emote modules from ReplicatedStorage.DanceForgeEmotes into AnimSaves
local emotesFolder = ReplicatedStorage:FindFirstChild("DanceForgeEmotes")
if emotesFolder then
	for _, mod in ipairs(emotesFolder:GetChildren()) do
		if mod:IsA("ModuleScript") then
			local ok, emoteData = pcall(require, mod)
			if ok and type(emoteData) == "table" and emoteData.frames then
				local targetName = emoteData.name or mod.Name
				local existing = animSaves:FindFirstChild(targetName)
				if not existing or existing:GetAttribute("Source") == "Rojo" then
					if existing then
						existing:Destroy()
					end
					local kfs = buildKeyframeSequence(emoteData)
					kfs.Name = targetName
					kfs.Parent = animSaves
				end
			end
		end
	end
end

local switchEvent = rig:FindFirstChild("_DanceForgeSwitch") :: RemoteEvent?
if not switchEvent then
	switchEvent = Instance.new("RemoteEvent")
	switchEvent.Name = "_DanceForgeSwitch"
	switchEvent.Parent = rig
end

local tracks: { [string]: AnimationTrack } = {}
local orderedNames: { string } = {}

for _, child in ipairs(animSaves:GetChildren()) do
	if child:IsA("KeyframeSequence") then
		local ok, hashId = pcall(function()
			return KeyframeSequenceProvider:RegisterKeyframeSequence(child)
		end)
		if ok and hashId then
			local animation = Instance.new("Animation")
			animation.Name = child.Name
			animation.AnimationId = hashId
			local track = (animator :: Animator):LoadAnimation(animation)
			track.Priority = Enum.AnimationPriority.Action
			track.Looped = true
			tracks[child.Name] = track
			table.insert(orderedNames, child.Name)
		end
	end
end

table.sort(orderedNames)

-- Prefer user-converted emotes over the built-in DemoWave sample when available
local initialName: string? = nil
for _, name in ipairs(orderedNames) do
	if name ~= "DemoWave" then
		initialName = name
		break
	end
end
if not initialName then
	initialName = orderedNames[1]
end

local currentName: string? = initialName
local currentSpeed = 1.0

local function playEmote(targetName: string?, speed: number?)
	if speed and typeof(speed) == "number" then
		currentSpeed = math.clamp(speed, 0.25, 2.5)
	end
	if targetName and tracks[targetName] then
		for name, tr in pairs(tracks) do
			if name ~= targetName and tr.IsPlaying then
				tr:Stop(0.15)
			end
		end
		currentName = targetName
		local active = tracks[targetName]
		if not active.IsPlaying then
			active:Play(0.15)
		end
		active:AdjustSpeed(currentSpeed)
		rig:SetAttribute("ActiveEmote", targetName)
		rig:SetAttribute("ActiveSpeed", currentSpeed)
	elseif currentName and tracks[currentName] then
		tracks[currentName]:AdjustSpeed(currentSpeed)
		rig:SetAttribute("ActiveSpeed", currentSpeed)
	end
end

if currentName then
	playEmote(currentName, 1.0)
	print(string.format(
		"[DanceForgeStage] Playing '%s' (%d emote(s) loaded on %s)",
		currentName,
		#orderedNames,
		rig:GetFullName()
	))
end

(switchEvent :: RemoteEvent).OnServerEvent:Connect(function(_player, emoteName, speed)
	playEmote(emoteName, speed)
end)
