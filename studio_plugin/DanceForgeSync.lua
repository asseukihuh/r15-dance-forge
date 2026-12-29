-- DanceForgeSync.lua — Local Roblox Studio Plugin for r15-dance-forge
-- Install via `dance-forge install-plugin` (or copy into %LOCALAPPDATA%\Roblox\Plugins).
-- Connects strictly to localhost (http://127.0.0.1:8765) started by `dance-forge watch` / `run_forge.bat`.

local ChangeHistoryService = game:GetService("ChangeHistoryService")
local HttpService = game:GetService("HttpService")
local Players = game:GetService("Players")
local RunService = game:GetService("RunService")
local Selection = game:GetService("Selection")
local StarterGui = game:GetService("StarterGui")

local BASE_URL = "http://127.0.0.1:8765"

local toolbar = plugin:CreateToolbar("Dance Forge")
local syncButton = toolbar:CreateButton(
	"SyncEmotes",
	"Pull all converted R15 emotes from local dance-forge watcher into Studio",
	"rbxassetid://4458901886",
	"Sync Emotes"
)
local autoButton = toolbar:CreateButton(
	"AutoSync",
	"Automatically import new MP4 emotes as soon as dance-forge finishes converting them",
	"rbxassetid://4458901886",
	"Auto-Sync"
)

local autoEnabled = false
local lastVersion = -1
local isSyncing = false

local function makePose(name, cf, parent)
	local pose = Instance.new("Pose")
	pose.Name = name
	pose.CFrame = cf
	pose.Weight = 1
	pose.Parent = parent
	return pose
end

local IDENTITY_QUAT = {0, 0, 0, 1}

local function quatCF(q, px, py, pz)
	local v = q or IDENTITY_QUAT
	return CFrame.new(px or 0, py or 0, pz or 0, v[1], v[2], v[3], v[4])
end

local function findOrCreateRig(defaultRigName)
	for _, inst in ipairs(Selection:Get()) do
		if inst:IsA("Model") and inst:FindFirstChildOfClass("Humanoid") then
			return inst
		end
	end

	local existing = workspace:FindFirstChild(defaultRigName)
	if existing and existing:IsA("Model") and existing:FindFirstChildOfClass("Humanoid") then
		return existing
	end

	local ok, created = pcall(function()
		local desc = Instance.new("HumanoidDescription")
		local model = Players:CreateHumanoidModelFromDescription(desc, Enum.HumanoidRigType.R15)
		model.Name = defaultRigName
		local hrp = model:FindFirstChild("HumanoidRootPart")
		if hrp and hrp:IsA("BasePart") then
			hrp.Anchored = true
		end
		model:PivotTo(CFrame.new(0, 3.5, 0))
		model.Parent = workspace
		return model
	end)

	if ok and created then
		print("[Dance Forge] Auto-spawned R15 rig at workspace." .. defaultRigName)
		return created
	end

	error("[Dance Forge] No R15 rig found. Insert one via Avatar -> Rig Builder and retry.")
end

local function installPreviewAndHud(rig, defaultEmoteName)
	local oldPreview = rig:FindFirstChild("_EmotePreview")
	if oldPreview then
		oldPreview:Destroy()
	end
	local oldHud = StarterGui:FindFirstChild("_DanceForgePreviewGui")
	if oldHud then
		oldHud:Destroy()
	end

	local previewScript = Instance.new("Script")
	previewScript.Name = "_EmotePreview"
	previewScript.Source = string.format([=[
local RunService = game:GetService("RunService")
if not RunService:IsStudio() then
	return
end

local KeyframeSequenceProvider = game:GetService("KeyframeSequenceProvider")
local rig = script.Parent
local humanoid = rig:WaitForChild("Humanoid")
local animator = humanoid:FindFirstChildOfClass("Animator")
if not animator then
	animator = Instance.new("Animator")
	animator.Parent = humanoid
end

local switchEvent = rig:FindFirstChild("_DanceForgeSwitch")
if not switchEvent then
	switchEvent = Instance.new("RemoteEvent")
	switchEvent.Name = "_DanceForgeSwitch"
	switchEvent.Parent = rig
end

local animSaves = rig:WaitForChild("AnimSaves")
local tracks = {}
local orderedNames = {}

for _, child in ipairs(animSaves:GetChildren()) do
	if child:IsA("KeyframeSequence") then
		local ok, hashId = pcall(function()
			return KeyframeSequenceProvider:RegisterKeyframeSequence(child)
		end)
		if ok and hashId then
			local animation = Instance.new("Animation")
			animation.Name = child.Name
			animation.AnimationId = hashId
			local track = animator:LoadAnimation(animation)
			track.Priority = Enum.AnimationPriority.Action
			track.Looped = true
			tracks[child.Name] = track
			table.insert(orderedNames, child.Name)
		end
	end
end

table.sort(orderedNames)
local defaultName = %q
local currentName = tracks[defaultName] and defaultName or orderedNames[1]
local currentSpeed = 1.0

local function playEmote(targetName, speed)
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
		local active = tracks[currentName]
		if not active.IsPlaying then
			active:Play(0.15)
		end
		active:AdjustSpeed(currentSpeed)
	elseif currentName and tracks[currentName] then
		tracks[currentName]:AdjustSpeed(currentSpeed)
	end
end

if currentName then
	playEmote(currentName, 1.0)
end

switchEvent.OnServerEvent:Connect(function(_player, emoteName, speed)
	playEmote(emoteName, speed)
end)
]=], defaultEmoteName)
	previewScript.Parent = rig

	local hudGui = Instance.new("ScreenGui")
	hudGui.Name = "_DanceForgePreviewGui"
	hudGui.ResetOnSpawn = false
	hudGui.Parent = StarterGui

	local hudScript = Instance.new("LocalScript")
	hudScript.Name = "SwitcherHUD"
	hudScript.Source = string.format([=[
local RunService = game:GetService("RunService")
if not RunService:IsStudio() then
	return
end

local rig = workspace:WaitForChild(%q, 10)
if not rig then
	return
end
local animSaves = rig:WaitForChild("AnimSaves", 10)
local switchEvent = rig:WaitForChild("_DanceForgeSwitch", 10)
if not animSaves or not switchEvent then
	return
end

local names = {}
for _, child in ipairs(animSaves:GetChildren()) do
	if child:IsA("KeyframeSequence") then
		table.insert(names, child.Name)
	end
end
table.sort(names)
if #names == 0 then
	return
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
local emoteButtons = {}
local speedButtons = {}

local function refreshStyles()
	for name, btn in pairs(emoteButtons) do
		btn.BackgroundColor3 = (name == activeName)
			and Color3.fromRGB(0, 168, 255)
			or Color3.fromRGB(45, 49, 60)
	end
	for spd, btn in pairs(speedButtons) do
		btn.BackgroundColor3 = (math.abs(spd - activeSpeed) < 0.01)
			and Color3.fromRGB(46, 204, 113)
			or Color3.fromRGB(45, 49, 60)
	end
end

local function makeButton(label, order)
	local btn = Instance.new("TextButton")
	btn.LayoutOrder = order
	btn.AutomaticSize = Enum.AutomaticSize.X
	btn.Size = UDim2.new(0, 0, 0, 30)
	btn.Text = "  " .. label .. "  "
	btn.Font = Enum.Font.GothamBold
	btn.TextSize = 13
	btn.TextColor3 = Color3.fromRGB(245, 248, 255)
	btn.BorderSizePixel = 0
	local c = Instance.new("UICorner")
	c.CornerRadius = UDim.new(0, 6)
	c.Parent = btn
	btn.Parent = bar
	return btn
end

for i, emoteName in ipairs(names) do
	local btn = makeButton(emoteName, i)
	emoteButtons[emoteName] = btn
	btn.MouseButton1Click:Connect(function()
		activeName = emoteName
		switchEvent:FireServer(activeName, activeSpeed)
		refreshStyles()
	end)
end

for j, spd in ipairs({0.5, 1.0, 1.25}) do
	local btn = makeButton(string.format("%%.3gx", spd), 100 + j)
	speedButtons[spd] = btn
	btn.MouseButton1Click:Connect(function()
		activeSpeed = spd
		switchEvent:FireServer(activeName, activeSpeed)
		refreshStyles()
	end)
end

refreshStyles()
]=], rig.Name, defaultEmoteName)
	hudScript.Parent = hudGui
end

local function syncEmotes(quiet)
	if isSyncing or RunService:IsRunning() then
		return
	end
	isSyncing = true

	local ok, err = pcall(function()
		local body = HttpService:GetAsync(BASE_URL .. "/emotes.json", true)
		local payload = HttpService:JSONDecode(body)
		local emotes = payload.emotes or {}
		if #emotes == 0 then
			if not quiet then
				warn("[Dance Forge] No converted emotes yet. Drop .mp4 file(s) into input/.")
			end
			return
		end

		local rig = findOrCreateRig(payload.rig_name or "Rig")
		local animSaves = rig:FindFirstChild("AnimSaves")
		if not animSaves then
			animSaves = Instance.new("Model")
			animSaves.Name = "AnimSaves"
			animSaves.Parent = rig
		end

		local imported = {}
		for _, entry in ipairs(emotes) do
			local old = animSaves:FindFirstChild(entry.name)
			if old then
				old:Destroy()
			end

			local kfs = Instance.new("KeyframeSequence")
			kfs.Name = entry.name
			kfs.Loop = true
			kfs.Priority = Enum.AnimationPriority.Action

			for _, frame in ipairs(entry.frames) do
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

			kfs.Parent = animSaves
			table.insert(imported, entry.name)
		end

		installPreviewAndHud(rig, imported[1])
		Selection:Set({ rig })
		pcall(function()
			ChangeHistoryService:SetWaypoint("Dance Forge Sync (" .. tostring(#imported) .. ")")
		end)

		print(string.format(
			"[Dance Forge] Synced %d emote(s) onto workspace.%s (%s). Press Play (F5) to verify!",
			#imported,
			rig.Name,
			table.concat(imported, ", ")
		))
	end)

	if not ok and not quiet then
		warn(
			"[Dance Forge] Could not reach " .. BASE_URL
			.. ". Start `run_forge.bat` or `dance-forge watch` first. Details: " .. tostring(err)
		)
	end
	isSyncing = false
end

syncButton.Click:Connect(function()
	syncEmotes(false)
end)

autoButton.Click:Connect(function()
	autoEnabled = not autoEnabled
	autoButton:SetActive(autoEnabled)
	if autoEnabled then
		print("[Dance Forge] Auto-Sync enabled (watching " .. BASE_URL .. ").")
		syncEmotes(true)
	else
		print("[Dance Forge] Auto-Sync paused.")
	end
end)

task.spawn(function()
	while true do
		task.wait(2)
		if autoEnabled and not RunService:IsRunning() and not isSyncing then
			local ok, body = pcall(function()
				return HttpService:GetAsync(BASE_URL .. "/status.json", true)
			end)
			if ok and body then
				local okDec, status = pcall(function()
					return HttpService:JSONDecode(body)
				end)
				if okDec and status and status.version and status.version > lastVersion then
					lastVersion = status.version
					if status.count and status.count > 0 then
						syncEmotes(true)
					end
				end
			end
		end
	end
end)
