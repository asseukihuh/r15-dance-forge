-- DanceForgeStageGui / StageHUD: Studio showcase Emote Switcher, Speed & Camera HUD.

local RunService = game:GetService("RunService")
if not RunService:IsStudio() then
	return
end

local function findTargetRig(): Model?
	local direct = workspace:WaitForChild("Rig", 5)
	if direct and direct:IsA("Model") and direct:FindFirstChildOfClass("Humanoid") then
		return direct
	end
	for _, child in ipairs(workspace:GetChildren()) do
		if child:IsA("Model") and child:FindFirstChild("_DanceForgeSwitch") then
			return child
		end
	end
	return nil
end

local rig = findTargetRig()
if not rig then
	return
end

local animSaves = rig:WaitForChild("AnimSaves", 10)
local switchEvent = rig:WaitForChild("_DanceForgeSwitch", 10) :: RemoteEvent?
if not animSaves or not switchEvent then
	return
end

local names: { string } = {}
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
bar.Name = "DanceForgeBar"
bar.AnchorPoint = Vector2.new(0.5, 1)
bar.Position = UDim2.new(0.5, 0, 1, -18)
bar.AutomaticSize = Enum.AutomaticSize.XY
bar.BackgroundColor3 = Color3.fromRGB(18, 20, 26)
bar.BackgroundTransparency = 0.1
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

local attrEmote = rig:GetAttribute("ActiveEmote")
local activeName: string = (typeof(attrEmote) == "string" and attrEmote) or names[1]
local activeSpeed = 1.0
local stageCameraLocked = true

local emoteButtons: { [string]: TextButton } = {}
local speedButtons: { [number]: TextButton } = {}
local camButton: TextButton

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
	if camButton then
		camButton.Text = stageCameraLocked and "  Cam: Stage  " or "  Cam: Free  "
		camButton.BackgroundColor3 = stageCameraLocked
			and Color3.fromRGB(142, 68, 173)
			or Color3.fromRGB(45, 49, 60)
	end
end

local function makeButton(label: string, order: number): TextButton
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

for j, spd in ipairs({ 0.5, 1.0, 1.25 }) do
	local btn = makeButton(string.format("%.3gx", spd), 100 + j)
	speedButtons[spd] = btn
	btn.MouseButton1Click:Connect(function()
		activeSpeed = spd
		switchEvent:FireServer(activeName, activeSpeed)
		refreshStyles()
	end)
end

camButton = makeButton("Cam: Stage", 200)
camButton.MouseButton1Click:Connect(function()
	stageCameraLocked = not stageCameraLocked
	local camera = workspace.CurrentCamera
	if camera then
		camera.CameraType = stageCameraLocked
			and Enum.CameraType.Scriptable
			or Enum.CameraType.Custom
	end
	refreshStyles()
end)

refreshStyles()

-- Frame the R15 dancer cleanly center-screen when Play starts
task.delay(0.15, function()
	local camera = workspace.CurrentCamera
	if camera and stageCameraLocked then
		camera.CameraType = Enum.CameraType.Scriptable
	end
end)

RunService.RenderStepped:Connect(function()
	if not stageCameraLocked then
		return
	end
	local camera = workspace.CurrentCamera
	local hrp = rig:FindFirstChild("HumanoidRootPart")
	if not camera or not hrp or not hrp:IsA("BasePart") then
		return
	end
	if camera.CameraType ~= Enum.CameraType.Scriptable then
		camera.CameraType = Enum.CameraType.Scriptable
	end
	local rigCF = hrp.CFrame
	local lookTarget = rigCF.Position + Vector3.new(0, 0.25, 0)
	local camPos = rigCF.Position + rigCF.LookVector * 10.5 + Vector3.new(0, 1.0, 0)
	camera.CFrame = CFrame.lookAt(camPos, lookTarget)
end)
