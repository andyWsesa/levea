$projectRoot = Split-Path -Parent $PSScriptRoot
$startScript = Join-Path $projectRoot "3_START_WITH_CONSOLE.cmd"
$desktop = [Environment]::GetFolderPath("Desktop")
$shortcutPath = Join-Path $desktop "AI Chemical Sensor Platform V6.0.lnk"
$shell = New-Object -ComObject WScript.Shell
$shortcut = $shell.CreateShortcut($shortcutPath)
$shortcut.TargetPath = $startScript
$shortcut.WorkingDirectory = $projectRoot
$shortcut.Description = "AI Chemical Sensor Platform V6.0"
$shortcut.Save()
Write-Host "Created desktop shortcut: $shortcutPath"
