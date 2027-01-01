$projectRoot = Split-Path -Parent $PSScriptRoot
$escapedRoot = [regex]::Escape($projectRoot)
$targets = Get-CimInstance Win32_Process | Where-Object {
    $_.Name -match '^python(w)?\.exe$' -and $_.CommandLine -match $escapedRoot
}
if (-not $targets) {
    Write-Host "No running V6.0 process was found."
    exit 0
}
foreach ($target in $targets) {
    Stop-Process -Id $target.ProcessId -Force
    Write-Host "Stopped process $($target.ProcessId)."
}
