$ErrorActionPreference = 'Stop'
$ruleName = 'ChemSensorV6-Lab-LAN-7860'

$existing = Get-NetFirewallRule -Name $ruleName -ErrorAction SilentlyContinue
if ($existing) { Remove-NetFirewallRule -Name $ruleName }

New-NetFirewallRule -Name $ruleName -DisplayName 'AI Chemical Sensor V6 - Same local network only (TCP 7860)' -Description 'Allows the authenticated lab server on any connected network profile, restricted to devices in the local subnet.' -Direction Inbound -Action Allow -Enabled True -Profile Any -Protocol TCP -LocalPort 7860 -RemoteAddress LocalSubnet -EdgeTraversalPolicy Block | Out-Null

Write-Host 'Firewall rule is active: TCP 7860, devices in the local subnet only.' -ForegroundColor Green
Write-Host 'The rule works after changing networks. Avoid public or guest Wi-Fi, where unknown nearby devices may share the subnet.' -ForegroundColor Yellow
Write-Host 'On this computer: http://127.0.0.1:7860' -ForegroundColor Cyan
Write-Host 'For other devices: use the current WLAN address shown by 6_START_FOR_LAB.cmd.' -ForegroundColor Cyan
Read-Host 'Press Enter to close this window'
