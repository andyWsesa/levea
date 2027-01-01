$ErrorActionPreference = 'Stop'
$ruleName = 'ChemSensorV6-Lab-LAN-7860'
$existing = Get-NetFirewallRule -Name $ruleName -ErrorAction SilentlyContinue
if ($existing) {
    Remove-NetFirewallRule -Name $ruleName
    Write-Host 'Lab access firewall rule removed.' -ForegroundColor Green
} else {
    Write-Host 'No lab access firewall rule was found.'
}
Read-Host 'Press Enter to close this window'
