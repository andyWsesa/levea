$ErrorActionPreference = 'Stop'
$projectRoot = Split-Path -Parent $PSScriptRoot
$python = Join-Path $projectRoot '.venv\Scripts\python.exe'
$app = Join-Path $projectRoot 'app.py'

if (-not (Test-Path -LiteralPath $python)) {
    throw 'Python environment is missing. Run 1_INSTALL_FIRST.cmd first.'
}

$login = Read-Host 'Shared login name (press Enter for lab-group)'
if ([string]::IsNullOrWhiteSpace($login)) { $login = 'lab-group' }
$securePassword = Read-Host 'Set a shared password for lab members (12+ characters)' -AsSecureString
$bstr = [IntPtr]::Zero
$password = $null
$exitCode = 1
try {
    $bstr = [Runtime.InteropServices.Marshal]::SecureStringToBSTR($securePassword)
    $password = [Runtime.InteropServices.Marshal]::PtrToStringBSTR($bstr)
    if ($password.Length -lt 12) {
        throw 'Password must contain at least 12 characters.'
    }

    $env:CHEM_SENSOR_SHARED = '1'
    $env:CHEM_SENSOR_AUTH_USER = $login
    $env:CHEM_SENSOR_AUTH_PASSWORD = $password
    $env:CHEM_SENSOR_PORT = '7860'
    $env:PYTHONPATH = Join-Path $projectRoot 'src'

    Write-Host ''
    Write-Host 'Lab sharing server is starting.' -ForegroundColor Cyan
    Write-Host 'On this computer, open: http://127.0.0.1:7860' -ForegroundColor Cyan
    Write-Host 'On another device on the same local network, open one of these addresses:' -ForegroundColor Cyan
    $configs = Get-NetIPConfiguration -ErrorAction SilentlyContinue | Where-Object {
        $_.IPv4DefaultGateway -and $_.InterfaceAlias -notmatch 'Mihomo|Loopback|Bluetooth|TAP|TUN'
    }
    $urls = @()
    foreach ($config in $configs) {
        foreach ($address in $config.IPv4Address) {
            if ($address.IPAddress -and $address.IPAddress -notlike '127.*' -and $address.IPAddress -notlike '169.254.*') {
                $url = "http://$($address.IPAddress):7860"
                if ($url -notin $urls) { $urls += $url; Write-Host "  $url  ($($config.InterfaceAlias))" }
            }
        }
    }
    if ($urls.Count -eq 0) { Write-Warning 'No LAN IPv4 address was detected. Check the network connection.' }

    foreach ($config in $configs) {
        $profile = Get-NetConnectionProfile -InterfaceAlias $config.InterfaceAlias -ErrorAction SilentlyContinue
        if ($profile.NetworkCategory -eq 'Public') {
            Write-Warning "The $($config.InterfaceAlias) network is marked Public. Windows Firewall may block inbound access. Do not disable the firewall; ask IT to allow TCP 7860 only from the lab subnet."
        }
    }
    Write-Host 'Ignore the Gradio line "Running on local URL: http://0.0.0.0:7860"; 0.0.0.0 is not a browser address.' -ForegroundColor Yellow
    Write-Host 'Keep this window open while the service is in use. Press Ctrl+C to stop it.' -ForegroundColor Yellow
    Write-Host 'The login and password apply to all lab members; use this only on a trusted lab network.' -ForegroundColor Yellow
    Write-Host ''

    & $python $app
    $exitCode = $LASTEXITCODE
}
finally {
    Remove-Item Env:\CHEM_SENSOR_SHARED -ErrorAction SilentlyContinue
    Remove-Item Env:\CHEM_SENSOR_AUTH_USER -ErrorAction SilentlyContinue
    Remove-Item Env:\CHEM_SENSOR_AUTH_PASSWORD -ErrorAction SilentlyContinue
    Remove-Item Env:\CHEM_SENSOR_PORT -ErrorAction SilentlyContinue
    if ($bstr -ne [IntPtr]::Zero) { [Runtime.InteropServices.Marshal]::ZeroFreeBSTR($bstr) }
    $password = $null
    $securePassword = $null
}
exit $exitCode
