[CmdletBinding()]
param(
    [string]$DistDir = (Join-Path (Split-Path -Parent $PSScriptRoot) 'dist'),
    [string]$DatabaseZip,
    [string]$DecoderZip,
    [switch]$CloseWhenDone,
    [ValidateRange(1, 120)][int]$TimeoutMinutes = 10,
    [switch]$SkipDatabases
)
$ErrorActionPreference = 'Stop'
$dist = (Resolve-Path -LiteralPath $DistDir).Path
$fixtures = Join-Path $PSScriptRoot 'fixtures'
$decoderInput = if ($DecoderZip) { $DecoderZip } else { "$dist\vbs\vbss.exe" }
$requiredFiles = @($decoderInput, "$fixtures\noisy-rabbit-winuae-A1200.avi")
if (-not $SkipDatabases) {
    if (-not $DatabaseZip) { $DatabaseZip = Join-Path $dist 'release\databases.zip' }
    $requiredFiles += $DatabaseZip
}
foreach ($file in $requiredFiles) {
    if (-not (Test-Path -LiteralPath $file -PathType Leaf)) { throw "Missing input: $file" }
}
$launcher = (Get-Command WindowsSandbox.exe -CommandType Application).Source
if (Get-Process -Name WindowsSandbox, WindowsSandboxClient -ErrorAction SilentlyContinue) {
    throw 'Windows Sandbox is already open. Close it before starting this test.'
}
$run = New-Item -ItemType Directory -Path (Join-Path $env:TEMP ("vbss-sandbox-" + [guid]::NewGuid()))
$startup = New-Item -ItemType Directory -Path "$run\startup"
$result = New-Item -ItemType Directory -Path "$run\result"
Copy-Item -LiteralPath "$PSScriptRoot\sandbox-decode.ps1" -Destination $startup
$guestArgs = ''
if ($SkipDatabases) {
    $guestArgs = ' -SkipDatabases'
} else {
    Copy-Item -LiteralPath $DatabaseZip -Destination "$startup\databases.zip"
}
if ($DecoderZip) { Copy-Item -LiteralPath $DecoderZip -Destination "$startup\decoder.zip" }
if ($CloseWhenDone) { New-Item -ItemType File -Path "$startup\close-when-done" | Out-Null }

function New-Mapping($source, $target, $readOnly) {
    $escaped = [Security.SecurityElement]::Escape([string]$source)
    "<MappedFolder><HostFolder>$escaped</HostFolder><SandboxFolder>C:\vbss-test\$target</SandboxFolder><ReadOnly>$readOnly</ReadOnly></MappedFolder>"
}
$config = @"
<Configuration>
  <Networking>Disable</Networking>
  <MappedFolders>
    $(New-Mapping $dist dist true)
    $(New-Mapping $fixtures fixtures true)
    $(New-Mapping $startup startup true)
    $(New-Mapping $result result false)
  </MappedFolders>
  <LogonCommand><Command>cmd.exe /c start "VBSS smoke test" /d "%USERPROFILE%" powershell.exe -NoExit -NoProfile -ExecutionPolicy Bypass -File C:\vbss-test\startup\sandbox-decode.ps1$guestArgs</Command></LogonCommand>
</Configuration>
"@
$wsb = "$run\test.wsb"
Set-Content -LiteralPath $wsb -Value $config -Encoding UTF8
Write-Host "Sandbox test results: $result"
Start-Process -FilePath $launcher -ArgumentList "`"$wsb`""
$deadline = (Get-Date).AddMinutes($TimeoutMinutes)
while (-not (Test-Path -LiteralPath "$result\status.txt")) {
    if ((Get-Date) -ge $deadline) { throw "Timed out waiting for Windows Sandbox. Inspect $result and the sandbox window." }
    Start-Sleep -Seconds 1
}
$status = (Get-Content -LiteralPath "$result\status.txt" -Raw).Trim()
Write-Host $status

$clients = @(Get-Process -Name WindowsSandboxClient, WindowsSandbox -ErrorAction SilentlyContinue |
    Where-Object { $_.MainWindowHandle -ne [IntPtr]::Zero })
if ($clients.Count -eq 1) {
    $client = $clients[0]
    $closeDeadline = (Get-Date).AddMinutes($TimeoutMinutes)
    while (-not $CloseWhenDone -and -not $client.HasExited -and
           -not (Test-Path -LiteralPath "$result\close-requested") -and (Get-Date) -lt $closeDeadline) {
        Start-Sleep -Seconds 1
    }
    if (-not $client.HasExited) {
        if (-not ($CloseWhenDone -or (Test-Path -LiteralPath "$result\close-requested")) -or -not $client.CloseMainWindow()) {
            Write-Warning 'Close the Sandbox window manually.'
        }
    }
} else {
    Write-Warning 'Could not identify a single Sandbox window. Close it manually if still open.'
}
if (-not $status.StartsWith('PASS:')) { throw $status }
