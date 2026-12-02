param(
    [string]$Share = 'C:\vbss-test',
    [string]$Work = (Join-Path $env:USERPROFILE 'vbs'),
    [switch]$SkipDatabases
)
$ErrorActionPreference = 'Stop'
$result = Join-Path $Share 'result'
try {
    Write-Host 'Copying VBSS...'
    if (Test-Path -LiteralPath $Work) { throw "Work directory already exists: $Work" }
    if (Test-Path -LiteralPath "$Share\startup\decoder.zip") {
        $unpacked = Join-Path $env:TEMP ('vbss-release-' + [guid]::NewGuid())
        Expand-Archive -LiteralPath "$Share\startup\decoder.zip" -DestinationPath $unpacked
        $folders = @(Get-ChildItem -LiteralPath $unpacked -Directory)
        if ($folders.Count -ne 1 -or -not (Test-Path -LiteralPath (Join-Path $folders[0].FullName 'vbss.exe') -PathType Leaf)) {
            throw 'The decoder release ZIP must contain one app directory with vbss.exe.'
        }
        Move-Item -LiteralPath $folders[0].FullName -Destination $Work
        Remove-Item -LiteralPath $unpacked
    } else {
        Copy-Item -LiteralPath "$Share\dist\vbs" -Destination $Work -Recurse
    }
    # A developer build may already contain caches. Only test the installed ZIP.
    if (Test-Path -LiteralPath "$Work\_internal\databases") {
        Remove-Item -LiteralPath "$Work\_internal\databases" -Recurse -Force
    }
    $idArgs = @()
    if (-not $SkipDatabases) {
        Write-Host 'Installing the identification database...'
        Expand-Archive -LiteralPath "$Share\startup\databases.zip" -DestinationPath $Work -Force
        if (-not (Test-Path -LiteralPath "$Work\_internal\databases\tosec.cache" -PathType Leaf)) {
            throw 'Database package did not install the TOSEC cache next to the decoder.'
        }
        $idArgs = @('--id')
    }
    $stem = 'noisy-rabbit-winuae-A1200'
    Copy-Item -LiteralPath "$Share\fixtures\$stem.avi" -Destination $Work
    Set-Location -LiteralPath $Work
    Write-Host "Working directory: $Work"
    Write-Host "Decoding $stem.avi $idArgs (fixture share: $Share\fixtures)..."
    & .\vbss.exe ".\$stem.avi" @idArgs --max-backups 1 --no-repair
    $code = $LASTEXITCODE
    # The decoder can append quality/timing tags to the per-input directory.
    $outputs = @(Get-ChildItem -LiteralPath $Work -Directory | Where-Object { $_.Name.StartsWith($stem) })
    if ($outputs.Count -ne 1) { throw "Decoder exit $code; expected one output directory, found $($outputs.Count)." }
    $logs = @(Get-ChildItem -LiteralPath (Join-Path $outputs[0].FullName 'logs') -File -Filter '001 - *.log')
    if ($logs.Count -ne 1) { throw "Decoder exit $code; expected one backup log, found $($logs.Count)." }
    Copy-Item -LiteralPath $logs[0].FullName -Destination "$result\decoder.log"
    if ($code -ne 0) { throw "Decoder exited with code $code" }
    $log = Get-Content -LiteralPath "$result\decoder.log" -Raw
    $name = 'Noisy Rabbit (2025-04-12)(Smith, Robert)(GW)[AMOS]'
    foreach ($marker in @('using Cython MFM decoder', 'MFM Sectors CRC: 1760 (100%) correct', 'Disk Sectors: 1760 (100%) correct')) {
        if (-not $log.Contains($marker)) { throw "Missing decoder evidence: $marker" }
    }
    if (-not $SkipDatabases -and $log -notmatch ('(?m)^\s*TOSEC ID:\s*' + [regex]::Escape($name) + '\s*$')) { throw "Expected TOSEC ID: $name" }
    $adfs = @(Get-ChildItem -LiteralPath $outputs[0].FullName -File -Filter '*.adf')
    if ($adfs.Count -ne 1) { throw "Expected exactly one ADF; found $($adfs.Count)." }
    $md5 = (Get-FileHash -LiteralPath $adfs[0].FullName -Algorithm MD5).Hash
    if ($md5 -ne 'f4a1c50cc1475c13b8600ef9dfdc2bea') { throw "Unexpected ADF MD5: $md5" }
    $identification = if ($SkipDatabases) { 'databases skipped' } else { "TOSEC ID: $name" }
    $status = "PASS: Cython MFM; 1760 correct sectors; ADF MD5 $md5; $identification"
} catch {
    $status = "FAIL: $($_.Exception.Message)"
}
Set-Content -LiteralPath "$result\status.tmp" -Value $status -Encoding UTF8
Move-Item -LiteralPath "$result\status.tmp" -Destination "$result\status.txt"
if ($status.StartsWith('PASS:')) {
    Write-Host $status -ForegroundColor Green
} else {
    Write-Host $status -ForegroundColor Red
}
if (-not (Test-Path -LiteralPath "$Share\startup\close-when-done")) {
    Write-Host 'Press any key to close Windows Sandbox'
    & "$env:SystemRoot\System32\cmd.exe" /c 'pause >nul'
    New-Item -ItemType File -Path "$result\close-requested" | Out-Null
}
