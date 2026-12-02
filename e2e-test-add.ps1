param(
    [Parameter(Mandatory = $true, Position = 0)]
    [string[]]$Pattern,

    [string[]]$DecoderArgs = @("--restore-count", "1", "--no-repair"),

    [int]$TimeoutSeconds = 120
)

$ErrorActionPreference = "Stop"

$repoRoot = $PSScriptRoot
$fixturesDir = Join-Path $repoRoot "e2e-tests\fixtures"
$pythonExe = Join-Path $repoRoot ".venv\Scripts\python.exe"
$decoderScript = Join-Path $repoRoot "vbss.py"
$videoSuffixes = @(".avi", ".mkv", ".mp4", ".mpeg", ".mpg", ".mov", ".wmv")

function ConvertTo-ProcessArgument {
    param([string]$Value)

    if ($Value -notmatch '[\s"]') {
        return $Value
    }

    $result = '"'
    $backslashes = 0
    foreach ($character in $Value.ToCharArray()) {
        if ($character -eq '\') {
            $backslashes++
            continue
        }
        if ($character -eq '"') {
            $result += ('\' * (($backslashes * 2) + 1))
            $result += '"'
            $backslashes = 0
            continue
        }
        if ($backslashes -gt 0) {
            $result += ('\' * $backslashes)
            $backslashes = 0
        }
        $result += $character
    }
    if ($backslashes -gt 0) {
        $result += ('\' * ($backslashes * 2))
    }
    $result += '"'
    return $result
}

function Resolve-VideoPatterns {
    param([string[]]$InputPatterns)

    $resolved = New-Object System.Collections.Generic.List[System.IO.FileInfo]
    foreach ($inputPattern in $InputPatterns) {
        $searchPattern = $inputPattern
        if (-not [System.IO.Path]::IsPathRooted($searchPattern) -and -not (Split-Path $searchPattern -Parent)) {
            $searchPattern = Join-Path $fixturesDir $searchPattern
        }

        $matches = @(Get-ChildItem -Path $searchPattern -File -ErrorAction SilentlyContinue |
            Where-Object { $videoSuffixes -contains $_.Extension.ToLowerInvariant() })
        foreach ($match in $matches) {
            $resolved.Add($match)
        }
    }

    return @($resolved | Sort-Object FullName -Unique)
}

function Remove-AnsiEscapes {
    param([string]$Text)

    return [regex]::Replace($Text, "\x1b\[[0-9;]*m", "")
}

function Invoke-Decoder {
    param(
        [System.IO.FileInfo]$Video,
        [string[]]$Args,
        [int]$Timeout
    )

    $processArgs = @($decoderScript, $Video.FullName) + $Args
    $psi = New-Object System.Diagnostics.ProcessStartInfo
    $psi.FileName = $pythonExe
    $psi.WorkingDirectory = $repoRoot
    $psi.Arguments = ($processArgs | ForEach-Object { ConvertTo-ProcessArgument $_ }) -join " "
    $psi.UseShellExecute = $false
    $psi.RedirectStandardOutput = $true
    $psi.RedirectStandardError = $true
    $psi.StandardOutputEncoding = [System.Text.Encoding]::UTF8
    $psi.StandardErrorEncoding = [System.Text.Encoding]::UTF8

    $process = New-Object System.Diagnostics.Process
    $process.StartInfo = $psi
    [void]$process.Start()
    $stdoutTask = $process.StandardOutput.ReadToEndAsync()
    $stderrTask = $process.StandardError.ReadToEndAsync()

    if (-not $process.WaitForExit($Timeout * 1000)) {
        $process.Kill()
        throw "Decoder timeout after $Timeout seconds: $($Video.Name)"
    }

    $stdout = $stdoutTask.Result
    $stderr = $stderrTask.Result
    $output = Remove-AnsiEscapes ($stdout + "`n" + $stderr)
    return [pscustomobject]@{
        ExitCode = $process.ExitCode
        Output   = $output
    }
}

function Get-ArtifactAdfs {
    param([System.IO.FileInfo]$Video)

    return @(Get-ArtifactDirectories $Video |
        ForEach-Object { Get-ChildItem -LiteralPath $_.FullName -Filter "*.adf" -File } |
        Sort-Object FullName)
}

function Get-ArtifactDirectories {
    param([System.IO.FileInfo]$Video)

    $escapedBaseName = [regex]::Escape($Video.BaseName)
    $artifactNamePattern = "^$escapedBaseName(?: \(\d+\))?$"
    return @(Get-ChildItem -LiteralPath $Video.DirectoryName -Directory |
        Where-Object { $_.Name -match $artifactNamePattern } |
        Sort-Object FullName)
}

function Clear-ArtifactDirectories {
    param([System.IO.FileInfo]$Video)

    foreach ($artifactDir in Get-ArtifactDirectories $Video) {
        Remove-Item -LiteralPath $artifactDir.FullName -Recurse -Force
    }
}

function Get-CombinedMd5 {
    param([System.IO.FileInfo[]]$Paths)

    $md5 = [System.Security.Cryptography.MD5]::Create()
    try {
        foreach ($path in $Paths) {
            $stream = [System.IO.File]::OpenRead($path.FullName)
            try {
                $buffer = New-Object byte[] 1048576
                while (($read = $stream.Read($buffer, 0, $buffer.Length)) -gt 0) {
                    [void]$md5.TransformBlock($buffer, 0, $read, $buffer, 0)
                }
            }
            finally {
                $stream.Dispose()
            }
        }
        [void]$md5.TransformFinalBlock((New-Object byte[] 0), 0, 0)
        return (($md5.Hash | ForEach-Object { $_.ToString("x2") }) -join "")
    }
    finally {
        $md5.Dispose()
    }
}

function Get-RegexGroupInt {
    param(
        [System.Text.RegularExpressions.Match]$Match,
        [int]$Index,
        [int]$Default = 0
    )

    if ($Match.Success -and $Match.Groups[$Index].Success) {
        return [int]$Match.Groups[$Index].Value
    }
    return $Default
}

function Get-QualityFields {
    param([string]$Output)

    $vbsBlocks = [regex]::Match(
        $Output,
        "VBS Blocks:\s+(\d+)(?:/\d+)?\s+\((\d+)%\)\s+detected(?:,\s+\d+\s+\(\d+%\)\s+bad CRC)?(?:,\s+(\d+)\s+\(\d+%\)\s+missed)?"
    )
    $vbsChecksums = [regex]::Match(
        $Output,
        "VBS Block Checksums:\s+(\d+)\s+\(\d+%\)\s+OK(?:,\s+(\d+)\s+\(\d+%\)\s+bad)?"
    )
    $mfmSectors = [regex]::Match(
        $Output,
        "MFM Sectors CRC:\s+(\d+)\s+\(\d+%\)\s+correct(?:,\s+(\d+)\s+\(\d+%\)\s+bad)?"
    )
    $diskSectors = [regex]::Match(
        $Output,
        "Disk Sectors:\s+(\d+)\s+\(\d+%\)\s+correct(?:,\s+(\d+)\s+\(\d+%\)\s+bad)?"
    )

    if (-not ($vbsBlocks.Success -and $vbsChecksums.Success -and $mfmSectors.Success -and $diskSectors.Success)) {
        throw "Could not parse quality summary from decoder output."
    }

    return [ordered]@{
        vbs_ok_blocks      = Get-RegexGroupInt $vbsBlocks 1
        vbs_missed_blocks  = Get-RegexGroupInt $vbsBlocks 3
        vbs_blocks_ok_crc  = Get-RegexGroupInt $vbsChecksums 1
        vbs_blocks_bad_crc = Get-RegexGroupInt $vbsChecksums 2
        mfm_crc_ok         = Get-RegexGroupInt $mfmSectors 1
        mfm_bad_crc        = Get-RegexGroupInt $mfmSectors 2
        disk_sectors_ok    = Get-RegexGroupInt $diskSectors 1
        disk_sectors_bad   = Get-RegexGroupInt $diskSectors 2
    }
}

function Get-OutputAssertions {
    param([string]$Output)

    $assertions = New-Object System.Collections.Generic.List[string]
    $header = [regex]::Match($Output, "Backup header found \(([^)]+)\):\s+([^`r`n]+)")
    if ($header.Success) {
        $assertions.Add($header.Value.Trim())
    }

    $slots = [regex]::Match($Output, "VBS Slots sampled:\s+[^`r`n]+")
    if ($slots.Success) {
        $assertions.Add($slots.Value.Trim())
    }

    return @($assertions)
}

function Get-RecognizedTrackMetadata {
    param([string]$Output)

    $tracks = @([regex]::Matches($Output, "(?m)^(?:\[[^\]]+\]\s+)?Track (\d{3}) \(T\d+\.\d\): VBS (?:Blocks|Slots): ") |
        ForEach-Object { [int]$_.Groups[1].Value } |
        Sort-Object -Unique)

    if ($tracks.Count -eq 0) {
        return $null
    }

    $start = $tracks[0]
    $isContiguous = $true
    for ($index = 0; $index -lt $tracks.Count; $index++) {
        if ($tracks[$index] -ne ($start + $index)) {
            $isContiguous = $false
            break
        }
    }

    if ($isContiguous) {
        return [pscustomobject]@{
            Kind  = "range"
            Value = [ordered]@{
                start = $start
                count = $tracks.Count
            }
        }
    }

    return [pscustomobject]@{
        Kind  = "list"
        Value = $tracks
    }
}

function Read-ExistingFixtureArgs {
    param(
        [string]$SidecarPath,
        [string[]]$DefaultArgs
    )

    if (-not (Test-Path -LiteralPath $SidecarPath -PathType Leaf)) {
        return $DefaultArgs
    }

    $metadata = Get-Content -LiteralPath $SidecarPath -Raw | ConvertFrom-Json
    if ($null -ne $metadata.args) {
        return @($metadata.args | ForEach-Object { [string]$_ })
    }
    return $DefaultArgs
}

function Read-ExistingTimings {
    param([string]$SidecarPath)

    if (-not (Test-Path -LiteralPath $SidecarPath -PathType Leaf)) {
        return [ordered]@{}
    }

    $metadata = Get-Content -LiteralPath $SidecarPath -Raw | ConvertFrom-Json
    $timings = [ordered]@{}
    if ($null -ne $metadata.timings) {
        foreach ($property in $metadata.timings.PSObject.Properties) {
            $timings[$property.Name] = $property.Value
        }
    }
    return $timings
}

if (-not (Test-Path -LiteralPath $pythonExe -PathType Leaf)) {
    throw "Python environment not found: $pythonExe"
}

$videos = @(Resolve-VideoPatterns $Pattern)
if ($videos.Count -eq 0) {
    $joinedPatterns = $Pattern -join ", "
    throw "No video fixtures matched: $joinedPatterns"
}

foreach ($video in $videos) {
    $sidecarPath = Join-Path $video.DirectoryName ($video.BaseName + ".json")
    $argsForFixture = Read-ExistingFixtureArgs $sidecarPath $DecoderArgs
    $timings = Read-ExistingTimings $sidecarPath

    Write-Host "Generating e2e sidecar: $($video.Name)"
    Clear-ArtifactDirectories $video
    try {
        $result = Invoke-Decoder $video $argsForFixture $TimeoutSeconds
        if ($result.ExitCode -ne 0) {
            Write-Host $result.Output
            throw "Decoder failed with exit code $($result.ExitCode): $($video.Name)"
        }

        $adfs = @(Get-ArtifactAdfs $video)
        if ($adfs.Count -eq 0) {
            Write-Host $result.Output
            throw "No ADF output found for $($video.Name)"
        }

        $quality = Get-QualityFields $result.Output
        $outputContains = @(Get-OutputAssertions $result.Output)
        $trackMetadata = Get-RecognizedTrackMetadata $result.Output
        $metadata = [ordered]@{
            video   = $video.Name
            md5     = Get-CombinedMd5 $adfs
            args    = $argsForFixture
            timings = $timings
        }
        if ($TimeoutSeconds -ne 120) {
            $metadata.timeout = $TimeoutSeconds
        }
        foreach ($entry in $quality.GetEnumerator()) {
            $metadata[$entry.Key] = $entry.Value
        }
        if ($outputContains.Count -gt 0) {
            $metadata.output_contains = $outputContains
        }
        if ($result.Output -notmatch "Tracks missing:") {
            $metadata.output_absent = @("Tracks missing:")
        }
        if ($null -ne $trackMetadata) {
            if ($trackMetadata.Kind -eq "range") {
                $metadata.recognized_track_range = $trackMetadata.Value
            }
            else {
                $metadata.recognized_tracks = $trackMetadata.Value
            }
        }

        $metadata | ConvertTo-Json -Depth 8 | Set-Content -LiteralPath $sidecarPath -Encoding UTF8
        Write-Host "Wrote $sidecarPath"
    }
    finally {
        Clear-ArtifactDirectories $video
    }
}