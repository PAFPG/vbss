[CmdletBinding()]
param(
    [string]$RepositoryRoot,
    [string]$Destination,
    [switch]$PublicRelease,
    [switch]$Update
)

Set-StrictMode -Version Latest
$ErrorActionPreference = "Stop"

if (-not $RepositoryRoot) {
    $RepositoryRoot = Split-Path $PSScriptRoot -Parent
}
$root = (Resolve-Path -LiteralPath $RepositoryRoot).Path
if (-not $Destination) {
    $Destination = Join-Path $root ("tmp\release-tree-" + (Get-Date -Format "yyyyMMdd-HHmmssfff"))
}
$destinationPath = [System.IO.Path]::GetFullPath($Destination)
if ($destinationPath -eq $root -or $root.StartsWith($destinationPath.TrimEnd('\') + '\', [System.StringComparison]::OrdinalIgnoreCase)) {
    throw "Destination must not be the repository root or its parent."
}
$existingPaths = @()
if ((Test-Path -LiteralPath $destinationPath) -and @(Get-ChildItem -LiteralPath $destinationPath -Force).Count) {
    if (-not $Update -or -not (Test-Path -LiteralPath (Join-Path $destinationPath ".git") -PathType Container)) {
        throw "Nonempty destination requires -Update and its own Git repository: $destinationPath"
    }
    $existingPaths = @(& git -C $destinationPath ls-files --cached)
    if ($LASTEXITCODE -ne 0) { throw "Unable to list destination files." }
}

$excludedDirectories = @(
    ".agents", ".clinerules", ".cursor", ".history", ".opencode", ".pytest-tmp",
    ".venv", ".vscode", ".windsurf", "build", "dist", "tmp"
)
$excludedNames = @("AGENTS.md", "skills-lock.json", "vbs.code-workspace")
$excludedExtensions = @(".adf", ".avi", ".dll", ".exe", ".lib", ".log", ".mkv", ".mov", ".mp4", ".mpeg", ".mpg", ".pyd", ".profile", ".prof", ".vbss", ".wmv", ".cache")
$excludedDocuments = @("docs/RELEASE-PLAN.md", "docs/LATEST-FIXES.md", "docs/git.txt", "docs/ffmpeg.txt", "docs/update-python.md")
$allowedPublicScripts = @(
    "scripts/candidate_compare.py", "scripts/compare-block-candidates.py",
    "scripts/compare-dump-directories.py", "scripts/compare-recovered-backups.py",
    "scripts/select-best-backups.py", "scripts/generate-files-manifest.py",
    "scripts/sync-release-metadata.py", "scripts/check-release-tree.ps1",
    "scripts/prepare-release-tree.ps1"
)
$allowedFixtureHelpers = @("unit-tests/fixtures/identification/add_adf_name_case.py")
if ($PublicRelease) {
    $excludedDirectories += ".github"
    $excludedDocuments += @(
        "docs/DISK-ID.md", "docs/EXTERNAL-FIXTURES.md", "docs/PHASE-0-SEQUENCE-CLASSIFIER.md",
        "docs/SELECT-BEST-BACKUPS.md", "docs/TESTING.md"
    )
}
$allowedDatabasePaths = @("databases/TOSEC/README.md", "databases/ADF-W/README.md")
$manifest = Get-Content -LiteralPath (Join-Path $root "fixtures-public-manifest.json") -Raw | ConvertFrom-Json
$fixturePaths = @{}
foreach ($entry in $manifest.files) {
    $fixturePaths[[string]$entry.path] = $true
}

$backupPath = Join-Path $root ("tmp\release-backup-" + (Get-Date -Format "yyyyMMdd-HHmmssfff"))
function Backup-DestinationFile {
    param([string]$RelativePath)

    $target = Join-Path $destinationPath $RelativePath
    if (Test-Path -LiteralPath $target -PathType Leaf) {
        $backup = Join-Path $backupPath $RelativePath
        New-Item -ItemType Directory -Path (Split-Path $backup -Parent) -Force | Out-Null
        Copy-Item -LiteralPath $target -Destination $backup
    }
}

Push-Location $root
try {
    $trackedPaths = @(& git ls-files --cached)
    if ($LASTEXITCODE -ne 0) {
        throw "Unable to list tracked repository paths."
    }
    $trackedPaths += "scripts/prepare-release-tree.ps1"
    $copiedPaths = New-Object System.Collections.Generic.List[string]
    foreach ($trackedPath in $trackedPaths | Sort-Object -Unique) {
        $path = $trackedPath.Replace('\', '/')
        $segments = $path.Split('/')
        if ($PublicRelease -and $path.StartsWith("scripts/", [System.StringComparison]::Ordinal) -and $allowedPublicScripts -notcontains $path) {
            continue
        }
        if ($excludedNames -contains $segments[-1] -or $excludedDocuments -contains $path) {
            continue
        }
        if ($PublicRelease -and $path -like "docs/VBS-*" -and $path -ne "docs/VBS-STRUCTURE.md") {
            continue
        }
        if ($path -ne '.vscode/tasks.json' -and ($segments | Where-Object { $excludedDirectories -contains $_ -or $_.EndsWith(".egg-info", [System.StringComparison]::OrdinalIgnoreCase) })) {
            continue
        }
        if ($path.StartsWith("databases/", [System.StringComparison]::Ordinal)) {
            if ($allowedDatabasePaths -notcontains $path) {
                continue
            }
        }
        elseif ($path.StartsWith("unit-tests/fixtures/", [System.StringComparison]::Ordinal) -or $path.StartsWith("e2e-tests/fixtures/", [System.StringComparison]::Ordinal)) {
            if (-not $fixturePaths.ContainsKey($path) -and $segments[-1] -ne "README.md" -and $allowedFixtureHelpers -notcontains $path) {
                continue
            }
        }
        elseif ($excludedExtensions -contains [System.IO.Path]::GetExtension($path).ToLowerInvariant()) {
            continue
        }
        $sourcePath = Join-Path $root $path
        if (-not (Test-Path -LiteralPath $sourcePath -PathType Leaf)) {
            continue
        }
        $targetPath = Join-Path $destinationPath $path
        Backup-DestinationFile $path
        New-Item -ItemType Directory -Path (Split-Path $targetPath -Parent) -Force | Out-Null
        Copy-Item -LiteralPath $sourcePath -Destination $targetPath
        $copiedPaths.Add($path)
    }
    foreach ($existingPath in $existingPaths) {
        if (-not $copiedPaths.Contains($existingPath)) {
            Backup-DestinationFile $existingPath
            $obsoletePath = Join-Path $destinationPath $existingPath
            if (Test-Path -LiteralPath $obsoletePath -PathType Leaf) {
                Remove-Item -LiteralPath $obsoletePath -Force
            }
            $parentPath = Split-Path $obsoletePath -Parent
            while ($parentPath -ne $destinationPath -and (Test-Path -LiteralPath $parentPath -PathType Container) -and @(Get-ChildItem -LiteralPath $parentPath -Force).Count -eq 0) {
                Remove-Item -LiteralPath $parentPath -Force
                $parentPath = Split-Path $parentPath -Parent
            }
        }
    }

    Push-Location $destinationPath
    try {
        if (-not (Test-Path -LiteralPath ".git" -PathType Container)) {
            & git init --quiet
            if ($LASTEXITCODE -ne 0) { throw "Unable to initialize release snapshot." }
        }
        & git config core.autocrlf false
        if ($LASTEXITCODE -ne 0) { throw "Unable to preserve release snapshot file bytes." }
        & git add --update
        if ($LASTEXITCODE -ne 0) { throw "Unable to stage removed release files." }
        & git add -- $copiedPaths.ToArray()
        if ($LASTEXITCODE -ne 0) { throw "Unable to stage release snapshot." }
    }
    finally {
        Pop-Location
    }
    & (Join-Path $root "scripts\check-release-tree.ps1") -RepositoryRoot $destinationPath -FixtureManifestPath (Join-Path $root "fixtures-public-manifest.json")
    if ($LASTEXITCODE -ne 0) {
        throw "Release snapshot failed validation: $destinationPath"
    }
    Write-Output "Prepared $($copiedPaths.Count) public files at $destinationPath"
    if (Test-Path -LiteralPath $backupPath) {
        Write-Output "Previous release files backed up at $backupPath"
    }
}
finally {
    Pop-Location
}