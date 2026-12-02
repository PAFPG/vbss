[CmdletBinding()]
param(
    [string]$RepositoryRoot = (Get-Location).Path,
    [string]$FixtureManifestPath
)

Set-StrictMode -Version Latest
$ErrorActionPreference = "Stop"

$allowedDatabasePaths = @(
    "databases/TOSEC/README.md",
    "databases/ADF-W/README.md"
)
$fixtureRoots = @("unit-tests/fixtures/", "e2e-tests/fixtures/")
$allowedFixtureHelpers = @("unit-tests/fixtures/identification/add_adf_name_case.py")
$forbiddenExtensions = @(
    ".adf",
    ".cache",
    ".avi",
    ".dll",
    ".exe",
    ".lib",
    ".log",
    ".mkv",
    ".mov",
    ".mp4",
    ".mpeg",
    ".mpg",
    ".pyd",
    ".profile",
    ".prof",
    ".vbss",
    ".wmv"
)
$forbiddenDirectories = @(
    ".agents",
    ".clinerules",
    ".cursor",
    ".history",
    ".opencode",
    ".pytest-tmp",
    ".venv",
    ".vscode",
    ".windsurf",
    "build",
    "dist",
    "tmp"
)
$forbiddenNames = @("AGENTS.md", "skills-lock.json", "vbs.code-workspace")
$textExtensions = @(".cfg", ".cmd", ".in", ".ini", ".json", ".md", ".ps1", ".py", ".spec", ".toml", ".txt", ".yaml", ".yml")
$sensitiveTextPattern = "(?i)(?:[A-Z]:\\Users\\|[/]Users[/]|BEGIN (?:RSA |OPENSSH )?PRIVATE KEY|ghp_[A-Za-z0-9]{20,}|github_pat_[A-Za-z0-9_]{20,}|AKIA[0-9A-Z]{16})"

function Add-Violation {
    param(
        [System.Collections.Generic.List[string]]$Violations,
        [string]$Message
    )

    $Violations.Add($Message)
}

function Get-Sha256Hex {
    param([string]$Path)

    $hashAlgorithm = [System.Security.Cryptography.SHA256]::Create()
    $stream = [System.IO.File]::OpenRead($Path)
    try {
        $digest = $hashAlgorithm.ComputeHash($stream)
        return [System.BitConverter]::ToString($digest).Replace("-", "").ToLowerInvariant()
    }
    finally {
        $stream.Dispose()
        $hashAlgorithm.Dispose()
    }
}

function Test-IndexMatchesWorkingTree {
    param([string]$Path)

    & git diff --quiet -- $Path
    if ($LASTEXITCODE -eq 0) {
        return $true
    }
    if ($LASTEXITCODE -eq 1) {
        return $false
    }
    throw "git diff failed for staged path: $Path"
}

function Test-IsFixturePath {
    param([string]$Path)

    return $fixtureRoots | Where-Object { $Path.StartsWith($_, [System.StringComparison]::Ordinal) }
}

$root = (Resolve-Path -LiteralPath $RepositoryRoot).Path
Push-Location $root

try {
    $gitRoot = (& git rev-parse --show-toplevel).Trim()
    if ($LASTEXITCODE -ne 0) {
        throw "Release-tree check must run inside a Git repository."
    }
    if ((Resolve-Path -LiteralPath $gitRoot).Path -ne $root) {
        throw "RepositoryRoot must be the Git repository root: $gitRoot"
    }

    $stagedPaths = @(& git ls-files --cached)
    if ($LASTEXITCODE -ne 0) {
        throw "Unable to read the staged tree."
    }
    if ($stagedPaths.Count -eq 0) {
        throw "The staged tree is empty."
    }

    $violations = New-Object System.Collections.Generic.List[string]
    $fixturePaths = New-Object System.Collections.Generic.List[string]

    foreach ($stagedPath in $stagedPaths) {
        $path = $stagedPath.Replace("\", "/")
        $segments = $path.Split("/")
        $extension = [System.IO.Path]::GetExtension($path).ToLowerInvariant()
        $isFixture = Test-IsFixturePath $path

        if (-not (Test-IndexMatchesWorkingTree $path)) {
            Add-Violation $violations "Staged path differs from working tree: $path"
            continue
        }
        if ($forbiddenNames -contains $segments[-1]) {
            Add-Violation $violations "Forbidden file name: $path"
            continue
        }
        if ($path -ne '.vscode/tasks.json' -and ($segments | Where-Object { $forbiddenDirectories -contains $_ -or $_.EndsWith(".egg-info", [System.StringComparison]::OrdinalIgnoreCase) })) {
            Add-Violation $violations "Forbidden directory: $path"
            continue
        }
        if ($path.StartsWith("databases/", [System.StringComparison]::Ordinal)) {
            if ($allowedDatabasePaths -notcontains $path) {
                Add-Violation $violations "Database asset is not public: $path"
            }
            continue
        }
        if ($isFixture) {
            if ($segments[-1] -ne "README.md" -and $allowedFixtureHelpers -notcontains $path) {
                $fixturePaths.Add($path)
            }
            continue
        }
        if ($forbiddenExtensions -contains $extension) {
            Add-Violation $violations "Forbidden extension: $path"
            continue
        }
        if ($extension -eq ".cache") {
            Add-Violation $violations "Cache is not public: $path"
            continue
        }
        if ($textExtensions -contains $extension) {
            $contents = Get-Content -LiteralPath (Join-Path $root $path) -Raw
            if ($contents -match $sensitiveTextPattern) {
                Add-Violation $violations "Possible private path or secret in: $path"
            }
        }
    }

    $manifestPath = if ($FixtureManifestPath) { $FixtureManifestPath } else { Join-Path $root "fixtures-public-manifest.json" }
    if ($fixturePaths.Count -gt 0 -and -not (Test-Path -LiteralPath $manifestPath -PathType Leaf)) {
        Add-Violation $violations "Fixture files require fixtures-public-manifest.json"
    }
    elseif (Test-Path -LiteralPath $manifestPath -PathType Leaf) {
        try {
            $manifest = Get-Content -LiteralPath $manifestPath -Raw | ConvertFrom-Json
            $manifestEntries = @($manifest.files)
        }
        catch {
            Add-Violation $violations "Invalid fixtures-public-manifest.json: $($_.Exception.Message)"
            $manifestEntries = @()
        }

        $manifestByPath = @{}
        foreach ($entry in $manifestEntries) {
            $entryPath = [string]$entry.path
            if ([string]::IsNullOrWhiteSpace($entryPath) -or -not $entry.role -or -not $entry.sha256 -or -not $entry.size) {
                Add-Violation $violations "Fixture manifest entry is incomplete: $entryPath"
                continue
            }
            $manifestByPath[$entryPath] = $entry
            $fixturePath = Join-Path $root $entryPath
            if (-not (Test-Path -LiteralPath $fixturePath -PathType Leaf)) {
                Add-Violation $violations "Manifest fixture is absent from staged tree: $entryPath"
                continue
            }
            $actualHash = Get-Sha256Hex $fixturePath
            if ($actualHash -ne $entry.sha256.ToLowerInvariant() -or (Get-Item -LiteralPath $fixturePath).Length -ne [long]$entry.size) {
                Add-Violation $violations "Manifest hash or size mismatch: $entryPath"
            }
        }

        foreach ($fixturePath in $fixturePaths) {
            if (-not $manifestByPath.ContainsKey($fixturePath)) {
                Add-Violation $violations "Fixture is not allowlisted by manifest: $fixturePath"
            }
        }
    }

    if ($violations.Count -gt 0) {
        $violations | ForEach-Object { Write-Error -ErrorAction Continue $_ }
        exit 1
    }

    Write-Output "Release-tree check passed for $($stagedPaths.Count) staged paths."
}
finally {
    Pop-Location
}