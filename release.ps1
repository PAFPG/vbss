<#
.SYNOPSIS
    Builds the VBSS release assets (decoder and encoder) into dist\release.

.DESCRIPTION
    1. Rebuilds the Cython extension with x64 LLVM-MinGW and tests the freshly built native decoder.
    2. Builds both one-folder PyInstaller apps (vbs.spec -> dist\vbs\vbss.exe, vbse.spec -> dist\vbse\vbse.exe).
    3. Runs a --help smoke test on each executable.
    4. Zips every app as vbss-<version>-win64.zip / vbse-<version>-win64.zip and writes SHA256SUMS.txt.

    The version is read from pyproject.toml. Upload the contents of dist\release to the GitHub release.

.PARAMETER DistDir
    PyInstaller output directory (default: dist). The assets are written to <DistDir>\release.

.PARAMETER ClangPath
    Optional compiler or installation directory override. Otherwise build-ext.py uses CLANG_MINGW_UCRT, then CLANG_MINGW_MSVCRT.

.PARAMETER PythonPath
    Interpreter used for the build (default: .venv\Scripts\python.exe).

.PARAMETER SkipToolInstall
    Do not run `pip install -r requirements-build.txt` first.

.PARAMETER FullDatabasesPath
  Directory of VBSS database caches and READMEs. Defaults to databases beside this script.
  Local TOSEC cache enables databases.zip; both caches enable databases-full.zip.

.PARAMETER RunReleaseTests
    After creating the ZIPs, test the decoder ZIP in Windows Sandbox.
    Requires Windows Sandbox and the public smoke fixture. If the default local
    TOSEC cache is missing in a GitHub checkout, use the sibling private checkout
    for the Sandbox test only.

.PARAMETER E2E
    Test the built decoder before packaging: smoke uses public fixtures, full uses
    the private fixture suite, and none skips E2E (the command-line default).
#>
param(
  [string]$DistDir = 'dist',

  [string]$ClangPath,

  [string]$PythonPath,

  [switch]$SkipToolInstall,

  [string]$FullDatabasesPath,

  [switch]$RunReleaseTests,

  [ValidateSet('none', 'smoke', 'full')]
  [string]$E2E = 'none'
)

$ErrorActionPreference = 'Stop'

if (-not $PSBoundParameters.ContainsKey('FullDatabasesPath')) {
  $FullDatabasesPath = Join-Path $PSScriptRoot 'databases'
}
$databasePackages = [ordered]@{}
if ($FullDatabasesPath) {
  $FullDatabasesPath = (Resolve-Path -LiteralPath $FullDatabasesPath).Path
  if (-not (Test-Path -LiteralPath $FullDatabasesPath -PathType Container)) {
    throw 'FullDatabasesPath must point to a database directory.'
  }
  $tosec = Join-Path $FullDatabasesPath 'tosec.cache'
  $adfw = Join-Path $FullDatabasesPath 'adfw.cache'
  if (Test-Path -LiteralPath $tosec -PathType Leaf) {
    $databasePackages['databases.zip'] = @('tosec.cache')
    if (Test-Path -LiteralPath $adfw -PathType Leaf) {
      $databasePackages['databases-full.zip'] = @('tosec.cache', 'adfw.cache', 'TOSEC\README.md', 'ADF-W\README.md')
      foreach ($path in $databasePackages['databases-full.zip']) {
        if (-not (Test-Path -LiteralPath (Join-Path $FullDatabasesPath $path) -PathType Leaf)) {
          throw "Missing database release input: $path"
        }
      }
    }
  }
  elseif ($PSBoundParameters.ContainsKey('FullDatabasesPath')) {
    throw "Missing database release input: $tosec"
  }
}

$repoRoot = $PSScriptRoot
$checkoutParent = Split-Path -Leaf (Split-Path -Parent $repoRoot)
$sandboxDatabasePath = $null
if ($RunReleaseTests -and -not $databasePackages.Contains('databases.zip')) {
  if (-not $PSBoundParameters.ContainsKey('FullDatabasesPath') -and $checkoutParent -eq 'github') {
    $sandboxDatabasePath = [IO.Path]::GetFullPath((Join-Path $repoRoot "..\..\private\$(Split-Path -Leaf $repoRoot)\databases"))
  }
  if (-not $sandboxDatabasePath -or -not (Test-Path -LiteralPath (Join-Path $sandboxDatabasePath 'tosec.cache') -PathType Leaf)) {
    $searched = if ($sandboxDatabasePath) { "$FullDatabasesPath and $sandboxDatabasePath" } else { $FullDatabasesPath }
    throw "-RunReleaseTests requires tosec.cache. Checked database directories: $searched. Put the cache in the local databases directory or pass -FullDatabasesPath."
  }
}
Set-Location -LiteralPath $repoRoot

if ($E2E -ne 'none') {
  $fixturesCheckout = $repoRoot
  $suiteSibling = if ($E2E -eq 'full' -and $checkoutParent -ne 'private') { 'private' }
  elseif ($E2E -eq 'smoke' -and $checkoutParent -eq 'private') { 'github' }
  if ($suiteSibling) {
    $fixturesCheckout = [IO.Path]::GetFullPath((Join-Path $repoRoot "..\..\$suiteSibling\$(Split-Path -Leaf $repoRoot)"))
  }
  $fixturesDir = Join-Path $fixturesCheckout 'e2e-tests\fixtures'
  if (-not (Test-Path -LiteralPath $fixturesDir -PathType Container)) {
    throw "E2E fixtures ($E2E) not found: $fixturesDir"
  }
}

function Invoke-Checked {
  param([Parameter(Mandatory = $true)][string]$What, [Parameter(Mandatory = $true)][scriptblock]$Command)
  & $Command
  if ($LASTEXITCODE -ne 0) { throw "$What failed (exit code $LASTEXITCODE)." }
}

# Version from pyproject.toml
$pyproject = [System.IO.File]::ReadAllText((Join-Path $repoRoot 'pyproject.toml'))
if ($pyproject -notmatch '(?m)^version\s*=\s*"([^"]+)"') { throw 'No version found in pyproject.toml.' }
$version = $Matches[1]

# Python
if (-not $PythonPath) { $PythonPath = Join-Path $repoRoot '.venv\Scripts\python.exe' }
if (-not (Test-Path -LiteralPath $PythonPath -PathType Leaf)) {
  throw "Python interpreter not found: $PythonPath. Create the virtual environment first (python -m venv .venv; see INSTALLATION.md) or pass -PythonPath."
}
$PythonPath = (Resolve-Path -LiteralPath $PythonPath).Path

$resolvedDistDir = if ([System.IO.Path]::IsPathRooted($DistDir)) { $DistDir } else { Join-Path $repoRoot $DistDir }
$releaseDir = Join-Path $resolvedDistDir 'release'
$apps = @(
  @{ Spec = 'vbs.spec'; Folder = 'vbs'; Exe = 'vbss.exe'; Asset = "vbss-$version-win64.zip" },
  @{ Spec = 'vbse.spec'; Folder = 'vbse'; Exe = 'vbse.exe'; Asset = "vbse-$version-win64.zip" }
)

Write-Host "[release] VBSS $version (x64 LLVM-MinGW)"
if (-not $SkipToolInstall) {
  Write-Host '[release] Installing pinned build tools'
  Invoke-Checked 'pip install -r requirements-build.txt' { & $PythonPath -m pip install -r requirements-build.txt }
}

Write-Host '[release] Building the Cython extension'
$compilerArgs = @()
if ($ClangPath) { $compilerArgs = @('--clang', $ClangPath) }
Invoke-Checked 'build-ext.py' { & $PythonPath build-ext.py @compilerArgs }
Invoke-Checked 'Native decoder smoke test' { & $PythonPath -I check-native.py --source-tree }
if (Test-Path -LiteralPath $releaseDir) {
  Write-Host "[release] Cleaning $releaseDir"
  Remove-Item -LiteralPath $releaseDir -Recurse -Force
}
New-Item -ItemType Directory -Path $releaseDir -Force | Out-Null
foreach ($app in $apps) {
  $appDir = Join-Path $resolvedDistDir $app.Folder
  if (Test-Path -LiteralPath $appDir) { Remove-Item -LiteralPath $appDir -Recurse -Force }
}

foreach ($app in $apps) {
  Write-Host "[release] PyInstaller $($app.Spec)"
  Invoke-Checked "PyInstaller $($app.Spec)" { & $PythonPath -m PyInstaller --noconfirm --distpath $resolvedDistDir $app.Spec }

  $exe = Join-Path $resolvedDistDir "$($app.Folder)\$($app.Exe)"
  if (-not (Test-Path -LiteralPath $exe -PathType Leaf)) { throw "Missing build output: $exe" }

  if ($app.Folder -eq 'vbs') {
    $appDir = Split-Path -Parent $exe
    $docsDir = Join-Path $appDir 'docs'
    New-Item -ItemType Directory -Path $docsDir -Force | Out-Null
    Copy-Item -LiteralPath (Join-Path $repoRoot 'README.md') -Destination (Join-Path $docsDir 'OVERVIEW.md')
    Copy-Item -LiteralPath (Join-Path $repoRoot 'logo.jpg') -Destination $docsDir
    Copy-Item -LiteralPath (Join-Path $repoRoot 'docs\README.md') -Destination $docsDir
    Copy-Item -LiteralPath (Join-Path $repoRoot 'CHANGELOG.md') -Destination (Join-Path $docsDir 'changelog.md')
    $suffix = & $PythonPath -I -c "import sysconfig; print(sysconfig.get_config_var('EXT_SUFFIX'))"
    if ($LASTEXITCODE -ne 0) { throw 'Cannot determine the native decoder filename.' }
    $name = "_mfm_accel$suffix"
    $built = Join-Path $repoRoot "src\vbsdecode\$name"
    $packed = Join-Path $resolvedDistDir "vbs\_internal\vbsdecode\$name"
    if ((Get-FileHash -LiteralPath $built).Hash -ne (Get-FileHash -LiteralPath $packed).Hash) {
      throw 'Packaged decoder differs from the native module that passed the smoke test.'
    }
  }
  Write-Host "[release] Smoke test: $($app.Exe) --help"
  & $exe '--help' | Out-Null
  if ($LASTEXITCODE -ne 0) { throw "Help smoke test failed for $($app.Exe)." }
}

if ($E2E -ne 'none') {
  $decoderExe = Join-Path $resolvedDistDir 'vbs\vbss.exe'
  Write-Host "[release] Running E2E tests ($E2E) from $fixturesDir against $decoderExe"
  Invoke-Checked 'E2E suite' {
    & $PythonPath .\e2e-tests\run-e2e.py --exe $decoderExe --fixtures-dir $fixturesDir --report-timing-only
  }
}

Add-Type -AssemblyName System.IO.Compression
Add-Type -AssemblyName System.IO.Compression.FileSystem
foreach ($app in $apps) {
  $appDir = (Resolve-Path -LiteralPath (Join-Path $resolvedDistDir $app.Folder)).Path
  $zipPath = Join-Path $releaseDir $app.Asset
  $rootName = [System.IO.Path]::GetFileNameWithoutExtension($app.Asset)
  Write-Host "[release] Zipping $($app.Asset)"

  $zip = [System.IO.Compression.ZipFile]::Open($zipPath, [System.IO.Compression.ZipArchiveMode]::Create)
  try {
    foreach ($file in Get-ChildItem -LiteralPath $appDir -Recurse -File | Sort-Object FullName) {
      $relative = $file.FullName.Substring($appDir.Length).TrimStart('\').Replace('\', '/')
      [void][System.IO.Compression.ZipFileExtensions]::CreateEntryFromFile($zip, $file.FullName, "$rootName/$relative", [System.IO.Compression.CompressionLevel]::Optimal)
    }
  }
  finally {
    $zip.Dispose()
  }
}

function New-DatabaseZip($ZipPath, $DatabasePath, $Paths) {
  $zip = [System.IO.Compression.ZipFile]::Open($ZipPath, [System.IO.Compression.ZipArchiveMode]::Create)
  try {
    foreach ($path in $Paths) {
      $file = Join-Path $DatabasePath $path
      $relative = $path.Replace('\', '/')
      [void][System.IO.Compression.ZipFileExtensions]::CreateEntryFromFile($zip, $file, "_internal/databases/$relative", [System.IO.Compression.CompressionLevel]::Optimal)
    }
  }
  finally {
    $zip.Dispose()
  }
}

foreach ($package in $databasePackages.GetEnumerator()) {
  Write-Host "[release] Zipping $($package.Key)"
  New-DatabaseZip (Join-Path $releaseDir $package.Key) $FullDatabasesPath $package.Value
}

if ($RunReleaseTests) {
  $sandboxZip = Join-Path $releaseDir 'databases.zip'
  $sandboxTemp = $null
  try {
    if ($sandboxDatabasePath) {
      Write-Host "[release] Using TOSEC cache from $sandboxDatabasePath for the Sandbox test only"
      $sandboxTemp = New-Item -ItemType Directory -Path (Join-Path $env:TEMP ('vbss-release-db-' + [guid]::NewGuid()))
      $sandboxZip = Join-Path $sandboxTemp.FullName 'databases.zip'
      New-DatabaseZip $sandboxZip $sandboxDatabasePath @('tosec.cache')
    }
    Write-Host '[release] Testing the packaged decoder in Windows Sandbox'
    & .\e2e-tests\test-dist-sandbox.ps1 -DistDir $resolvedDistDir -DatabaseZip $sandboxZip `
      -DecoderZip (Join-Path $releaseDir $apps[0].Asset) -CloseWhenDone
  }
  finally {
    if ($sandboxTemp) { Remove-Item -LiteralPath $sandboxTemp.FullName -Recurse -Force }
  }
}

$checksumLines = Get-ChildItem -LiteralPath $releaseDir -Filter '*.zip' |
  Sort-Object Name |
  ForEach-Object { '{0} *{1}' -f (Get-FileHash -LiteralPath $_.FullName -Algorithm SHA256).Hash.ToLowerInvariant(), $_.Name }
$checksumPath = Join-Path $releaseDir 'SHA256SUMS.txt'
[System.IO.File]::WriteAllText($checksumPath, (($checksumLines -join "`n") + "`n"), [System.Text.UTF8Encoding]::new($false))
Write-Host "[release] SHA-256 checksums -> $checksumPath"

Write-Host ''
Write-Host "[release] Release assets in: $releaseDir"
Get-ChildItem -LiteralPath $releaseDir -File |
  Sort-Object Name |
  Select-Object Name, @{ Name = 'MB'; Expression = { [math]::Round($_.Length / 1MB, 1) } } |
  Format-Table -AutoSize |
  Out-Host
