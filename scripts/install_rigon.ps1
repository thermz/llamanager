# Auto-install script for rigon (Windows PowerShell).
#
# - builds rigon.exe (llamanager-cli)
# - installs it to %USERPROFILE%\.local\bin (or -InstallDir)
# - persists PATH and LLAMANAGER_WORKSPACE for the current user
#
# Usage:
#   powershell -ExecutionPolicy Bypass -File scripts\install_rigon.ps1
#   powershell -ExecutionPolicy Bypass -File scripts\install_rigon.ps1 -Workspace C:\path\to\llamanager
#   powershell -ExecutionPolicy Bypass -File scripts\install_rigon.ps1 -SkipBuild

param(
    [string]$Workspace = "",
    [string]$InstallDir = "",
    [switch]$SkipBuild
)

$ErrorActionPreference = "Stop"

$RepoRoot = Split-Path -Parent $PSScriptRoot
if (-not $InstallDir) {
    $InstallDir = Join-Path $HOME ".local\bin"
}
if (-not $Workspace) {
    if ($env:LLAMANAGER_WORKSPACE) {
        $Workspace = $env:LLAMANAGER_WORKSPACE
    } else {
        $Workspace = $RepoRoot
    }
}
$Workspace = [System.IO.Path]::GetFullPath($Workspace)
$InstallDir = [System.IO.Path]::GetFullPath($InstallDir)

if (-not (Test-Path -LiteralPath $Workspace -PathType Container)) {
    throw "Workspace directory does not exist: $Workspace"
}

if (-not $SkipBuild) {
    if (-not (Get-Command cargo -ErrorAction SilentlyContinue)) {
        throw "cargo not found in PATH (install Rust or pass -SkipBuild)"
    }
    Write-Host "install_rigon: building rigon (release)..."
    Push-Location (Join-Path $RepoRoot "manager")
    try {
        & cargo build --release -p llamanager-cli
        if ($LASTEXITCODE -ne 0) {
            throw "cargo build failed with exit code $LASTEXITCODE"
        }
    } finally {
        Pop-Location
    }
}

$Source = Join-Path $RepoRoot "manager\target\release\rigon.exe"
if (-not (Test-Path -LiteralPath $Source)) {
    throw "Binary not found at $Source (run without -SkipBuild first)"
}

New-Item -ItemType Directory -Force -Path $InstallDir | Out-Null
$Target = Join-Path $InstallDir "rigon.exe"
Copy-Item -Force -LiteralPath $Source -Destination $Target
Write-Host "install_rigon: installed $Target"

# Persist PATH for the current user (idempotent), and update this session too.
$userPath = [Environment]::GetEnvironmentVariable("Path", "User")
if ($null -eq $userPath) { $userPath = "" }
$pathParts = @($userPath -split ';' | Where-Object { $_ -ne "" })
if ($pathParts -notcontains $InstallDir) {
    $newUserPath = if ($userPath) { "$userPath;$InstallDir" } else { $InstallDir }
    [Environment]::SetEnvironmentVariable("Path", $newUserPath, "User")
}
$sessionParts = @($env:Path -split ';' | Where-Object { $_ -ne "" })
if ($sessionParts -notcontains $InstallDir) {
    $env:Path = "$InstallDir;$env:Path"
}

# Persist the llamanager configuration workspace for the current user.
[Environment]::SetEnvironmentVariable("LLAMANAGER_WORKSPACE", $Workspace, "User")
$env:LLAMANAGER_WORKSPACE = $Workspace

Write-Host "install_rigon: LLAMANAGER_WORKSPACE=$Workspace"
Write-Host "install_rigon: done. Open a new terminal and run: rigon --version"
& $Target --version
