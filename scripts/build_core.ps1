param(
    [switch]$DebugBuild = $false
)

$ErrorActionPreference = "Stop"
$ProjectRoot = Split-Path -Parent $PSScriptRoot
Set-Location $ProjectRoot

$env:PATH = "$env:USERPROFILE\.cargo\bin;$env:USERPROFILE\.local\bin;$env:PATH"

if (-not (Test-Path "$ProjectRoot\.venv\Scripts\maturin.exe")) {
    Write-Host "[build_core] Initializing .venv via uv..."
    uv sync --no-install-project
    if ($LASTEXITCODE -ne 0) { throw "uv sync failed" }
}

$vcvars = @(
    "C:\Program Files\Microsoft Visual Studio\18\Community\VC\Auxiliary\Build\vcvars64.bat",
    "C:\Program Files\Microsoft Visual Studio\2022\Community\VC\Auxiliary\Build\vcvars64.bat",
    "C:\Program Files\Microsoft Visual Studio\2022\BuildTools\VC\Auxiliary\Build\vcvars64.bat"
) | Where-Object { Test-Path $_ } | Select-Object -First 1

if (-not $vcvars) {
    throw "Could not find Visual Studio vcvars64.bat. Install VS C++ Build Tools."
}

$modeFlag = if ($DebugBuild) { "" } else { "--release" }
$maturinExe = "$ProjectRoot\.venv\Scripts\maturin.exe"
$cmd = "set PATH=%USERPROFILE%\.cargo\bin;%USERPROFILE%\.local\bin;%PATH% && call `"$vcvars`" >nul && `"$maturinExe`" develop $modeFlag"
Write-Host "[build_core] Building _bvn_core ($modeFlag)..."
& cmd.exe /c $cmd
if ($LASTEXITCODE -ne 0) {
    throw "maturin develop failed with exit code $LASTEXITCODE"
}
Write-Host "[build_core] Success!"
