param([switch]$DebugBuild = $false)

$ErrorActionPreference = 'Stop'
$ProjectRoot = Split-Path -Parent $PSScriptRoot
. (Join-Path $PSScriptRoot 'Enter-BvnMsvc.ps1')
Enter-BvnMsvc
$env:PATH = "$env:USERPROFILE\.cargo\bin;$env:USERPROFILE\.local\bin;$env:PATH"

Push-Location $ProjectRoot
try {
    if (-not (Test-Path -LiteralPath '.venv\Scripts\maturin.exe' -PathType Leaf)) {
        Write-Host '[build_core] Initializing .venv with locked dependencies...'
        uv sync --locked --no-install-project
        if ($LASTEXITCODE -ne 0) { throw "uv sync failed ($LASTEXITCODE)" }
    }
    $buildArgs = @('develop', '--locked')
    if (-not $DebugBuild) { $buildArgs += '--release' }
    uv run --no-sync maturin @buildArgs
    if ($LASTEXITCODE -ne 0) { throw "maturin develop failed ($LASTEXITCODE)" }
} finally {
    Pop-Location
}
Write-Host '[build_core] Success!'
