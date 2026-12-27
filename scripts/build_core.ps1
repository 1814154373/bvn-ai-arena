param([switch]$DebugBuild = $false)

$ErrorActionPreference = 'Stop'
$ProjectRoot = Split-Path -Parent $PSScriptRoot
. (Join-Path $PSScriptRoot 'Enter-BvnMsvc.ps1')
Enter-BvnMsvc
$env:PATH = "$env:USERPROFILE\.cargo\bin;$env:USERPROFILE\.local\bin;$env:PATH"

Push-Location $ProjectRoot
try {
    $needsSync = -not (Test-Path -LiteralPath '.venv\Scripts\maturin.exe' -PathType Leaf)
    if (-not $needsSync) {
        $verLine = (& '.\.venv\Scripts\maturin.exe' --version 2>$null) | Select-Object -First 1
        if ($verLine -match '(\d+\.\d+\.\d+)' -and ([version]$matches[1] -lt [version]'1.17.1')) {
            $needsSync = $true
        }
    }
    if ($needsSync) {
        Write-Host '[build_core] Syncing .venv with locked dependencies...'
        uv sync --locked --no-install-project
        if ($LASTEXITCODE -ne 0) { throw "uv sync failed ($LASTEXITCODE)" }
    }
    $buildArgs = @('develop', '--locked')
    if (-not $DebugBuild) { $buildArgs += '--release' }
    uv run --no-sync maturin @buildArgs
    if ($LASTEXITCODE -ne 0) { throw "maturin develop failed ($LASTEXITCODE)" }
    # Editable source checkouts read canonical data/ and viewer/ directly; remove any
    # wheel-resource mirror materialized by maturin develop so git status stays clean.
    $editableMirror = Join-Path $ProjectRoot 'python\bvn_arena\_resources'
    if (Test-Path -LiteralPath $editableMirror) {
        Remove-Item -LiteralPath $editableMirror -Recurse -Force
    }
} finally {
    Pop-Location
}
Write-Host '[build_core] Success!'
