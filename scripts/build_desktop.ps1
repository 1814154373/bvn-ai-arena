$ErrorActionPreference = 'Stop'
$ProjectRoot = Split-Path -Parent $PSScriptRoot
. (Join-Path $PSScriptRoot 'Enter-BvnMsvc.ps1')
Enter-BvnMsvc
$env:PATH = "$env:USERPROFILE\.cargo\bin;$env:USERPROFILE\.local\bin;$env:PATH"
$target = 'x86_64-pc-windows-msvc'

Push-Location (Join-Path $ProjectRoot 'crates\bvn-desktop')
try {
    $rawMetadata = cargo metadata --locked --no-deps --format-version 1
    if ($LASTEXITCODE -ne 0) { throw "cargo metadata failed ($LASTEXITCODE)" }
    $targetDir = ($rawMetadata | ConvertFrom-Json).target_directory
    Write-Host '[build_desktop] Building native Windows WebView2 executable (release)...'
    cargo build --release --locked --target $target
    if ($LASTEXITCODE -ne 0) { throw "cargo build failed ($LASTEXITCODE)" }
    $srcExe = Join-Path $targetDir "$target\release\bvn_ai_arena.exe"
    $dstExe = Join-Path $ProjectRoot 'BVN AI Arena.exe'
    Copy-Item -LiteralPath $srcExe -Destination $dstExe -Force
} finally {
    Pop-Location
}
Write-Host "[build_desktop] Built and copied to: $dstExe"
