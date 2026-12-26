$ErrorActionPreference = "Stop"
$ProjectRoot = Split-Path -Parent $PSScriptRoot
$env:PATH = "$env:USERPROFILE\.cargo\bin;$env:USERPROFILE\.local\bin;$env:PATH"

Push-Location "$ProjectRoot\crates\bvn-desktop"
try {
    Write-Host "[build_desktop] Building native Windows WebView2 executable (release)..."
    cargo build --release
    if ($LASTEXITCODE -ne 0) { throw "cargo build --release failed" }
} finally {
    Pop-Location
}

$srcExe = "$ProjectRoot\crates\bvn-desktop\target\release\bvn_ai_arena.exe"
$dstExe = "$ProjectRoot\BVN AI Arena.exe"
Copy-Item -Force $srcExe $dstExe
Write-Host "[build_desktop] Built and copied to: $dstExe"
