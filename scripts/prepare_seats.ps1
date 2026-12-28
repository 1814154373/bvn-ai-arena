$ErrorActionPreference='Stop'
$root=Split-Path -Parent $PSScriptRoot
$seats=Join-Path $root 'results/seats'
$runtime=Join-Path $seats runtime
$python=Join-Path $runtime python.exe
$kit=Join-Path $seats kit.zip
$build=Join-Path $seats build
function Copy-BvnRuntime([string]$Source,[string]$Target) {
    robocopy $Source $Target /E /XD site-packages __pycache__ Scripts bvn_ai_arena-0.1.0.dist-info /XF bvn_ai_arena.pth /NFL /NDL /NJH /DCOPY:D /R:0 /W:0
    if ($LASTEXITCODE -ge 8) { throw 'Failed to copy Python dependencies' }
}
if (!(Test-Path $runtime)) {
    $base=& "$root/.venv/Scripts/python.exe" -c 'import sys;print(sys.base_prefix)'
    Copy-BvnRuntime $base $runtime
    Copy-BvnRuntime "$root/.venv/Lib/site-packages" "$runtime/Lib/site-packages"
}
if (Test-Path "$runtime/Lib/site-packages/bvn_arena") { throw 'Runtime already installed. Use a fresh seats directory.' }
if (!(Test-Path $kit)) { & $python "$root/scripts/package_training_kit.py" $kit }
if (Test-Path $build) { throw 'Choose a fresh build directory' }
& $python -m zipfile -e $kit $build
if ($LASTEXITCODE) { throw 'Cannot unpack kit' }
Push-Location $build
try {
    . ./scripts/Enter-BvnMsvc.ps1
    Enter-BvnMsvc
    $env:PATH="$env:USERPROFILE\.cargo\bin;$env:PATH"
    & "$root/.venv/scripts/maturin.exe" build --offline --release --locked --interpreter $python -o wheels
    if ($LASTEXITCODE) { throw 'Cannot build public wheel' }
    $wheel=Get-ChildItem wheels/*.whl
    & $python -m zipfile -e $wheel.FullName "$runtime/Lib/site-packages"
    if ($LASTEXITCODE) { throw 'Cannot install public wheel' }
    & $python -I -c "from bvn_arena.constants import HIDDEN_MAPS,default_data_dir; from bvn_arena.budget import compute_ruleset_fingerprint; assert not HIDDEN_MAPS and not (default_data_dir()/'maps/hidden').exists(); print(default_data_dir(),compute_ruleset_fingerprint())"
    if ($LASTEXITCODE) { throw 'Invalid public runtime' }
    Get-FileHash $kit
} finally { Pop-Location }
