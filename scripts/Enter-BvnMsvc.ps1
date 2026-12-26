# Populate the current PowerShell process using Microsoft's own discovery tools.
# Only x64 Windows builds use this script; no machine-wide environment is edited.
function Enter-BvnMsvc {
    if ($env:OS -ne 'Windows_NT') {
        throw 'Use an x64 Windows host for the native Windows build.'
    }
    $targetIsX64 = $env:VSCMD_ARG_TGT_ARCH -in @('x64', 'amd64')
    if ($targetIsX64 -and $env:VCToolsInstallDir -and $env:LIB -and
        (Get-Command cl.exe -ErrorAction SilentlyContinue) -and
        (Get-Command link.exe -ErrorAction SilentlyContinue)) {
        return
    }

    $vswhereCmd = Get-Command vswhere.exe -CommandType Application -ErrorAction SilentlyContinue |
        Select-Object -First 1
    $vswhere = if ($vswhereCmd) { $vswhereCmd.Source } elseif (${env:ProgramFiles(x86)}) {
        Join-Path ${env:ProgramFiles(x86)} 'Microsoft Visual Studio\Installer\vswhere.exe'
    }
    if (-not $vswhere -or -not (Test-Path -LiteralPath $vswhere -PathType Leaf)) {
        throw 'Open x64 Native Tools Command Prompt and run PowerShell there, or install Visual Studio C++ Build Tools (including vswhere).'
    }

    $vsRoot = & $vswhere -latest -products '*' -prerelease -requires Microsoft.VisualStudio.Component.VC.Tools.x86.x64 -property installationPath |
        Where-Object { $_ } | Select-Object -First 1
    if (-not $vsRoot) { throw 'No Visual Studio installation with the MSVC x64/x86 build tools was found.' }
    $devShell = Join-Path $vsRoot 'Common7\Tools\Launch-VsDevShell.ps1'
    if (-not (Test-Path -LiteralPath $devShell -PathType Leaf)) {
        throw 'Visual Studio Developer PowerShell is unavailable. Open x64 Native Tools Command Prompt, start PowerShell there, and retry.'
    }
    # The installed script chooses its own VS instance (VS 2022 17.1+).
    & $devShell -SkipAutomaticLocation -Arch amd64 -HostArch amd64
    if (-not $env:LIB -or -not (Get-Command cl.exe -ErrorAction SilentlyContinue) -or
        -not (Get-Command link.exe -ErrorAction SilentlyContinue)) {
        throw 'VS initialization did not expose cl.exe, link.exe and LIB. Install the x64 C++ build tools and a Windows SDK.'
    }
}
