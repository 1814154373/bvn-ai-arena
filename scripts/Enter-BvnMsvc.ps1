# Populate the current PowerShell process using Microsoft's Visual Studio x64 toolchain.
# Only x64 Windows builds use this script; no machine-wide environment is edited.
function Import-BvnVcVars {
    param([Parameter(Mandatory)][string]$VcVarsPath)
    if (-not (Test-Path -LiteralPath $VcVarsPath -PathType Leaf)) {
        return $false
    }
    $lines = & cmd.exe /d /s /c ('call "' + $VcVarsPath + '" >nul 2>&1 && set')
    if ($LASTEXITCODE -ne 0) {
        return $false
    }
    foreach ($line in $lines) {
        if ($line -match '^([^=]+)=(.*)$') {
            [System.Environment]::SetEnvironmentVariable($matches[1], $matches[2], 'Process')
        }
    }
    return [bool](
        $env:LIB -and
        (Get-Command cl.exe -ErrorAction SilentlyContinue) -and
        (Get-Command link.exe -ErrorAction SilentlyContinue)
    )
}

function Enter-BvnMsvc {
    Initialize-BvnCompiler
    # vcvars64 can succeed with only VC libraries when SDK discovery fails.
    $missing = @('kernel32.lib', 'ucrt.lib') | Where-Object {
        $file = $_
        -not ($env:LIB -split ';' | Where-Object { $_ -and (Test-Path -LiteralPath (Join-Path $_ $file)) })
    }
    if (!$missing) { return }
    $roots = @($env:WindowsSdkDir, "${env:ProgramFiles(x86)}\Windows Kits\10") |
        Where-Object { $_ } | Select-Object -Unique
    foreach ($root in $roots) {
        $versions = Get-ChildItem -LiteralPath (Join-Path $root 'Lib') -Directory -ErrorAction SilentlyContinue |
            Where-Object { $_.Name -match '^\d+\.\d+\.\d+\.\d+$' } | Sort-Object { [version]$_.Name } -Descending
        foreach ($sdk in $versions) {
            $lib = $sdk.FullName
            if ((Test-Path -LiteralPath "$lib\um\x64\kernel32.lib") -and
                (Test-Path -LiteralPath "$lib\ucrt\x64\ucrt.lib")) {
                $env:LIB = "$env:LIB;$lib\um\x64;$lib\ucrt\x64"
                return
            }
        }
    }
    throw "Missing Windows x64 SDK libraries: $missing"
}

function Initialize-BvnCompiler {
    if ($env:OS -ne 'Windows_NT') {
        throw 'Use an x64 Windows host for the native Windows build.'
    }
    $targetIsX64 = $env:VSCMD_ARG_TGT_ARCH -in @('x64', 'amd64')
    if ($targetIsX64 -and $env:VCToolsInstallDir -and $env:LIB -and
        (Get-Command cl.exe -ErrorAction SilentlyContinue) -and
        (Get-Command link.exe -ErrorAction SilentlyContinue)) {
        return
    }

    $vsRoots = New-Object System.Collections.Generic.List[string]
    $vswhereCmd = Get-Command vswhere.exe -CommandType Application -ErrorAction SilentlyContinue |
        Select-Object -First 1
    $vswhere = if ($vswhereCmd) { $vswhereCmd.Source } elseif (${env:ProgramFiles(x86)}) {
        Join-Path ${env:ProgramFiles(x86)} 'Microsoft Visual Studio\Installer\vswhere.exe'
    }
    if ($vswhere -and (Test-Path -LiteralPath $vswhere -PathType Leaf)) {
        foreach ($extra in @(@('-latest'), @('-all'))) {
            $found = & $vswhere @extra -products '*' -prerelease -requires Microsoft.VisualStudio.Component.VC.Tools.x86.x64 -property installationPath 2>$null |
                Where-Object { $_ }
            foreach ($item in $found) {
                if (-not $vsRoots.Contains($item)) { $vsRoots.Add($item) }
            }
            if ($vsRoots.Count -gt 0) { break }
        }
    }

    foreach ($root in $vsRoots) {
        $vcVars = Join-Path $root 'VC\Auxiliary\Build\vcvars64.bat'
        if (Import-BvnVcVars -VcVarsPath $vcVars) {
            return
        }
        $devShell = Join-Path $root 'Common7\Tools\Launch-VsDevShell.ps1'
        if (Test-Path -LiteralPath $devShell -PathType Leaf) {
            & $devShell -SkipAutomaticLocation -Arch amd64 -HostArch amd64
            if ($env:LIB -and (Get-Command cl.exe -ErrorAction SilentlyContinue) -and
                (Get-Command link.exe -ErrorAction SilentlyContinue)) {
                return
            }
        }
    }

    # Fallback when vswhere's setup catalog omits a newer or standalone Visual Studio instance.
    $candidates = @()
    foreach ($base in @($env:ProgramFiles, ${env:ProgramFiles(x86)}) | Where-Object { $_ }) {
        $pattern = Join-Path $base 'Microsoft Visual Studio\*\*\VC\Auxiliary\Build\vcvars64.bat'
        $candidates += Get-ChildItem -Path $pattern -File -ErrorAction SilentlyContinue
    }
    foreach ($file in ($candidates | Sort-Object LastWriteTimeUtc -Descending)) {
        if (Import-BvnVcVars -VcVarsPath $file.FullName) {
            return
        }
    }

    throw 'No Visual Studio x64 MSVC toolchain found. Open x64 Native Tools Command Prompt and run PowerShell there, or install Visual Studio C++ Build Tools and a Windows SDK.'
}
