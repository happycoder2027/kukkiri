# Run this checkout with the dependencies from the Windows kukkiri installation.
# The local Python path also applies to GUI and split-job subprocesses.
$ErrorActionPreference = 'Stop'
$RuntimeDir = Join-Path $env:LOCALAPPDATA 'Programs\kukkiri'
$Cli = $false
$SerialSlotSplit = $false
$AppArgs = @()
# Parse only launcher switches; preserve all following application arguments,
# including -o/-v, which conflict with PowerShell's common parameters.
for ($i = 0; $i -lt $args.Count; $i++) {
    if ($args[$i] -eq '-Cli') {
        $Cli = $true
    } elseif ($args[$i] -eq '-SerialSlotSplit') {
        $SerialSlotSplit = $true
    } elseif ($args[$i] -eq '-RuntimeDir') {
        $i++
        if ($i -ge $args.Count) { throw '-RuntimeDir needs an installation folder.' }
        $RuntimeDir = $args[$i]
    } else {
        $AppArgs = @($args[$i..($args.Count - 1)])
        break
    }
}
$RuntimeDir = (Resolve-Path -LiteralPath $RuntimeDir).Path
$installedPython = Join-Path $RuntimeDir 'python.exe'
$pathFile = Get-ChildItem -LiteralPath $RuntimeDir -Filter 'python*._pth' | Select-Object -First 1
if (!(Test-Path -LiteralPath $installedPython) -or !$pathFile) {
    throw 'Choose a Windows kukkiri installation containing python.exe and python*._pth with -RuntimeDir.'
}

$localRuntime = Join-Path $PSScriptRoot '.local-runtime'
New-Item -ItemType Directory -Path $localRuntime -Force | Out-Null
# Triton and Python's compiler discover headers, import libraries and bundled
# CUDA via sys.prefix/sysconfig, not only sys.path.
foreach ($directory in @('Lib', 'Include', 'libs')) {
    $target = Join-Path $RuntimeDir $directory
    $link = Join-Path $localRuntime $directory
    if (!(Test-Path -LiteralPath $target)) { continue }
    if (!(Test-Path -LiteralPath $link)) {
        New-Item -ItemType Junction -Path $link -Target $target | Out-Null
    } else {
        $existing = Get-Item -LiteralPath $link
        if ($existing.LinkType -ne 'Junction' -or $existing.Target -notcontains $target) {
            throw "Local runtime path already exists with an unexpected target: $link"
        }
    }
}
function Copy-RuntimeFile([string]$Source, [string]$Destination) {
    # Identical executable/DLL files can already be in use by an open local GUI.
    if ((Test-Path -LiteralPath $Destination) -and
        (Get-FileHash -LiteralPath $Source).Hash -eq (Get-FileHash -LiteralPath $Destination).Hash) {
        return
    }
    Copy-Item -LiteralPath $Source -Destination $Destination -Force
}
Copy-RuntimeFile $installedPython (Join-Path $localRuntime 'python.exe')
Get-ChildItem -LiteralPath $RuntimeDir -Filter '*.dll' | ForEach-Object {
    Copy-RuntimeFile $_.FullName (Join-Path $localRuntime $_.Name)
}
$pythonPaths = @($PSScriptRoot)
$pythonPaths += Join-Path $localRuntime 'detector-deps'
foreach ($line in Get-Content -LiteralPath $pathFile.FullName) {
    $line = $line.Trim()
    if (!$line -or $line.StartsWith('#')) { continue }
    if ($line.StartsWith('import ')) {
        $pythonPaths += $line
    } elseif ([IO.Path]::IsPathRooted($line)) {
        $pythonPaths += $line
    } else {
        $pythonPaths += Join-Path $RuntimeDir $line
    }
}
[IO.File]::WriteAllLines((Join-Path $localRuntime $pathFile.Name), [string[]]$pythonPaths,
    (New-Object Text.UTF8Encoding($false)))
$python = Join-Path $localRuntime 'python.exe'

$savedPath = $env:PATH
$savedWeightsRoot = $env:KUKKIRI_WEIGHTS_ROOT
$savedWorker = $env:KUKKIRI_WORKER_PYTHON
$savedParallelSlotSplit = $env:KUKKIRI_DETECT_PARALLEL_SLOT_SPLIT
try {
    $env:PATH = (Join-Path $RuntimeDir 'ffmpeg') + ';' + $savedPath
    if (!$env:KUKKIRI_WEIGHTS_ROOT) { $env:KUKKIRI_WEIGHTS_ROOT = Join-Path $RuntimeDir 'models' }
    $env:KUKKIRI_WORKER_PYTHON = $python
    if ($SerialSlotSplit) { $env:KUKKIRI_DETECT_PARALLEL_SLOT_SPLIT = '0' }
    if ($Cli) {
        & $python -m kukkiri @AppArgs
    } else {
        & $python -m kukkiri.gui @AppArgs
    }
    $result = $LASTEXITCODE
} finally {
    $env:PATH = $savedPath
    $env:KUKKIRI_WEIGHTS_ROOT = $savedWeightsRoot
    $env:KUKKIRI_WORKER_PYTHON = $savedWorker
    $env:KUKKIRI_DETECT_PARALLEL_SLOT_SPLIT = $savedParallelSlotSplit
}
exit $result
