# Install optional detectors into this checkout, keeping bundled torch/cv2 intact.
$ErrorActionPreference='Stop'
$taskPython=Join-Path $PSScriptRoot '.local-runtime\python.exe'
if (!(Test-Path -LiteralPath $taskPython)) { throw 'Run run-local.ps1 once to create the local runtime.' }
$taskTarget=Join-Path $PSScriptRoot '.local-runtime\detector-deps'
& $taskPython -m pip install --target $taskTarget --no-deps 'ultralytics==8.4.4' 'ultralytics-thop==2.0.18' 'polars==1.35.2' 'polars-runtime-32==1.35.2'
if ($LASTEXITCODE -ne 0) { throw 'Optional detector installation failed.' }
Write-Host 'Optional YOLO runtime is ready. Restart the local GUI to use alternative detectors.'
