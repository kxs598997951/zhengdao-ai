param([switch]$Full, [Parameter(ValueFromRemainingArguments=$true)][string[]]$ServeArgs)
$ErrorActionPreference = "Stop"
Set-Location (Join-Path $PSScriptRoot "..")
$python = ".venv\Scripts\python.exe"
if (-not (Test-Path $python)) {
    py -3.12 -m venv .venv
    if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
}
if ($Full) {
    & $python -m pip install -r requirements-full.txt
    if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
    & $python scripts/prepare-full.py
    if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
} else {
    & $python -m pip install -r requirements.txt
    if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
}
$env:HF_HUB_DISABLE_TELEMETRY = "1"
$env:HF_HUB_OFFLINE = "1"
$env:TRANSFORMERS_OFFLINE = "1"
& $python -m zhengdao.app serve --open @ServeArgs
exit $LASTEXITCODE
