param([switch]$Quality, [switch]$Full, [Parameter(ValueFromRemainingArguments=$true)][string[]]$ServeArgs)
$ErrorActionPreference = "Stop"
Set-Location (Join-Path $PSScriptRoot "..")
$python = ".venv\Scripts\python.exe"
if (-not (Test-Path $python)) {
    py -3.12 -m venv .venv
    if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
}
if ($Quality) {
    if (-not (Get-Command nvidia-smi -ErrorAction SilentlyContinue)) {
        throw "NVIDIA driver missing. Install a CUDA 12.8 compatible driver before -Quality."
    }
    & $python -m pip install --index-url https://download.pytorch.org/whl/cu128 "torch==2.8.0+cu128"
    if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
    & $python -c "import torch; print(torch.cuda.get_device_name()); print(torch.ones(1,device='cuda').sum().item()); torch.cuda.synchronize()"
    if ($LASTEXITCODE -ne 0) { throw "CUDA kernel check failed. Check NVIDIA driver and PyTorch." }
    & $python -m pip install -r requirements-quality.txt
    if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
    & $python scripts/prepare-full.py --quality
    if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
} elseif ($Full) {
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
