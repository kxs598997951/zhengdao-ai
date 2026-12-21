# One launch path for editing + training. Does not change machine execution policy.
param([switch]$Quality, [switch]$Full, [Parameter(ValueFromRemainingArguments=$true)][string[]]$ServeArgs)
$ErrorActionPreference = "Stop"
Set-Location (Join-Path $PSScriptRoot "..")
New-Item -ItemType Directory -Force logs | Out-Null
Start-Transcript -Path "logs/startup-windows.log" -Append | Out-Null
$rc = 0
try {
    if (-not [Environment]::Is64BitOperatingSystem -or $env:PROCESSOR_ARCHITECTURE -notin @("AMD64","x86")) {
        throw "This package supports Windows x64 (not ARM64)."
    }
    $python = Join-Path (Get-Location) ".venv\Scripts\python.exe"
    if (Test-Path $python) {
        & $python -c "import sys,struct; assert sys.version_info[:2]==(3,12) and struct.calcsize('P')==8; import pip"
        if ($LASTEXITCODE -ne 0) {
            Move-Item .venv (".venv-backup-" + (Get-Date -Format "yyyyMMdd-HHmmss"))
        }
    }
    if (-not (Test-Path $python)) {
        if (Test-Path .venv) { Move-Item .venv (".venv-backup-" + (Get-Date -Format "yyyyMMdd-HHmmss")) }
        Write-Host "Preparing local Python 3.12..."
        $tools = Join-Path (Get-Location) ".bootstrap"
        New-Item -ItemType Directory -Force $tools | Out-Null
        $uv = Join-Path $tools "uv.exe"
        $archive = Join-Path $tools "uv-0.9.18-win-x64.zip"
        $expected = "28cbe5d30907a774bfe27a517a39b494ec6f7d3816bda8bbf6f9645490449182"
        if (-not (Test-Path $archive) -or (Get-FileHash $archive -Algorithm SHA256).Hash.ToLowerInvariant() -ne $expected) {
            & curl.exe --fail --location --retry 3 --output "$archive.part" "https://github.com/astral-sh/uv/releases/download/0.9.18/uv-x86_64-pc-windows-msvc.zip"
            if ($LASTEXITCODE -ne 0) { throw "Could not download uv. Check network access to GitHub." }
            if ((Get-FileHash "$archive.part" -Algorithm SHA256).Hash.ToLowerInvariant() -ne $expected) { throw "uv archive checksum mismatch." }
            Move-Item -Force "$archive.part" $archive
        }
        $stage = Join-Path $tools ("extract-" + [Guid]::NewGuid().ToString("N"))
        Expand-Archive -LiteralPath $archive -DestinationPath $stage
        try {
            $binary = @(Get-ChildItem -LiteralPath $stage -Recurse -File -Filter uv.exe)
            if ($binary.Count -ne 1) { throw "Unexpected uv archive contents." }
            Copy-Item -LiteralPath $binary[0].FullName -Destination $uv -Force
        } finally { Remove-Item -LiteralPath $stage -Recurse -Force }
        $env:UV_PYTHON_INSTALL_DIR = Join-Path $tools "python"
        $env:UV_CACHE_DIR = Join-Path $tools "uv-cache"
        & $uv venv --seed --python 3.12 --managed-python .venv
        if ($LASTEXITCODE -ne 0) { throw "Python environment preparation failed." }
    }
    $env:PYTHONUTF8 = "1"
    $env:PYTHONUNBUFFERED = "1"
    & $python scripts/bootstrap.py @ServeArgs
    $rc = $LASTEXITCODE
    if ($rc -ne 0) { Write-Host "Bootstrap failed with exit code $rc." -ForegroundColor Red }
} catch {
    Write-Host ($_ | Out-String) -ForegroundColor Red
    $rc = 1
} finally {
    Stop-Transcript | Out-Null
}
exit $rc
