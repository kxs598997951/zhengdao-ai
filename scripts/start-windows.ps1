# Inspect installed software first; never modify the system Python or execution policy.
param([switch]$Quality, [switch]$Full, [Parameter(ValueFromRemainingArguments=$true)][string[]]$ServeArgs)
$ErrorActionPreference = "Stop"
Set-Location (Join-Path $PSScriptRoot "..")
New-Item -ItemType Directory -Force logs | Out-Null
Start-Transcript -Path "logs/startup-windows.log" -Append | Out-Null
$rc = 0
function Backup-Venv {
    if (Test-Path .venv) {
        Move-Item .venv (".venv-backup-" + [Guid]::NewGuid().ToString("N"))
    }
}
function Test-ProjectPython($Exe) {
    if (-not (Test-Path -LiteralPath $Exe -PathType Leaf)) { return $false }
    & $Exe scripts/probe-python.py --venv | Out-Host
    if ($LASTEXITCODE -ne 0) { return $false }
    & $Exe -m pip --version | Out-Host
    if ($LASTEXITCODE -ne 0) {
        Write-Host "Local pip missing; trying bundled ensurepip (no network)."
        & $Exe -m ensurepip --upgrade | Out-Host
        if ($LASTEXITCODE -ne 0) { return $false }
    }
    return $true
}
function Get-InstalledPythons {
    # Listing registered interpreters does not invoke py -3.x, which may auto-install.
    $candidates = @()
    foreach ($launcherName in @("py.exe","pymanager.exe")) {
        $launcher = Get-Command $launcherName -ErrorAction SilentlyContinue
        if (-not $launcher) { continue }
        $old = $ErrorActionPreference
        $ErrorActionPreference = "Continue"
        try {
            foreach ($line in @(& $launcher.Source -0p 2>$null)) {
                if ("$line" -match '((?:[a-zA-Z]:\\|\\\\)[^\r\n]*?python(?:[0-9.]*t?)?\.exe)\s*$') {
                    $candidates += $Matches[1]
                }
            }
        } finally { $ErrorActionPreference = $old }
    }
    foreach ($root in @("HKCU:\Software\Python","HKLM:\Software\Python","HKLM:\Software\WOW6432Node\Python")) {
        foreach ($company in @(Get-ChildItem -LiteralPath $root -ErrorAction SilentlyContinue)) {
            foreach ($tag in @(Get-ChildItem -LiteralPath $company.PSPath -ErrorAction SilentlyContinue)) {
                $key = Get-Item -LiteralPath (Join-Path $tag.PSPath "InstallPath") -ErrorAction SilentlyContinue
                if ($key) {
                    $exe = $key.GetValue("ExecutablePath")
                    if (-not $exe -and $key.GetValue("")) { $exe = Join-Path ($key.GetValue("")) "python.exe" }
                    if ($exe) { $candidates += "$exe" }
                }
            }
        }
    }
    foreach ($name in @("python3.12.exe","python3.13.exe","python.exe","python3.exe")) {
        foreach ($command in @(Get-Command $name -CommandType Application -All -ErrorAction SilentlyContinue)) {
            # Ignore Microsoft Store placeholder aliases; registered installs were listed above.
            if ($command.Source -notmatch '\\WindowsApps\\python(?:3)?\.exe$') { $candidates += $command.Source }
        }
    }
    if (Test-Path ".bootstrap\python") {
        $candidates += @(Get-ChildItem -Path ".bootstrap\python" -Recurse -File -Filter python.exe | ForEach-Object { $_.FullName })
    }
    if (Test-Path ".bootstrap\python-native-3.12\python.exe") {
        $candidates += (Get-Item ".bootstrap\python-native-3.12\python.exe").FullName
    }
    # Managed interpreters already installed in uv's normal user directory.
    if ($env:APPDATA -and (Test-Path (Join-Path $env:APPDATA "uv\data\python"))) {
        $candidates += @(Get-ChildItem -Path (Join-Path $env:APPDATA "uv\data\python") -Recurse -File -Filter python.exe | ForEach-Object { $_.FullName })
    }
    $candidates | Where-Object { $_ -and (Test-Path -LiteralPath $_ -PathType Leaf) } | Select-Object -Unique
}
try {
    if (-not [Environment]::Is64BitOperatingSystem -or $env:PROCESSOR_ARCHITECTURE -notin @("AMD64","x86")) {
        throw "This package supports Windows x64 (not ARM64)."
    }
    $env:PYTHONUTF8 = "1"
    $env:PYTHONUNBUFFERED = "1"
    $python = Join-Path (Get-Location) ".venv\Scripts\python.exe"
    $ready = Test-ProjectPython $python
    if (-not $ready) {
        Backup-Venv
        foreach ($candidate in @(Get-InstalledPythons)) {
            & $candidate scripts/probe-python.py
            if ($LASTEXITCODE -ne 0) { continue }
            Write-Host "Creating a project venv from installed Python (reuse compatible system packages; no Python download)."
            & $candidate -m venv --system-site-packages .venv
            if ($LASTEXITCODE -eq 0 -and (Test-ProjectPython $python)) { $ready = $true; break }
            Backup-Venv
        }
    }
    if (-not $ready) {
        $tools = Join-Path (Get-Location) ".bootstrap"
        New-Item -ItemType Directory -Force $tools | Out-Null
        # A previously installed uv can locate existing managed Python without downloading.
        $uvCommand = Get-Command uv.exe -CommandType Application -ErrorAction SilentlyContinue
        $uv = if ($uvCommand) { $uvCommand.Source } else { $null }
        if ($uv) {
            & $uv --version
            if ($LASTEXITCODE -ne 0) { $uv = $null }
        }
        if ($uv) {
            foreach ($version in @("3.12","3.13")) {
                $old = $ErrorActionPreference
                $ErrorActionPreference = "Continue"
                try { $found = @(& $uv python find --no-python-downloads $version 2>$null) } finally { $ErrorActionPreference = $old }
                if ($LASTEXITCODE -eq 0 -and $found.Count -eq 1 -and (Test-Path -LiteralPath "$found")) {
                    $candidate = "$found"
                    & $candidate scripts/probe-python.py
                    if ($LASTEXITCODE -ne 0) { continue }
                    & $candidate -m venv --system-site-packages .venv
                    if ($LASTEXITCODE -eq 0 -and (Test-ProjectPython $python)) { $ready = $true; break }
                    Backup-Venv
                }
            }
        }
        if (-not $ready) {
            if ($ServeArgs -contains "--offline") { throw "Offline: no usable local Python 3.12/3.13 was found." }
            # Python 3.15 may have been installed by the official Python install manager.
            # Reuse that tool rather than downloading a second manager, when available.
            $manager = Get-Command pymanager.exe -CommandType Application -ErrorAction SilentlyContinue
            if ($manager) {
                $native = Join-Path $tools "python-native-3.12"
                Write-Host "No compatible interpreter found. Using installed Python Install Manager to prepare only Python 3.12 in the project."
                & $manager.Source install "--target=$native" 3.12
                if ($LASTEXITCODE -eq 0) {
                    $candidate = Join-Path $native "python.exe"
                    if (Test-Path -LiteralPath $candidate) {
                        & $candidate scripts/probe-python.py
                        if ($LASTEXITCODE -eq 0) {
                            & $candidate -m venv --system-site-packages .venv
                            if ($LASTEXITCODE -eq 0 -and (Test-ProjectPython $python)) { $ready = $true }
                            else { Backup-Venv }
                        }
                    }
                }
                if (-not $ready) { Write-Host "Python Install Manager did not prepare a usable environment; will try the local uv route." }
            }
        }
        if (-not $ready) {
            Write-Host "No compatible local Python 3.12/3.13 was found. Preparing an independent Python 3.12; existing Python is not changed."
            if (-not $uv) {
                $uv = Join-Path $tools "uv.exe"
                $archive = Join-Path $tools "uv-0.9.18-win-x64.zip"
                $expected = "28cbe5d30907a774bfe27a517a39b494ec6f7d3816bda8bbf6f9645490449182"
                if (-not (Test-Path $archive) -or (Get-FileHash $archive -Algorithm SHA256).Hash.ToLowerInvariant() -ne $expected) {
                    & curl.exe --fail --location --retry 3 --connect-timeout 20 --output "$archive.part" "https://github.com/astral-sh/uv/releases/download/0.9.18/uv-x86_64-pc-windows-msvc.zip"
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
            }
            $env:UV_PYTHON_INSTALL_DIR = Join-Path $tools "python"
            $env:UV_CACHE_DIR = Join-Path $tools "uv-cache"
            & $uv venv --seed --python 3.12 --managed-python .venv
            if ($LASTEXITCODE -ne 0 -or -not (Test-ProjectPython $python)) { throw "Python environment preparation failed." }
        }
    }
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
