@echo off
setlocal
cd /d "%~dp0"
if exist "models\.full-ready" (
  powershell -NoProfile -File scripts\start-windows.ps1
) else (
  powershell -NoProfile -File scripts\start-windows.ps1 -Full
)
