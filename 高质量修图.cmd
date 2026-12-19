@echo off
setlocal
cd /d "%~dp0"
if exist "models\.quality-ready" if exist ".venv\Scripts\python.exe" goto ready
powershell -NoProfile -File scripts\start-windows.ps1 -Quality
if errorlevel 1 pause
exit /b
:ready
set HF_HUB_DISABLE_TELEMETRY=1
set HF_HUB_OFFLINE=1
set TRANSFORMERS_OFFLINE=1
.venv\Scripts\python.exe -m zhengdao.app serve --open
if errorlevel 1 pause
