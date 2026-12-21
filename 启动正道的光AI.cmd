@echo off
setlocal
cd /d "%~dp0" || goto failed
powershell.exe -NoLogo -NoProfile -ExecutionPolicy Bypass -File "%~dp0scripts\start-windows.ps1" %*
if errorlevel 1 goto failed
exit /b 0
:failed
set "RC=%ERRORLEVEL%"
echo.
echo Zhengdao AI startup failed. Check logs\startup-windows.log and logs\bootstrap.log.
echo Exit code: %RC%
pause
exit /b 1
