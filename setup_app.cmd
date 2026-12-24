@echo off
rem Sunken City sims: remove the old Discord farm bots, make the shortcuts, open the app.
cd /d "%~dp0"
powershell -NoProfile -ExecutionPolicy Bypass -File tools\setup_app.ps1
if errorlevel 1 echo Something went wrong, see the text above.
pause
