@echo off
rem Double-click this file (or run it in a terminal) on the author's Windows computer.
chcp 65001 >nul
cd /d "%~dp0"
where python >nul 2>nul
if errorlevel 1 (
  echo Python was not found on PATH. Install Python 3.10+ from python.org and tick "Add python.exe to PATH".
  pause
  exit /b 2
)
python scripts\run_all.py %*
echo.
pause
