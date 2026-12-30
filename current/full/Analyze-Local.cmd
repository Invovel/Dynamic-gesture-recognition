@echo off
setlocal
set "GESTURES=%~dp0.."
if not "%~1"=="" set "GESTURES=%~f1"
cd /d "%~dp0.." || exit /b 1
set "PY=build\teacher\Scripts\python.exe"
if not exist "%PY%" set "PY=python"
"%PY%" -B -X utf8 -m full.local --root "%GESTURES%"
if errorlevel 1 exit /b 1
echo See build\full\local\inventory.json and candidates.csv
echo No training was started.
