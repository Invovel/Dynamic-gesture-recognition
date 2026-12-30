@echo off
setlocal
cd /d "%~dp0.." || exit /b 1
set "GESTURES=D:\Gestures"
if not "%~1"=="" set "GESTURES=%~f1"
set "PY=%GESTURES%\build\teacher\Scripts\python.exe"
if not exist "%PY%" set "PY=python"
"%PY%" -X utf8 -m full.local --root "%GESTURES%"
if errorlevel 1 goto failed
echo See build\full\local\inventory.json and candidates.csv
if not exist "%GESTURES%\Database\full\labels.csv" goto done
"%PY%" -X utf8 -m full.train --manifest "%GESTURES%\Database\full\labels.csv" --out build/full/local
if errorlevel 1 goto failed
echo See build\full\local\personal\report.json
:done
pause
exit /b 0
:failed
echo Check the project path, input files and Python dependencies.
pause
exit /b 1
