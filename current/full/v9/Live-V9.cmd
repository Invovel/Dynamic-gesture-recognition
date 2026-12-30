@echo off
setlocal
cd /d "%~dp0..\.." || exit /b 1
"build\teacher\Scripts\python.exe" -X utf8 -u -m pc.live_v8 --motion %*
if errorlevel 1 pause
