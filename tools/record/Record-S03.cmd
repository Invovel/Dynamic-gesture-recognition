@echo off
setlocal
cd /d "%~dp0..\.." || exit /b 1
set "OPENCV_FFMPEG_THREADS=1"
"build\teacher\Scripts\python.exe" -X utf8 -u -m pc.supplement
if errorlevel 1 pause
