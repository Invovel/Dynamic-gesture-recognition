@echo off
setlocal
cd /d "%~dp0..\.." || exit /b 1
set "PY=build\teacher\Scripts\python.exe"
if not exist "%PY%" goto missing
where ffmpeg.exe >nul 2>&1 || goto missing
where ffprobe.exe >nul 2>&1 || goto missing
set "SHOT=01"
if /i "%~1"=="all" set "SHOT=all"
echo 1 Left hand (default)   2 Spread both hands   3 Both fists
echo SPACE starts a 5 second countdown. ENTER saves early. ESC exits.
"%PY%" -m pc.record %SHOT%
if errorlevel 1 goto failed
if not exist "Database\recordings\raw\*.mp4" exit /b 0
echo Saving snapshots and finding motion intervals...
"%PY%" -m pc.video_db personal
if errorlevel 1 goto failed
"%PY%" tools\check_videos.py
if errorlevel 1 goto failed
echo Done. See Database\recordings\personal and build\video-check.csv
pause
exit /b 0
:missing
echo Check build\teacher, FFmpeg and ffprobe.
:failed
pause
exit /b 1
