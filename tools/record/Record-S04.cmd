@echo off
setlocal
cd /d "%~dp0..\.." || exit /b 1
set "OPENCV_FFMPEG_THREADS=1"
set "PY=build\teacher\Scripts\python.exe"
echo S04 - 20 seconds per take. SPACE to start after 5 seconds. ESC to finish and analyze.
"%PY%" -X utf8 -u -m pc.record all --session 4
if errorlevel 1 goto failed
if not exist "Database\recordings\raw\P01_S04_L_stream_*.mp4" exit /b 0
echo Archiving all frames and extracting candidate events. Please keep this window open.
"%PY%" -X utf8 -u -m pc.video_db personal
if errorlevel 1 goto failed
echo Done. Open the S04 review page in Database\recordings\personal.
pause
exit /b 0
:failed
echo Capture or offline analysis failed. Previously saved recordings are retained.
pause
exit /b 1
