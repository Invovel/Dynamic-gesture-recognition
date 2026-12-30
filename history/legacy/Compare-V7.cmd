@echo off
setlocal
cd /d "%~dp0..\..\current" || exit /b 1
"D:\VisionLab\yolo11_env\Scripts\python.exe" -X utf8 -u -m pc.live_v7 --compare
if errorlevel 1 pause
