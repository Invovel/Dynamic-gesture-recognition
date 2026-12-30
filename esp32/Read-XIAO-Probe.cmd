@echo off
chcp 65001 >nul
cd /d "%~dp0.."
"D:\.espressif\v6.1\tools\python\v6.1\venv\Scripts\python.exe" -X utf8 -m pc.read_probe --port COM4 --seconds 20
pause
