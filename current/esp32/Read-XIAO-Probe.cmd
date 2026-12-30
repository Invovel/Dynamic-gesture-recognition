@echo off
chcp 65001 >nul
setlocal
cd /d "%~dp0.." || exit /b 1
"D:\.espressif\v6.1\tools\python\v6.1\venv\Scripts\python.exe" -X utf8 -m pc.read_probe --port COM4 --seconds 20 %*
set "RC=%errorlevel%"
if "%~1"=="" pause
exit /b %RC%
